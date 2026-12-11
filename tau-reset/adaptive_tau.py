"""Downside reset rules and OOT reporting shared by the five Mac notebook copies."""
from pathlib import Path
import hashlib
import json
import math
import numpy as np

# (lower buffer in buckets, maximum continuous wait in minutes)
# None in the first position removes the lower price trigger, not the upper one.
POLICIES = {
    't5': (0, None),
    'eta5': (5, None),
    'time': (None, 30),
    'eta5_time': (5, 30),
    'adaptive': ('auto', None),
    'adaptive_time': ('auto', 30),
}
EXTRA = {f'eta{k}{suffix}': (k, minutes)
         for k in (2, 10, 20) for suffix, minutes in [('', None), ('_time', 30)]}
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'adaptive_results'
MODELS = ROOT / 'fast_mac_results'
MODEL_FILES = ('p2_best_model_NN_c3t5.keras', 'p2_best_model_CB_c3t5.cbm',
               'p2_best_model_LSTM_c3t5.keras', 'p2_best_scaler_X_nn_c3t5.pkl',
               'p2_best_scaler_X_cb_c3t5.pkl', 'p2_scaler_X_LSTM_c3t5.pkl',
               'p2_optimal_weights_c3t5.npy')
METHODS = ('flat', 'NN', 'CB', 'LSTM', 'Inter')


def buffer_size(timestamp, price, width, closes):
    """Last 360 completed one-minute log returns, in USDC bucket units."""
    minute = int(timestamp) // 60
    values = np.array([closes[k] for k in range(minute - 361, minute)], dtype=float)
    if not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError('Missing or nonpositive CEX close')
    sigma = np.std(np.diff(np.log(values)), ddof=1)
    return min(40, max(1, math.ceil(2 * price * sigma * math.sqrt(60) / width)))


def partition(ts, prices, indices, tau, width, eta, minutes, closes):
    """Use the original descending price grid. All decisions occur at observed swaps."""
    if len(ts) == 0 or len(ts) != len(prices) or len(ts) != len(indices) or np.any(np.diff(ts) < 0):
        raise ValueError('Expected aligned, ordered swaps')
    if (eta is None and minutes is None) or (minutes is not None and minutes <= 0):
        raise ValueError('Set a lower price trigger or a positive timeout')
    if eta not in (None, 'auto') and (not isinstance(eta, int) or eta < 0):
        raise ValueError('Invalid lower buffer')
    def at(i):
        return buffer_size(ts[i], prices[i], width, closes) if eta == 'auto' else eta
    starts, reasons, widths = [0], ['open'], [at(0)]
    since, idle = None, 0
    for i in range(1, len(ts)):
        if since is not None:
            idle += int(ts[i] - ts[i-1])
        diff = int(indices[starts[-1]]) - int(indices[i])
        if -tau <= diff <= tau:
            since = None
            continue
        if diff > tau:
            cause = 'up'
        elif widths[-1] is not None and diff < -tau - widths[-1]:
            cause = 'down'
        else:
            if since is None:
                since = ts[i]
            if minutes is None or ts[i] - since < 60 * minutes:
                continue
            cause = 'timer'
        starts.append(i)
        reasons.append(cause)
        widths.append(at(i))
        since = None
    return dict(starts=np.asarray(starts, dtype=int), reason=reasons, widths=widths,
                idle_seconds=idle, eta=eta, minutes=minutes)


def schedule(df_oot, eth_df, indices, tau, width, rule):
    ts = df_oot.index.to_numpy(dtype='datetime64[s]').astype('int64')
    closes = None
    if rule[0] == 'auto':
        if eth_df is None:  # Train boundaries are computed before the CEX feature cell.
            import pandas as pd
            eth_df = pd.read_csv(ROOT / 'eth_usdc_23_24_1m_F.csv', usecols=['time', 'close'],
                                 parse_dates=['time'], index_col='time')
        bars = eth_df.loc[df_oot.index[0] - np.timedelta64(7, 'h'):df_oot.index[-1], 'close']
        closes = dict(zip(bars.index.to_numpy(dtype='datetime64[m]').astype('int64'), bars.to_numpy()))
    return partition(ts, df_oot.price.to_numpy(), indices, tau, width, *rule, closes)


def model_signature(folder):
    h = hashlib.sha256()
    for file in MODEL_FILES:
        h.update((Path(folder) / file).read_bytes())
    return h.hexdigest()


def export_result(name, plan, frame, swaps, gas, model_dir, fit, tau, width, folder=None):
    """Gross fees are held separately. Gas has already been deducted from principal."""
    import pandas as pd
    folder = Path(folder) if folder is not None else RESULTS / name
    start = plan['starts']
    if not np.array_equal(frame.Price.to_numpy(), swaps.price.to_numpy()) or len(fit) != len(swaps):
        raise ValueError('Misaligned simulation output')
    a = frame.iloc[:, 8:13].to_numpy()
    f = frame.iloc[:, -5:].to_numpy()
    if tuple(frame.columns[-5:]) != METHODS or not (np.isfinite(a).all() and np.isfinite(f).all()):
        raise ValueError('Incomplete LP results')
    total = a + np.cumsum(f, axis=0)
    if (a <= 0).any():
        raise ValueError('Nonpositive LP wealth requires a separate insolvency rule')
    dd = 1 - total / np.maximum.accumulate(total, axis=0)
    t = swaps.index
    elapsed = (t[-1] - t[0]).total_seconds()
    widths = [x for x in plan['widths'] if x is not None]
    h = hashlib.sha256(t.to_numpy(dtype='datetime64[s]').tobytes())
    for arr in (swaps.price, swaps.vol, fit):
        h.update(np.asarray(arr, dtype='<f8').tobytes())
    signature = dict(model=model_signature(model_dir), path=h.hexdigest(), tau=int(tau),
                     width=float(width), capital=float(a[0, 0]), swaps=len(t),
                     no_fit=int((fit[1:, 2] == 1000).sum()))
    result = dict(name=name, signature=signature, eta=plan['eta'], minutes=plan['minutes'],
                  epochs=len(start), resets=len(start)-1, gas=float(gas),
                  idle_h=plan['idle_seconds']/3600, idle_pct=100*plan['idle_seconds']/elapsed,
                  mean_eta=float(np.mean(widths)) if widths else None,
                  **{r:plan['reason'].count(r) for r in ('up','down','timer')})
    records = []
    for j,key in enumerate(METHODS):
        records.append(dict(method=key, fees=float(f[:,j].sum()), principal=float(a[-1,j]),
                            wealth=float(total[-1,j]), return_pct=float(100*(total[-1,j]/a[0,j]-1)),
                            max_dd_pct=float(100*dd[:,j].max())))
    result['metrics'] = records
    days = pd.DataFrame(total, index=t, columns=METHODS).resample('D').last()
    result['daily'] = {str(k.date()):row.to_dict() for k,row in days.iterrows()}
    result['events'] = [dict(swap=int(i), time=str(t[i]), price=float(swaps.price.iloc[i]),
                             reason=cause, eta=buf)
                        for i,cause,buf in zip(start, plan['reason'], plan['widths'])]
    folder.mkdir(exist_ok=True, parents=True)
    (folder/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def collect(include_extra=True, *, refit=False):
    import pandas as pd
    policies = {**POLICIES, **EXTRA} if include_extra else POLICIES
    rows, history, signature = [], {}, None
    for key, rule in policies.items():
        data = json.loads((RESULTS/key/'summary.json').read_text())
        if key != data['name'] or rule != (data['eta'], data['minutes']):
            raise ValueError(f'Unexpected rule in {key}')
        current = data['signature'].copy()
        if refit:
            folder = MODELS if key == 't5' else RESULTS / key
            if current.pop('model') != model_signature(folder):
                raise ValueError(f'{key}: результат не соответствует сохранённым моделям.')
        if signature is None:
            signature = current
        if current != signature:
            raise ValueError(f'Inconsistent experiment settings in {key}.')
        if data['up'] + data['down'] + data['timer'] != data['resets']:
            raise ValueError(f'Invalid reset counts for {key}')
        info = {k:v for k,v in data.items() if k not in ('signature','metrics','events','daily')}
        for row in data['metrics']:
            if not np.isclose(row['wealth'], row['principal'] + row['fees'], atol=1e-5, rtol=0):
                raise ValueError(f'Invalid wealth for {key}')
            rows.append({**info, **row})
        history[key] = pd.DataFrame.from_dict(data['daily'], orient='index')
    return pd.DataFrame(rows), history, signature


def refit_report():
    """Read the six individual fits. Only the baseline lacks a notebook export."""
    import pandas as pd
    import subprocess
    import sys

    counts, first = {}, {}
    for key in POLICIES:
        folder = MODELS if key == 't5' else RESULTS / key
        train = folder / 'p2_fnl_c3_t5_train.xlsx'
        if not train.exists() or any(not (folder / f).exists() or
                                     (folder / f).stat().st_mtime < train.stat().st_mtime
                                     for f in MODEL_FILES):
            raise ValueError(f'{key}: обучение ещё не завершено.')
        sample = pd.read_excel(train, index_col=0)
        counts[key] = int((sample.iloc[:, 0] > 0).sum())
        first[key] = sample.iloc[0, -45:].to_numpy()
    if not all(np.allclose(x, first['t5'], rtol=1e-10, atol=1e-12) for x in first.values()):
        raise ValueError('Признаки первой эпохи различаются. Проверьте версии обучающих выборок.')

    baseline = RESULTS / 't5' / 'summary.json'
    if not baseline.exists() or json.loads(baseline.read_text())['signature']['model'] != model_signature(MODELS):
        # Isolate TensorFlow from the report kernel's native pandas/pyarrow imports.
        subprocess.run([sys.executable, '-c', 'import adaptive_tau as a; a.run_suite(baseline_only=True)'],
                       cwd=ROOT, check=True)
    rows, history, signature = collect(include_extra=False, refit=True)
    rows['train_epochs'] = rows.name.map(counts)
    return rows, history, signature


def run_suite(include_extra=True, *, baseline_only=False):
    """Rebuild the OOT tables from the checked base notebook, once per rule.

    Run in the reproduction directory with the original local ML artifacts.
    No fitting, changes to the base notebook, or use of cached figure outputs.
    """
    if Path.cwd().resolve() != ROOT:
        raise RuntimeError('Start Jupyter in project/reproduction before rebuilding.')
    cells = json.loads((ROOT/'p2_fnl_case3_t5_fast_mac.ipynb').read_text())['cells']
    source = [''.join(c['source']) for c in cells[:44]]
    expected = '1bb0117e813fa6daeebc2aa94db2b19a5eed7e8b4b5e9644bb6d82c9da3de0e9'
    if hashlib.sha256(json.dumps(source, ensure_ascii=False).encode()).hexdigest() != expected:
        raise ValueError('Base code changed. Review the inputs and calculation cells before rebuilding.')
    env = {}
    def execute(i, code=None):
        exec(compile(source[i] if code is None else code, f'base-cell-{i}', 'exec'), env)
    # Keep the exact CSV filters and feature functions. Omit training and plots.
    for i in (4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17, 29, 36, 37, 38):
        s = source[i]
        if i in (8, 12):
            s = s.split('fig, ax =')[0]
        if i == 14:
            s = s.split('eth_df_ill =')[0]
        if i == 17:
            s = s.split('# The same Gaussian')[0]
        execute(i, s)
    policies = {**POLICIES, **EXTRA} if include_extra else POLICIES
    if baseline_only:
        policies = {'t5': POLICIES['t5']}
    baseline = env['z_moments_t_oot'].copy()
    for name, rule in policies.items():
        plan = schedule(env['df_oot'], env['eth_df'], env['ind_in_oot'], env['tau'], env['av_w'], rule)
        starts = plan['starts']
        if name == 't5':
            np.testing.assert_array_equal(starts, baseline)
        env['z_moments_t_oot'] = starts
        env['z_list_oot'] = np.r_[starts, len(env['df_oot'])]
        for i in (31, 33, 35, 39, 40):
            execute(i)
        result = export_result(name, plan, env['noR_oot_df'], env['df_oot'], env['cost_fin'],
                               MODELS, env['oot_res_fast'], env['tau'], env['av_w'])
        print(name, result['epochs'], 'epochs')
