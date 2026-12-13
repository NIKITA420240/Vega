"""Downside reset rules and archived article results used by the report notebook."""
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


def collect(include_extra=False, *, refit=False):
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
