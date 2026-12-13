"""CPU replay of the article's September 2024 Flat benchmark (case 3).

The pool calibration and bucket-reserve formulas are extracted from the
project's fast Mac notebook. Adapted from the research code by Urusov et al.:
https://github.com/AndreyUrus/Uniswap-v3-LP-dynamic-tau-strategies-research
"""

from pathlib import Path

import numpy as np
import pandas as pd


def load_article_swaps(data_dir):
    """Recreate the article's September series from its test split."""
    # For this snapshot, applying the published filter to September alone
    # gives exactly the same timestamps, prices and volumes as filtering
    # all seven original CSV parts and then selecting September.
    swaps = pd.read_csv(data_dir / "data_1st_05_p7.csv")
    swaps["transaction.timestamp"] = pd.to_datetime(
        swaps["transaction.timestamp"].astype(int), unit="s"
    )
    swaps = swaps.set_index("transaction.timestamp")
    swaps = swaps[(swaps.amount0 != 0) & (swaps.amount1 != 0)]
    swaps = swaps.assign(price=abs(swaps.amount0 / swaps.amount1), vol=abs(swaps.amount0))
    count = 11
    while count > 10:
        prices = swaps.price.to_numpy()
        delta = 1 - prices[:-1] / prices[1:]
        dropped = np.flatnonzero(abs(delta) > 0.05)
        count = len(dropped)
        swaps = swaps.loc[~swaps.index.isin(swaps.index[dropped])]
    test = (swaps.index >= "2024-09-01") & (swaps.index < "2024-10-01")
    return swaps.loc[test, ["price", "vol"]].iloc[::-1].copy()


def calibrate(prices, volumes, variances, mu_range, x, av_w, W_initial, gamma, mu_bucket=650, epsilon=1e-60):
    """Columns: historical fee, model fee, mu (1000 if no fit), variance."""
    p, v = np.asarray(prices, dtype=float), np.asarray(volumes, dtype=float)
    if p.ndim != 1 or v.shape != p.shape or len(p) < 2:
        raise ValueError("Expected matching 1-D swap arrays")
    if not (np.isfinite(p).all() and np.isfinite(v).all() and (v > 0).all()
            and p.min() >= av_w and p.max() < (mu_bucket - len(x)//2)*av_w):
        raise ValueError("Outside the supported benchmark grid or nonpositive volume")
    out = np.zeros((len(p), 4))
    out[1:,0] = v[1:] * gamma
    out[1:,2] = 1000
    half = len(x) // 2
    a,b = p[:-1],p[1:]
    lo = (np.minimum(a,b)//av_w).astype(int)
    hi = (np.maximum(a,b)//av_w).astype(int)
    center = np.maximum(half+1, ((a+b)/(2*av_w)).astype(int))
    # Only buckets between consecutive prices can have positive reserve increments.
    for n in np.unique(hi-lo):
        ids = np.where(hi-lo == n)[0]
        slots = lo[ids,None] + np.arange(n+1)
        coord = slots-center[ids,None]+half
        if coord.min()<0 or coord.max()>=len(x):
            raise ValueError("Price step outside Gaussian support")
        L, U = np.sqrt(av_w*slots), np.sqrt(av_w*(slots+1))
        s0 = np.clip(np.sqrt(a[ids,None]), L, U)
        s1 = np.clip(np.sqrt(b[ids,None]), L, U)
        value = a[ids,None]*(1/s0-1/U) + (s0-L)
        flow = b[ids,None]*np.maximum(1/s1-1/s0,0) + np.maximum(s1-s0,0)
        factors = W_initial*gamma*flow/value
        for mu in mu_range:
            if not len(ids): break
            w = np.exp(-.5*(x[:,None]-mu)**2/variances)
            w /= w.sum(axis=0)
            np.maximum(w, epsilon, out=w)
            keep = np.ones(len(ids),dtype=bool)
            for start in range(0,len(ids),512):
                s = slice(start,start+512)
                fees = w[coord[s,0]]*factors[s,0,None]
                for j in range(1,n+1):
                    fees += w[coord[s,j]]*factors[s,j,None]
                row = ids[s]+1
                hist = out[row,0]
                k = np.abs(fees-hist[:,None]).argmin(axis=1)
                best = fees[np.arange(len(k)), k]
                good = np.abs(best/hist-1) <= .1
                out[row[good],1] = best[good]
                out[row[good],2] = mu
                out[row[good],3] = variances[k[good]]
                keep[s] = ~good
            ids,coord,factors = ids[keep],coord[keep],factors[keep]
    return out

def _simulate_flat(prices, fit, openings, grid, initial, tau, width, tvl, gamma, gas_price, x):
    """Apply the fitted liquidity and hold LP fees outside the working capital."""
    pairs, profile_id = np.unique(fit[:, 2:4], axis=0, return_inverse=True)
    profiles = np.zeros((len(pairs), len(x)))
    fitted = (pairs[:, 0] != 1000) & (pairs[:, 1] > 0)
    pdf = np.exp(-0.5 * (x - pairs[fitted, 0, None]) ** 2 / pairs[fitted, 1, None])
    profiles[fitted] = pdf / pdf.sum(axis=1, keepdims=True)

    principal = np.zeros(len(prices))
    principal[0] = initial
    fees = np.zeros(len(prices))
    total_gas = 0.0
    for start, end in zip(openings, np.r_[openings[1:], len(prices)]):
        epoch_prices = prices[start:end + 1]
        steps = len(epoch_prices) - 1
        if not steps:
            continue
        rows = slice(start + 1, start + steps + 1)
        fit_epoch = fit[rows]
        valid = fit_epoch[:, 2] != 1000
        center = np.digitize(epoch_prices[0], grid, right=True) - 1
        buckets = center + np.arange(-tau, tau + 1)
        # Match the original symmetric Flat allocation, correcting the center
        # weight for floating-point rounding in the full bucket vector.
        weights = np.zeros(len(grid) - 1)
        weights[buckets] = 1 / (2 * tau + 1)
        weights[center] = 0
        weights[center] = 1 - weights.sum()
        weights = weights[buckets][None, :]
        low, high = np.sqrt(grid[buckets + 1]), np.sqrt(grid[buckets])
        roots = np.clip(np.sqrt(epoch_prices[:, None]), low, high)
        token_x, token_y = 1 / roots - 1 / high, roots - low
        value = epoch_prices[:, None] * token_x + token_y
        growth = (value[1:] / value[:-1]) @ weights.T
        growth[~valid] = 1.0

        mint_cost = 2 * 215000 * gas_price * 10**(-9) * epoch_prices[0] * (2 * tau + 1)
        work = np.array([[principal[start] - mint_cost]])
        capital = np.cumprod(growth, axis=0) * work.T
        previous = np.vstack((work.T, capital[:-1]))
        inflow = (
            epoch_prices[1:, None] * np.maximum(np.diff(token_x, axis=0), 0)
            + np.maximum(np.diff(token_y, axis=0), 0)
        )
        rate = gamma * inflow / value[:-1]
        eligible = valid & (fit_epoch[:, 2] != -3)
        if eligible.any():
            mid = (epoch_prices[1:] + epoch_prices[:-1]) / 2
            mid = np.maximum(mid, width * (len(x) // 2 + 1))
            mid_bucket = np.digitize(mid[eligible], grid, right=True) - 1
            coord = mid_bucket[:, None] - buckets + len(x) // 2
            profile = profiles[
                profile_id[rows][eligible, None], np.clip(coord, 0, len(x) - 1)
            ]
            pool = tvl * np.maximum(np.where((coord >= 0) & (coord < len(x)), profile, 0), 1e-60)
            own = previous[eligible, :, None] * weights
            fees[rows][eligible] = (
                np.minimum(own, pool[:, None, :]) * rate[eligible, None, :]
            ).sum(axis=2)[:, 0]

        burn_cost = 215000 * gas_price * 10**(-9) * epoch_prices[-1] * (2 * tau + 1)
        capital[-1] -= burn_cost
        principal[rows] = capital[:, 0]
        total_gas += mint_cost
        total_gas += burn_cost
    return principal, fees, total_gas


def run_article_backtest(data_dir=Path(__file__).resolve().parent):
    """Compute the published comparison for Flat from the source swaps."""
    swaps = load_article_swaps(Path(data_dir))
    prices = swaps.price.to_numpy()
    tau, width, initial, tvl, gamma, gas_price = 5, 10, 1_000_000, 140_000_000, 0.0005, 20
    buckets = 650
    grid = np.arange(buckets * width, -width, -width)
    indices = np.digitize(prices, grid, right=True)
    openings = [0]
    for i, index in enumerate(indices):
        if abs(index - indices[openings[-1]]) > tau:
            openings.append(i)
    openings = np.asarray(openings)
    x = np.linspace(-3, 3, 401)
    fit = calibrate(prices, swaps.vol.to_numpy(), np.linspace(0.01, 10, 1500),
                    np.arange(-3, 3.5, 0.5), x, width, tvl, gamma)
    principal, fees, gas = _simulate_flat(
        prices, fit, openings, grid, initial, tau, width, tvl, gamma, gas_price, x
    )
    index = pd.DatetimeIndex(swaps.index, tz="UTC")
    fee_path = pd.Series(np.cumsum(fees), index=index)
    print(
        f"Бэктест статьи — {len(index):,} свопов, {len(openings) - 1} перестановки. "
        f"Без калибровки: {np.count_nonzero(fit[1:, 2] == 1000)} переходов."
    )
    return dict(
        price=pd.Series(prices, index=index),
        capital=pd.Series(principal, index=index) + fee_path,
        fees=fees.sum(),
        fee_path=fee_path,
        gas=gas,
        exchange_fees=0.,
        resets=len(openings) - 1,
        opening_swaps=openings,
        initial_width=(2 * tau + 1) * width,
    )
