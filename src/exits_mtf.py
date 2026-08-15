"""Bracket exits sized by ATR from a chosen timeframe, simulated on 1m bars.

Two things change versus the 30m-only version:
  * the bracket can be sized by 30m, 5m or 1m ATR -- these are not just rescalings
    of each other, because 1m ATR reacts to very recent microstructure volatility
    while 30m ATR is smooth
  * the path is walked on 1-MINUTE bars, so which barrier was touched first is
    resolved far more accurately than 30m OHLC allows

Per signal we precompute the running max-high and min-low of the forward 1m path.
Both are monotone, so every (tp, sl) pair is two searchsorted calls.
"""
import numpy as np, pandas as pd


def atr_series(df, n=50):
    h, l, c = df.high.values, df.low.values, df.close.values
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    return pd.Series(tr).ewm(span=n, adjust=False).mean().values


def prepare(m1, entries_ts, dirs, cap=1440):
    """Forward 1m path for each signal: running extremes and closes."""
    h, l, c = m1.high.values, m1.low.values, m1.close.values
    iid = m1.instrument_id.values
    entries_ts = pd.DatetimeIndex(entries_ts)
    pos = m1.index.searchsorted(entries_ts, side="left")   # first 1m bar at/after entry ts
    paths = []
    for p, d in zip(pos, dirs):
        if p >= len(c):
            paths.append(None); continue
        end = min(p + cap, len(c))
        seg = slice(p, end)
        hh, ll, cc, ii = h[seg], l[seg], c[seg], iid[seg]
        bad = np.where(ii != ii[0])[0]                     # contract change ends the trade
        k = bad[0] if len(bad) else len(cc)
        if k < 2:
            paths.append(None); continue
        paths.append((np.maximum.accumulate(hh[:k]), np.minimum.accumulate(ll[:k]), cc[:k]))
    return paths


def run_grid(paths, entry_px, dirs, atr_at_entry, tp_m, sl_m):
    """Returns points P&L per signal for one (tp_m, sl_m) pair."""
    out = np.full(len(paths), np.nan)
    for k, pth in enumerate(paths):
        if pth is None or not np.isfinite(atr_at_entry[k]) or atr_at_entry[k] <= 0:
            continue
        runmax, runmin, cc = pth
        e, d, a = entry_px[k], dirs[k], atr_at_entry[k]
        tp = e + d * tp_m * a
        sl = e - d * sl_m * a
        if d > 0:
            i_tp = np.searchsorted(runmax, tp, side="left")           # runmax is nondecreasing
            i_sl = len(runmin) - np.searchsorted(-runmin[::-1], -sl, side="left")
            i_sl = np.searchsorted(-runmin, -sl, side="left")         # -runmin nondecreasing
        else:
            i_tp = np.searchsorted(-runmin, -tp, side="left")
            i_sl = np.searchsorted(runmax, sl, side="left")
        i_tp = i_tp if i_tp < len(cc) else np.inf
        i_sl = i_sl if i_sl < len(cc) else np.inf
        if i_tp == np.inf and i_sl == np.inf:
            out[k] = d * (cc[-1] - e)
        elif i_sl <= i_tp:                                            # ties -> stop (conservative)
            out[k] = -sl_m * a
        else:
            out[k] = tp_m * a
    return out
