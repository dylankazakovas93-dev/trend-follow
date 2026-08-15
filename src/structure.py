"""Market-structure engine: higher highs / higher lows, with ATR tolerance.

Definition, per Dylan's spec:
  * Swings are confirmed pivots -- a pivot high at bar i needs `k` bars either
    side, so it is only KNOWN at bar i+k. The state at bar t uses only pivots
    confirmed at or before t. Nothing is used before it exists.
  * Structure is UP once we have a higher confirmed high AND a higher confirmed
    low. Bars in between are irrelevant -- consolidation is allowed, the swings
    do not need to be consecutive candles.
  * UP stays intact until price trades below (last confirmed swing low
    - tol * ATR). An undercut inside that tolerance does NOT break structure.
  * DOWN is the mirror.
"""
import numpy as np
import pandas as pd


def atr(high, low, close, n=14):
    prev = np.concatenate([[close[0]], close[:-1]])
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    return pd.Series(tr).ewm(span=n, adjust=False).mean().values


def confirmed_pivots(high, low, k=2):
    """Returns (idx_of_pivot, confirmed_at_bar, price, kind) with kind +1 high / -1 low.
    A pivot at i is confirmed at i+k -- never earlier."""
    n = len(high)
    piv = []
    for i in range(k, n - k):
        wh = high[i-k:i+k+1]
        wl = low[i-k:i+k+1]
        if high[i] == wh.max() and (high[i] > high[i-k:i]).all():
            piv.append((i, i + k, high[i], 1))
        elif low[i] == wl.min() and (low[i] < low[i-k:i]).all():
            piv.append((i, i + k, low[i], -1))
    piv.sort(key=lambda p: p[1])
    return piv


def structure_state(high, low, close, k=2, tol=0.2, atr_n=14):
    """+1 uptrend structure, -1 downtrend structure, 0 undefined/broken."""
    n = len(high)
    a = atr(high, low, close, atr_n)
    piv = confirmed_pivots(high, low, k)
    by_bar = {}
    for i, cb, px, kind in piv:
        by_bar.setdefault(cb, []).append((px, kind))

    state = np.zeros(n, int)
    inval = np.full(n, np.nan)          # the level that would break structure
    last_sh = prev_sh = None
    last_sl = prev_sl = None
    st = 0
    level = np.nan

    for t in range(n):
        # 1) break check FIRST, using the level known coming into this bar
        if st == 1 and not np.isnan(level) and low[t] < level:
            st = 0; level = np.nan
        elif st == -1 and not np.isnan(level) and high[t] > level:
            st = 0; level = np.nan

        # 2) absorb any pivots that become confirmed at this bar
        for px, kind in by_bar.get(t, []):
            if kind == 1:
                prev_sh, last_sh = last_sh, px
            else:
                prev_sl, last_sl = last_sl, px
            if last_sh is not None and prev_sh is not None and last_sl is not None and prev_sl is not None:
                if last_sh > prev_sh and last_sl > prev_sl:
                    st = 1
                elif last_sh < prev_sh and last_sl < prev_sl:
                    st = -1
            if st == 1 and last_sl is not None:
                level = last_sl - tol * a[t]
            elif st == -1 and last_sh is not None:
                level = last_sh + tol * a[t]

        state[t] = st
        inval[t] = level
    return state, inval, a


def resample_from_30m(bars, factor):
    """Session-anchored aggregation: group consecutive 30m bars within each
    exchange session. Handles DST and the maintenance break without a fixed
    clock grid."""
    d = bars.copy()
    d["_n"] = d.groupby("session_date").cumcount() // factor
    g = d.groupby(["session_date", "_n"])
    out = pd.DataFrame({
        "open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
        "close": g.close.last(), "volume": g.volume.sum(),
        "instrument_id": g.instrument_id.last(),
        "t": g.apply(lambda x: x.index[0], include_groups=False),
        "t_end": g.apply(lambda x: x.index[-1], include_groups=False),
    }).reset_index().set_index("t").sort_index()
    out.index.name = "bar_start_utc"
    return out
