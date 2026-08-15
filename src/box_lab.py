"""Systematic exploration of the green-box retest.

Base event: green candles, fresh touch of the green box, close above the box top.
Then: displacement on the tap bar, displacement within 1-3 bars, trend
efficiency, volatility regime, Hurst.

ENTRY TIMING RULE: if a condition can only be evaluated at bar i+k, the entry
is the close of bar i+k and all returns are measured from there. Anything else
reports the condition as if it were a return.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from retest_tests import build
from kalman_tests import IS

HOR = (1, 9, 15)


def stats(D, entry_idx, name, horizons=HOR):
    c, idx = D["c"], D["idx"]
    n = len(c)
    ev = np.asarray(entry_idx, dtype=int)
    ev = ev[(ev >= 0) & (ev + max(horizons) < n)]
    ev = ev[np.isin(idx.year[ev], IS)]
    if len(ev) < 40:
        return None
    out = {"variant": name, "n": len(ev), "per yr": round(len(ev)/8)}
    for H in horizons:
        f = c[ev + H] - c[ev]
        out[f"{H}b pts"] = round(f.mean(), 1)
        if H == max(horizons):
            out[f"{H}b bps"] = round((1e4 * f / c[ev]).mean(), 2)
            out[f"{H}b win%"] = round(100 * (f > 0).mean(), 1)
    f = c[ev + max(horizons)] - c[ev]
    yr = pd.Series(f).groupby(pd.Series(idx.year[ev]).values).sum()
    out["prof yrs"] = f"{int((yr>0).sum())}/8"
    return out


def trend_efficiency(c, up):
    """Kaufman ER measured over the CURRENT trend run only, causally."""
    n = len(c)
    er = np.full(n, np.nan)
    start = 0
    absmove = 0.0
    for i in range(1, n):
        if up[i] != up[i-1]:
            start, absmove = i, 0.0
        absmove += abs(c[i] - c[i-1])
        if i - start >= 5 and absmove > 0:
            er[i] = abs(c[i] - c[start]) / absmove
    return er


def base_events(D):
    c, h, l = D["c"], D["h"], D["l"]
    lbt, lbb, cand = D["lbt"], D["lbb"], D["candle"]
    touch = np.nan_to_num((l <= lbt) & (h >= lbb), nan=False).astype(bool)
    fresh = touch & ~np.concatenate([[False], touch[:-1]])
    return fresh & (cand == 1), lbt
