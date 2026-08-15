"""Rejection tests at the fast line, reported in NQ points and hit rates.

All returns are also given in basis points of the price at signal time, so that
2010 at 2,000 and 2026 at 30,000 are comparable. Baseline rows are the
unconditional forward move from any bar, which is what everything must beat.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from retest_tests import build
from kalman_tests import IS

HOR = (1, 9, 15)


def measure(D, ev, name, horizons=HOR):
    c, idx, atr = D["c"], D["idx"], D["atr"]
    n = len(c)
    ev = np.asarray(ev)
    ev = ev[(ev + max(horizons) < n)]
    if len(ev) == 0:
        return None
    yrs = idx.year[ev]
    keep = np.isin(yrs, IS)
    ev = ev[keep]
    if len(ev) < 40:
        return None
    out = {"signal": name, "n": len(ev), "per yr": round(len(ev)/8),
           "avg NQ px": round(c[ev].mean())}
    for H in horizons:
        f = c[ev + H] - c[ev]
        bps = 1e4 * f / c[ev]
        out[f"{H}b pts"] = round(f.mean(), 1)
        out[f"{H}b bps"] = round(bps.mean(), 2)
        out[f"{H}b win%"] = round(100 * (f > 0).mean(), 1)
    yr = pd.Series(c[ev + horizons[-1]] - c[ev]).groupby(pd.Series(idx.year[ev]).values).sum()
    out["prof yrs"] = f"{int((yr>0).sum())}/8"
    return out


def baseline(D, horizons=HOR):
    c, idx = D["c"], D["idx"]
    n = len(c)
    ev = np.arange(0, n - max(horizons))
    ev = ev[np.isin(idx.year[ev], IS)]
    return measure(D, ev, "-- BASELINE: every bar --", horizons)
