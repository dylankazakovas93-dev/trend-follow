"""Zone-entry quality tests: penetration depth, close quality, 5m refinement.

Outcome metric throughout: forward move 15 x 30m bars (7.5h) in bps of entry
price, direction-signed. Baseline (any bar) = 1.86 bps.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from retest_tests import build
from kalman_tests import boxes
from kalman import kalman_filter

IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]
H = 15


def base(D):
    c, h, l = D["c"], D["h"], D["l"]
    lbt, lbb, ubt, ubb = D["lbt"], D["lbb"], D["ubt"], D["ubb"]
    cand, atr = D["candle"], D["atr"]
    o = D["b"].open.values
    rng = np.maximum(h - l, 1e-9)
    # penetration BELOW the green box bottom / ABOVE the red box top, in ATR
    pen_l = np.where(l < lbb, (lbb - l) / atr, 0.0)
    pen_s = np.where(h > ubt, (h - ubt) / atr, 0.0)
    # where the bar closed inside its own range (1.0 = at the high)
    pos_in_range = (c - l) / rng
    return dict(c=c, h=h, l=l, o=o, lbt=lbt, lbb=lbb, ubt=ubt, ubb=ubb,
                cand=cand, atr=atr, pen_l=pen_l, pen_s=pen_s, pir=pos_in_range)


def fresh(mask):
    m = np.nan_to_num(mask, nan=False).astype(bool)
    return m & ~np.concatenate([[False], m[:-1]])


def score(D, idx_long, idx_short, name):
    c, ix = D["c"], D["idx"]
    n = len(c)
    ev = np.concatenate([idx_long, idx_short])
    dr = np.concatenate([np.ones(len(idx_long)), -np.ones(len(idx_short))])
    k = (ev + H < n) & np.isin(ix.year[ev], IS)
    ev, dr = ev[k], dr[k]
    if len(ev) < 40:
        return None
    f = dr * (c[ev + H] - c[ev])
    bps = 1e4 * f / c[ev]
    yr = pd.Series(bps).groupby(pd.Series(ix.year[ev]).values).sum()
    return {"variant": name, "n": len(ev), "per_yr": round(len(ev) / 8),
            "bps": round(bps.mean(), 2), "median": round(np.median(bps), 2),
            "win%": round(100 * (f > 0).mean(), 1),
            "profYrs": f"{int((yr > 0).sum())}/8"}
