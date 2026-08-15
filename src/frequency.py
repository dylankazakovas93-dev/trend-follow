"""Can either signal run at 1-2 trades/week and still pay?

Two questions, both answered directly:
  1. MARGINAL COHORT -- when we loosen a threshold to gain frequency, how do the
     trades we ADD perform on their own? A weaker signal is fine; a losing one
     is not.
  2. OUTLIER DEPENDENCE -- median alongside mean, and the mean recomputed with
     the top 5% of winners removed. If trimming kills it, rare trades carry it.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from retest_tests import build
from box_lab import base_events
from kalman_tests import IS

H = 15


def core(D, ev, name):
    c, idx = D["c"], D["idx"]
    n = len(c)
    ev = np.asarray(sorted(set(np.asarray(ev, dtype=int).tolist())))
    ev = ev[(ev >= 0) & (ev + H < n)]
    ev = ev[np.isin(idx.year[ev], IS)]
    if len(ev) < 25:
        return None
    f = c[ev + H] - c[ev]
    bps = 1e4 * f / c[ev]
    cut = np.quantile(bps, 0.95)
    trimmed = bps[bps <= cut]
    yr = pd.Series(f).groupby(pd.Series(idx.year[ev]).values).sum()
    return {"variant": name, "n": len(ev), "per yr": round(len(ev)/8, 1),
            "per week": round(len(ev)/8/52, 2),
            "mean bps": round(bps.mean(), 2), "median bps": round(np.median(bps), 2),
            "win%": round(100*(f > 0).mean(), 1),
            "mean ex-top5%": round(trimmed.mean(), 2),
            "prof yrs": f"{int((yr>0).sum())}/8"}


def build_signals(D):
    c, h, l, sk, atr, up = D["c"], D["h"], D["l"], D["sk"], D["atr"], D["up"]
    b = D["b"]; o = b.open.values
    n = len(c)
    rng = np.maximum(h - l, 1e-9)
    wick = (np.minimum(o, c) - l) / rng
    tap = up & (l <= sk) & (c > sk)

    fast = {}
    for w in (0.6, 0.5, 0.4, 0.3, 0.0):
        for x in (0.25, 0.0):
            fast[(w, x)] = np.where(tap & (wick >= w) & ((c - sk) >= x*atr))[0]

    ev, lbt = base_events(D)
    base = ev & (c > lbt)
    bi = np.where(base)[0]
    box = {}
    for x in (1.0, 0.5, 0.25):
        for k in (1, 3, 5):
            e = []
            for i in bi:
                for j in range(i+1, min(i+1+k, n)):
                    if c[j] - lbt[i] >= x*atr[i]:
                        e.append(j); break
            box[(x, k)] = np.array(e)
    box[("none", 0)] = bi
    box[("tap only", 0)] = np.where(ev)[0]
    return fast, box
