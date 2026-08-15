"""Long AND short versions of both signals, with direction-aware returns.

Short mirrors:
  fast line : in a downtrend, price taps the fast line from below, closes back
              under it, with an UPPER wick of >= w of the bar range and the
              close at least x ATR below the line.
  box       : red candles, fresh touch of the red box, close below its bottom,
              then reaching x ATR below within k bars.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from retest_tests import build
from kalman_tests import IS

H = 15


def core(D, ev, dirs, name):
    c, idx = D["c"], D["idx"]
    n = len(c)
    ev = np.asarray(ev, dtype=int); dirs = np.asarray(dirs, dtype=float)
    keep = (ev >= 0) & (ev + H < n)
    ev, dirs = ev[keep], dirs[keep]
    keep = np.isin(idx.year[ev], IS)
    ev, dirs = ev[keep], dirs[keep]
    if len(ev) < 25:
        return None
    f = dirs * (c[ev + H] - c[ev])
    bps = 1e4 * f / c[ev]
    trimmed = bps[bps <= np.quantile(bps, 0.95)]
    yr = pd.Series(f).groupby(pd.Series(idx.year[ev]).values).sum()
    return {"variant": name, "n": len(ev), "per yr": round(len(ev)/8, 1),
            "per week": round(len(ev)/8/52, 2), "mean bps": round(bps.mean(), 2),
            "median bps": round(np.median(bps), 2), "win%": round(100*(f > 0).mean(), 1),
            "ex-top5%": round(trimmed.mean(), 2), "prof yrs": f"{int((yr>0).sum())}/8"}


def signals(D, w=0.6, x=0.25, bx=0.25, bk=3):
    c, h, l, sk, atr, up = D["c"], D["h"], D["l"], D["sk"], D["atr"], D["up"]
    b = D["b"]; o = b.open.values; n = len(c)
    rng = np.maximum(h - l, 1e-9)
    lo_wick = (np.minimum(o, c) - l) / rng
    up_wick = (h - np.maximum(o, c)) / rng
    lbt, lbb, ubt, ubb, cand = D["lbt"], D["lbb"], D["ubt"], D["ubb"], D["candle"]

    fl = np.where(up & (l <= sk) & (c > sk) & (lo_wick >= w) & ((c - sk) >= x*atr))[0]
    fs = np.where((~up) & (h >= sk) & (c < sk) & (up_wick >= w) & ((sk - c) >= x*atr))[0]

    def fresh(t):
        t = np.nan_to_num(t, nan=False).astype(bool)
        return t & ~np.concatenate([[False], t[:-1]])
    gl = fresh((l <= lbt) & (h >= lbb)) & (cand == 1) & (c > lbt)
    rs = fresh((h >= ubb) & (l <= ubt)) & (cand == -1) & (c < ubb)

    def disp(mask, level, sign):
        out = []
        for i in np.where(mask)[0]:
            for j in range(i+1, min(i+1+bk, n)):
                if sign * (c[j] - level[i]) >= bx * atr[i]:
                    out.append(j); break
        return np.array(out, dtype=int)
    bl = disp(gl, lbt, 1)
    bs = disp(rs, ubb, -1)
    return fl, fs, bl, bs
