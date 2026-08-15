"""Box retests split by candle colour, line retests, and regime conditioners.

Conditioners, all causal:
  rvol_rank : 100-bar realised vol, ranked against its own trailing 2000 bars
  rel_vol   : bar volume / 20-bar mean volume
  hurst     : variance-scaling exponent over a trailing window.
              H > 0.5 persistent/trending, H < 0.5 mean-reverting.
              This is the closest practical stand-in for "rough volatility":
              it measures how the market's own roughness scales with horizon.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import kalman_filter
from kalman_tests import load, boxes, IS

HOR = (1, 9, 15)


def hurst_rolling(logp, win=250, step=5, lags=(1, 2, 4, 8, 16)):
    n = len(logp)
    out = np.full(n, np.nan)
    L = np.log(np.array(lags, float))
    for i in range(win, n, step):
        w = logp[i-win:i]
        v = []
        for k in lags:
            d = w[k:] - w[:-k]
            v.append(np.var(d))
        v = np.array(v)
        if (v <= 0).any():
            continue
        slope = np.polyfit(L, np.log(v), 1)[0]
        out[i] = slope / 2.0
    return pd.Series(out).ffill().values


def build():
    b, c, h, l, sk, lk, atr200, atr50 = load()
    idx = b.index
    up, lbt, lbb, ubt, ubb = boxes(c, h, l, sk, lk, atr200)
    sk2 = np.concatenate([[np.nan]*2, sk[:-2]])
    slope_up, slope_dn = sk > sk2, sk < sk2
    candle = np.where(up & slope_up, 1, np.where((~up) & slope_dn, -1, 0))

    ret = np.diff(np.log(c), prepend=0.0)
    rv = pd.Series(ret).rolling(100).std().values
    rvr = pd.Series(rv).rolling(2000).rank(pct=True).values
    relv = b.volume.values / pd.Series(b.volume.values).rolling(20).mean().values
    H = hurst_rolling(np.log(c))
    return dict(b=b, idx=idx, c=c, h=h, l=l, sk=sk, lk=lk, atr=atr50, up=up,
                lbt=lbt, lbb=lbb, ubt=ubt, ubb=ubb, candle=candle,
                rvr=rvr, relv=relv, hurst=H)


def fwd_table(D, ev_idx, label_cols, horizons=HOR):
    """Forward LONG returns in points and in ATR at each horizon."""
    c, atr, idx = D["c"], D["atr"], D["idx"]
    n = len(c)
    rows = []
    for i in ev_idx:
        if i + max(horizons) >= n:
            continue
        r = {"i": i, "t": idx[i], "atr": atr[i]}
        for Hh in horizons:
            r[f"f{Hh}"] = c[i + Hh] - c[i]
            r[f"a{Hh}"] = (c[i + Hh] - c[i]) / atr[i] if atr[i] > 0 else np.nan
        for k, v in label_cols.items():
            r[k] = v[i]
        rows.append(r)
    d = pd.DataFrame(rows)
    return d[d.t.dt.year.isin(IS)] if len(d) else d


def show(d, by, horizons=HOR, mind=40):
    g = d.groupby(by, observed=True)
    agg = {"n": ("i", "size")}
    for Hh in horizons:
        agg[f"{Hh}b pts"] = (f"f{Hh}", "mean")
        agg[f"{Hh}b ATR"] = (f"a{Hh}", "mean")
    out = g.agg(**agg)
    return out[out.n >= mind].round(3)
