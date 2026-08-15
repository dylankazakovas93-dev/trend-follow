"""Dylan's four chart observations, tested. 30m, IN-SAMPLE YEARS ONLY.

From the Pine, so we test the right line:
  p1 = plot(short_kalman, color = trend_col1)              <- THIN, coloured by its own 2-bar slope
  p2 = plot(long_kalman, linewidth = 2, color = trend_col) <- THICK, coloured by the crossover
In an uptrend short_kalman sits ABOVE long_kalman, so the upper line on the
chart is the FAST one and the thick lower line is the slow one. That matches
what Dylan described.

A: does the fast line's slope colour predict, or merely coincide?
B: pullback -- price wicks below the fast line and closes back above it
C: volatility regime -- can a trend even happen in low RVOL?
D: the indicator's own box retest (the "+" / "x" marks)
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import kalman_filter
from validate import mark_instrument_changes

IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]


def load(tfpath="out/bars_30m_full.parquet", short_len=50, long_len=150):
    b = pd.read_parquet(tfpath).sort_index()
    c, h, l = b.close.values, b.high.values, b.low.values
    sk = kalman_filter(c, short_len)
    lk = kalman_filter(c, long_len)
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    atr200 = pd.Series(tr).ewm(span=200, adjust=False).mean().values * 0.5   # Pine: ta.atr(200)*0.5
    atr50 = pd.Series(tr).ewm(span=50, adjust=False).mean().values
    return b, c, h, l, sk, lk, atr200, atr50


def boxes(c, h, l, sk, lk, atr200):
    """Reproduce lower_box / upper_box exactly as the Pine draws them."""
    n = len(c)
    up = sk > lk
    lb_top = np.full(n, np.nan); lb_bot = np.full(n, np.nan)
    ub_top = np.full(n, np.nan); ub_bot = np.full(n, np.nan)
    cur_lb = (np.nan, np.nan); cur_ub = (np.nan, np.nan)
    for i in range(1, n):
        if up[i] and not up[i-1]:
            cur_lb = (l[i] + atr200[i], l[i])          # top, bottom
        if up[i-1] and not up[i]:
            cur_ub = (h[i], h[i] - atr200[i])
        lb_top[i], lb_bot[i] = cur_lb
        ub_top[i], ub_bot[i] = cur_ub
    return up, lb_top, lb_bot, ub_top, ub_bot


def forward(c, h, l, idx, sig_idx, sig_dir, atr, horizon=12):
    """Symmetric ±1 ATR barrier plus fixed-horizon return, per signal."""
    n = len(c)
    rows = []
    for i, d in zip(sig_idx, sig_dir):
        if i + 1 >= n:
            continue
        e = c[i]; T = atr[i]
        j2 = min(i + 1 + 400, n)
        hh, ll = h[i+1:j2], l[i+1:j2]
        up = np.argmax(hh >= e + T) if (hh >= e + T).any() else np.inf
        dn = np.argmax(ll <= e - T) if (ll <= e - T).any() else np.inf
        hit = np.nan
        if not (up == np.inf and dn == np.inf):
            hit = 1.0 if ((d > 0) == (up < dn)) else 0.0
        k = min(i + horizon, n - 1)
        rows.append({"i": i, "t": idx[i], "dir": d, "barrier": hit,
                     "fwd": d * (c[k] - e), "fwd_atr": d * (c[k] - e) / T if T > 0 else np.nan})
    d = pd.DataFrame(rows)
    return d[d.t.dt.year.isin(IS)] if len(d) else d


def summarise(name, d, horizon):
    if len(d) < 30:
        return None
    yr = d.groupby(d.t.dt.year).fwd.sum()
    w = d.fwd[d.fwd > 0].sum(); ls = abs(d.fwd[d.fwd <= 0].sum())
    return {"test": name, "signals": len(d), "per yr": round(len(d)/8),
            "±1ATR barrier": f"{100*d.barrier.mean(nan_policy if False else 0):.1f}%" if False else f"{100*np.nanmean(d.barrier):.1f}%",
            f"mean {horizon}b (pts)": round(d.fwd.mean(), 1),
            f"mean {horizon}b (ATR)": round(d.fwd_atr.mean(), 3),
            "PF": round(w/ls, 3) if ls else np.inf,
            "profitable yrs": f"{int((yr>0).sum())}/8"}
