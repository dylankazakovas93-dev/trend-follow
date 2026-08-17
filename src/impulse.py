"""Impulse -> pullback -> continuation research.

Hypothesis under test: the Kalman indicator may work as an execution /
continuation tool AFTER a sizeable directional move has already begun,
rather than as a predictor from an isolated box/line touch.

Causality: every quantity at bar i uses only bars <= i. ATR is the existing
canonical EWM(50) True Range used everywhere else in this project
(kalman_tests.load), unchanged. No parameter of the Kalman filter itself is
touched.

Session/exec engine, cost model, one-position-at-a-time, session-flat exit
all reuse engine.py / engine2.py exactly as used for every other test this
session.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import kalman_filter
from kalman_tests import boxes, IS

OOS = [2012, 2013, 2014, 2016, 2017, 2019, 2021, 2023, 2025]


def load_tf(path, short_len=50, long_len=150):
    b = pd.read_parquet(path).sort_index()
    c, h, l, o = b.close.values, b.high.values, b.low.values, b.open.values
    idx = b.index
    sk = kalman_filter(c, short_len)
    lk = kalman_filter(c, long_len)
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    atr200 = pd.Series(tr).ewm(span=200, adjust=False).mean().values * 0.5
    atr = pd.Series(tr).ewm(span=50, adjust=False).mean().values
    up, lbt, lbb, ubt, ubb = boxes(c, h, l, sk, lk, atr200)
    return dict(idx=idx, c=c, h=h, l=l, o=o, sk=sk, lk=lk, atr=atr,
                up=up, lbt=lbt, lbb=lbb, ubt=ubt, ubb=ubb)


def find_impulses(D, M=1.0, X=3):
    """Fresh-cross impulse events: first bar where the directional move over
    the preceding X completed bars first reaches >= M*ATR, causal (ATR at the
    signal bar itself, known at its own close)."""
    c, atr = D["c"], D["atr"]
    n = len(c)
    move = np.full(n, np.nan)
    move[X:] = (c[X:] - c[:-X]) / atr[X:]           # signed, +up / -down implied by sign
    up_ok = move >= M
    dn_ok = move <= -M
    up_prev = np.concatenate([[False], np.nan_to_num(up_ok[:-1], nan=False).astype(bool)])
    dn_prev = np.concatenate([[False], np.nan_to_num(dn_ok[:-1], nan=False).astype(bool)])
    up_fresh = np.nan_to_num(up_ok, nan=False).astype(bool) & ~up_prev
    dn_fresh = np.nan_to_num(dn_ok, nan=False).astype(bool) & ~dn_prev
    return dict(move=move, up_fresh=up_fresh, dn_fresh=dn_fresh, X=X, M=M)


def impulse_features(D, i, X, direction):
    """Extra descriptive stats for an impulse ending at bar i over window X."""
    c, h, l, atr = D["c"], D["h"], D["l"], D["atr"]
    seg_h, seg_l = h[i - X + 1:i + 1], l[i - X + 1:i + 1]
    net = abs(c[i] - c[i - X])
    path = float(np.sum(seg_h - seg_l))
    eff = net / path if path > 0 else np.nan
    ret = np.diff(np.log(c[i - X:i + 1]))
    rv = float(np.std(ret)) if len(ret) > 1 else np.nan
    return dict(net_pts=net, atr_norm=net / atr[i] if atr[i] > 0 else np.nan,
                efficiency=eff, impulse_rv=rv)


def find_pullback(D, i0, direction, P=0.5, max_bars=5):
    """After impulse ends at i0 (direction +1/-1), track the running extreme
    in the impulse direction, then find the first bar within max_bars where
    price has retraced >= P*ATR from that extreme. Returns None if it never
    qualifies within the window. Fully causal: extreme and ATR are both only
    ever taken from bars <= the bar being evaluated."""
    c, h, l, atr = D["c"], D["h"], D["l"], D["atr"]
    n = len(c)
    ext = c[i0]
    for k in range(1, max_bars + 1):
        j = i0 + k
        if j >= n:
            return None
        if direction > 0:
            ext = max(ext, h[j])
            depth = (ext - l[j]) / atr[j] if atr[j] > 0 else 0.0
        else:
            ext = min(ext, l[j])
            depth = (h[j] - ext) / atr[j] if atr[j] > 0 else 0.0
        if depth >= P:
            return dict(j=j, bars=k, depth=depth, extreme=ext)
    return None


def find_recovery(D, jp, direction, mode, pullback_low_or_high, extreme, max_bars=10):
    """After pullback completes at bar jp, find first bar satisfying the
    chosen recovery rule. mode in {'r1','r2','r3'}. Returns dict or None."""
    c, o, h, l = D["c"], D["o"], D["h"], D["l"]
    n = len(c)
    for k in range(0, max_bars + 1):      # k=0 allows same-bar-as-pullback recovery
        j = jp + k
        if j >= n or j - 1 < 0:
            return None
        if mode == "r1":
            ok = (c[j] > o[j]) if direction > 0 else (c[j] < o[j])
        elif mode == "r2":
            ok = (c[j] > h[j - 1]) if direction > 0 else (c[j] < l[j - 1])
        elif mode == "r3":
            mid = pullback_low_or_high + 0.5 * (extreme - pullback_low_or_high) if direction > 0 \
                else extreme + 0.5 * (pullback_low_or_high - extreme)
            ok = (c[j] >= mid) if direction > 0 else (c[j] <= mid)
        else:
            raise ValueError(mode)
        if ok:
            return dict(j=j, bars=k)
    return None


def kalman_tags(D, i0, jp_lo, jp_hi, direction):
    """Trend alignment at impulse end + whether the pullback interacted with
    the Kalman lines/box between i0 and jp_hi (inclusive)."""
    sk, lk, up = D["sk"], D["lk"], D["up"]
    lbt, lbb, ubt, ubb = D["lbt"], D["lbb"], D["ubt"], D["ubb"]
    n = len(sk)
    sk2 = sk[i0 - 2] if i0 - 2 >= 0 else np.nan
    lk2 = lk[i0 - 2] if i0 - 2 >= 0 else np.nan
    fast_slope_up = bool(sk[i0] > sk2) if np.isfinite(sk2) else None
    slow_slope_up = bool(lk[i0] > lk2) if np.isfinite(lk2) else None
    fast_above_slow = bool(up[i0])

    seg = slice(max(i0, 0), min(jp_hi + 1, n))
    touched_fast = touched_slow = touched_box = entered_box = False
    for j in range(seg.start, seg.stop):
        lo, hi = D["l"][j], D["h"][j]
        if lo <= sk[j] <= hi:
            touched_fast = True
        if lo <= lk[j] <= hi:
            touched_slow = True
        if direction > 0:
            bt, bb = lbt[j], lbb[j]
        else:
            bt, bb = ubt[j], ubb[j]
        if np.isfinite(bt) and lo <= bt and hi >= bb:
            touched_box = True
        if np.isfinite(bt) and lo >= bb and hi <= bt:
            entered_box = True
    return dict(fast_slope_up=fast_slope_up, slow_slope_up=slow_slope_up,
                fast_above_slow=fast_above_slow, touched_fast=touched_fast,
                touched_slow=touched_slow, touched_box=touched_box, entered_box=entered_box)
