"""Same rules as engine.py, but exits can be allowed to run past the session close.

Speed: the exit bar for a given signal does not depend on which other signals
were taken, so we precompute each signal's forward path once (running max-high
and min-low are monotone -> two searchsorted calls per config), then do a
sequential pass to enforce one-position-at-a-time.
"""
import numpy as np, pandas as pd


def precompute(m1, ts, iid, sess_last, cap):
    h, l, c = m1.high.values, m1.low.values, m1.close.values
    n = len(c)
    pos = m1.index.searchsorted(pd.DatetimeIndex(ts), side="left")
    paths = []
    for p in pos:
        if p >= n:
            paths.append(None); continue
        end = min(p + cap, n)
        ii = iid[p:end]
        bad = np.where(ii != ii[0])[0]
        k = bad[0] if len(bad) else end - p
        if k < 2:
            paths.append(None); continue
        paths.append({"p": p, "k": k,
                      "runmax": np.maximum.accumulate(h[p:p+k]),
                      "runmin": np.minimum.accumulate(l[p:p+k]),
                      "close": c[p:p+k],
                      "sess": min(sess_last[p] - p, k - 1)})
    return paths


def resolve(paths, px, dirs, atr, tp_m, sl_m, session_flat):
    """Exit offset and P&L for every signal independently."""
    N = len(paths)
    off = np.full(N, -1, dtype=np.int64)
    pnl = np.full(N, np.nan)
    how = np.array(["none"] * N, dtype=object)
    for i, pth in enumerate(paths):
        a = atr[i]
        if pth is None or not np.isfinite(a) or a <= 0:
            continue
        d, e = dirs[i], px[i]
        tp = e + d * tp_m * a
        sl = e - d * sl_m * a
        rmax, rmin, cc = pth["runmax"], pth["runmin"], pth["close"]
        if d > 0:
            i_tp = np.searchsorted(rmax, tp, side="left")
            i_sl = np.searchsorted(-rmin, -sl, side="left")
        else:
            i_tp = np.searchsorted(-rmin, -tp, side="left")
            i_sl = np.searchsorted(rmax, sl, side="left")
        limit = pth["sess"] if session_flat else pth["k"] - 1
        i_tp = i_tp if i_tp <= limit else 10**9
        i_sl = i_sl if i_sl <= limit else 10**9
        if i_tp == 10**9 and i_sl == 10**9:
            off[i] = limit
            pnl[i] = d * (cc[limit] - e)
            how[i] = "session_end" if session_flat and limit == pth["sess"] else "cap"
        elif i_sl <= i_tp:
            off[i] = i_sl; pnl[i] = -sl_m * a; how[i] = "sl"
        else:
            off[i] = i_tp; pnl[i] = tp_m * a; how[i] = "tp"
    return off, pnl, how


def sequential(paths, off, pnl, how, px, dirs, atr, sl_m, ts):
    """One position at a time, in signal order."""
    rows, busy, skipped = [], -1, 0
    for i, pth in enumerate(paths):
        if pth is None or off[i] < 0:
            continue
        start = pth["p"]
        if start <= busy:
            skipped += 1; continue
        end = start + off[i]
        busy = end
        rows.append({"i": i, "t": ts[i], "pts": pnl[i], "how": how[i], "mins": off[i],
                     "R": pnl[i] / (sl_m * atr[i]), "bps": 1e4 * pnl[i] / px[i]})
    df = pd.DataFrame(rows)
    df.attrs["skipped"] = skipped
    return df
