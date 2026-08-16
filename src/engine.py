"""Sequential execution engine. One position at a time, session-flat, no leakage.

Rules enforced:
  1. ONE POSITION AT A TIME. Signals arriving while a trade is open are skipped
     and counted, not silently taken.
  2. FLAT BY SESSION END. Every trade is force-closed at the last bar before
     16:00 America/Chicago (trading stops there; 16:00-17:00 is the maintenance
     break and the session rolls at 17:00). P&L at that close is recorded.
  3. NO LEAKAGE. The ATR used to size the bracket is taken from the last bar
     that CLOSED STRICTLY BEFORE the entry timestamp, on whichever timeframe.
  4. Force-close at a contract change.
Every exit is labelled so the mix can be inspected.
"""
import numpy as np, pandas as pd


def atr_series(df, n=50):
    h, l, c = df.high.values, df.low.values, df.close.values
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    return pd.Series(tr).ewm(span=n, adjust=False).mean().values


def atr_at(df, values, ts):
    """Value from the last bar that had CLOSED by ts.

    Bars are labelled at their start, so the bar at index i covers [t_i, t_i+1)
    and is complete at t_{i+1}. searchsorted(ts, "left") gives the first bar
    starting at or after ts; the bar before it is the last one whose interval
    ended at or before ts, so it is known at ts and is the correct one to use.
    (An earlier version stepped back twice, which discarded a bar of genuinely
    available information without being any safer.)"""
    s = pd.Series(values, index=df.index)
    pos = df.index.searchsorted(pd.DatetimeIndex(ts), side="left") - 1
    out = np.full(len(ts), np.nan)
    ok = pos >= 0
    out[ok] = s.values[pos[ok]]
    return out


def session_end_index(m1):
    """For each 1m bar, the index of the last bar in its own session."""
    chi = m1.index.tz_convert("America/Chicago")
    sess = pd.Series((chi + pd.Timedelta(hours=7)).date, index=m1.index)
    grp = sess.values
    last = np.zeros(len(m1), dtype=np.int64)
    end = len(m1) - 1
    for i in range(len(m1) - 1, -1, -1):
        if i < len(m1) - 1 and grp[i] != grp[i + 1]:
            end = i
        last[i] = end
    return last


def run(m1, sig_ts, sig_dir, sig_px, atr_entry, tp_m, sl_m, sess_last, iid, cap=1440):
    """Sequential walk. Returns a trade DataFrame."""
    h, l, c = m1.high.values, m1.low.values, m1.close.values
    n = len(c)
    pos = m1.index.searchsorted(pd.DatetimeIndex(sig_ts), side="left")
    trades, skipped, busy_until = [], 0, -1
    for k in range(len(sig_ts)):
        p = pos[k]
        a = atr_entry[k]
        if p >= n or not np.isfinite(a) or a <= 0:
            continue
        if p <= busy_until:
            skipped += 1
            continue
        e, d = sig_px[k], sig_dir[k]
        tp = e + d * tp_m * a
        sl = e - d * sl_m * a
        hard = min(sess_last[p], p + cap, n - 1)      # session end OR holding cap
        out = None
        for j in range(p, hard + 1):
            if iid[j] != iid[p]:
                out = (d * (c[j - 1] - e), "roll", j); break
            hit_tp = (h[j] >= tp) if d > 0 else (l[j] <= tp)
            hit_sl = (l[j] <= sl) if d > 0 else (h[j] >= sl)
            if hit_tp and hit_sl:
                out = (-sl_m * a, "ambiguous->sl", j); break
            if hit_tp:
                out = (tp_m * a, "tp", j); break
            if hit_sl:
                out = (-sl_m * a, "sl", j); break
        if out is None:
            why = "session_end" if hard == sess_last[p] else "cap"
            out = (d * (c[hard] - e), why, hard)
        busy_until = out[2]
        trades.append({"entry_i": p, "exit_i": out[2], "dir": d, "px": e,
                       "pts": out[0], "how": out[1], "mins": out[2] - p,
                       "R": out[0] / (sl_m * a), "bps": 1e4 * out[0] / e,
                       "t": m1.index[p]})
    df = pd.DataFrame(trades)
    df.attrs["skipped"] = skipped
    return df
