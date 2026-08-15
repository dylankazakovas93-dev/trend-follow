"""Bracket-exit simulation for the box-displacement legs.

TP and SL are multiples of ATR(50) at entry. Walk forward bar by bar:
  - if the stop level is touched, the trade is a loss at -SL
  - if the target is touched, the trade is a win at +TP
  - if BOTH are touched inside the same bar the outcome is ambiguous from OHLC
    alone, so we assume the STOP filled first. That is the pessimistic reading
    and the honest default; the optimistic version is reported alongside so the
    size of the assumption is visible.
  - a trade still open after `cap` bars exits at that bar's close
  - a trade is force-closed at a contract change

Everything is in R multiples and in basis points of entry price.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from validate import mark_instrument_changes
from kalman_tests import IS


def simulate(c, h, l, entries, dirs, atr, roll, tp_mult, sl_mult, cap=200, optimistic=False):
    n = len(c)
    out = []
    for i, d in zip(entries, dirs):
        if i + 1 >= n:
            continue
        e = c[i]; a = atr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        tp = e + d * tp_mult * a
        sl = e - d * sl_mult * a
        res = None
        for j in range(i + 1, min(i + 1 + cap, n)):
            if roll[j]:
                res = (d * (c[j] - e), "roll", j - i); break
            hit_tp = (h[j] >= tp) if d > 0 else (l[j] <= tp)
            hit_sl = (l[j] <= sl) if d > 0 else (h[j] >= sl)
            if hit_tp and hit_sl:
                res = ((tp_mult * a, "tp", j - i) if optimistic else (-sl_mult * a, "sl", j - i)); break
            if hit_tp:
                res = (tp_mult * a, "tp", j - i); break
            if hit_sl:
                res = (-sl_mult * a, "sl", j - i); break
        if res is None:
            j = min(i + cap, n - 1)
            res = (d * (c[j] - e), "timeout", j - i)
        out.append({"i": i, "pts": res[0], "how": res[1], "bars": res[2],
                    "R": res[0] / (sl_mult * a), "bps": 1e4 * res[0] / e})
    return pd.DataFrame(out)


def summarise(df, idx, tp, sl, label=""):
    if len(df) == 0:
        return None
    d = df[np.isin(idx.year[df.i.values], IS)]
    if len(d) < 25:
        return None
    wins = d.bps[d.bps > 0]; losses = d.bps[d.bps <= 0]
    yr = pd.Series(d.bps.values).groupby(pd.Series(idx.year[d.i.values]).values).sum()
    return {"TP/SL": f"{tp}/{sl} ATR", "RR": round(tp/sl, 2), "n": len(d),
            "win%": round(100*(d.bps > 0).mean(), 1),
            "PF": round(wins.sum()/abs(losses.sum()), 3) if len(losses) and losses.sum() != 0 else np.inf,
            "exp bps": round(d.bps.mean(), 2), "exp R": round(d.R.mean(), 3),
            "med bars": int(d.bars.median()),
            "timeout%": round(100*(d.how == "timeout").mean(), 1),
            "prof yrs": f"{int((yr>0).sum())}/8", "label": label}
