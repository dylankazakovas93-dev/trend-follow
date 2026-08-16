"""Canonical execution for per-trade bracket distances.

Identical policy to the repository engine: run to target or stop, 3-day cap,
one position at a time, same-bar ambiguity resolved as the stop, forced exit at
a contract change. The only change is that SL/TP are supplied per trade.
"""
import numpy as np, pandas as pd

COST_PTS = 1.0          # canonical round-trip assumption used elsewhere in this repo


def execute(paths, entry_px, dirs, sl_pts, tp_pts, t, cost=0.0):
    rows, busy = [], -1
    for i, pth in enumerate(paths):
        if pth is None:
            continue
        p = pth["p"]
        if p <= busy:
            continue
        e, d = entry_px[i], dirs[i]
        tp = e + d * tp_pts[i]
        sl = e - d * sl_pts[i]
        rmax, rmin, cc = pth["runmax"], pth["runmin"], pth["close"]
        lim = pth["k"] - 1
        if d > 0:
            i_tp = np.searchsorted(rmax, tp, side="left")
            i_sl = np.searchsorted(-rmin, -sl, side="left")
        else:
            i_tp = np.searchsorted(-rmin, -tp, side="left")
            i_sl = np.searchsorted(rmax, sl, side="left")
        i_tp = i_tp if i_tp <= lim else 10**9
        i_sl = i_sl if i_sl <= lim else 10**9
        if i_tp == 10**9 and i_sl == 10**9:
            off, pnl, how = lim, d * (cc[lim] - e), "cap"
        elif i_sl <= i_tp:
            off, pnl, how = i_sl, -sl_pts[i], "sl"
        else:
            off, pnl, how = i_tp, tp_pts[i], "tp"
        busy = p + off
        rows.append({"i": i, "t": t[i], "pts": pnl - cost, "how": how, "mins": off,
                     "R": (pnl - cost) / sl_pts[i], "bps": 1e4 * (pnl - cost) / e,
                     "sl_pts": sl_pts[i], "tp_pts": tp_pts[i], "entry": e})
    df = pd.DataFrame(rows)
    return df


def stats(df, label=""):
    if len(df) < 10:
        return None
    y = df.groupby(df.t.dt.year)
    gp = df.bps[df.bps > 0].sum(); gl = abs(df.bps[df.bps <= 0].sum())
    yr = y.bps.sum()
    s = (df.bps.values > 0).astype(int); mx = cur = 0
    for v in s:
        cur = 0 if v else cur + 1; mx = max(mx, cur)
    return {"label": label, "n": len(df), "wins": int((df.bps > 0).sum()),
            "losses": int((df.bps <= 0).sum()),
            "win%": round(100 * (df.bps > 0).mean(), 1),
            "PF": round(gp / gl, 3) if gl > 0 else np.inf,
            "grossP": round(gp), "grossL": round(gl),
            "exp_bps": round(df.bps.mean(), 2), "exp_R": round(df.R.mean(), 3),
            "net_pts": round(df.pts.sum()),
            "mean_SL": round(df.sl_pts.mean(), 1), "med_SL": round(df.sl_pts.median(), 1),
            "p95_SL": round(df.sl_pts.quantile(.95), 1),
            "mean_TP": round(df.tp_pts.mean(), 1), "med_TP": round(df.tp_pts.median(), 1),
            "p95_TP": round(df.tp_pts.quantile(.95), 1),
            "maxStreak": mx, "profYrs": int((yr > 0).sum()), "nYrs": int(yr.size),
            "worstYr": round(yr.min()), "tp%": round(100*(df.how == "tp").mean(), 1),
            "sl%": round(100*(df.how == "sl").mean(), 1),
            "cap%": round(100*(df.how == "cap").mean(), 1)}


def yearly(df, label=""):
    out = []
    for yv, g in df.groupby(df.t.dt.year):
        gp = g.bps[g.bps > 0].sum(); gl = abs(g.bps[g.bps <= 0].sum())
        s = (g.bps.values > 0).astype(int); mx = cur = 0
        for v in s:
            cur = 0 if v else cur + 1; mx = max(mx, cur)
        out.append({"label": label, "year": int(yv), "trades": len(g),
                    "wins": int((g.bps > 0).sum()), "losses": int((g.bps <= 0).sum()),
                    "win%": round(100*(g.bps > 0).mean(), 1),
                    "PF": round(gp/gl, 3) if gl > 0 else np.inf,
                    "exp_bps": round(g.bps.mean(), 2), "exp_R": round(g.R.mean(), 3),
                    "net_pts": round(g.pts.sum()),
                    "mean_SL": round(g.sl_pts.mean(), 1), "med_SL": round(g.sl_pts.median(), 1),
                    "p95_SL": round(g.sl_pts.quantile(.95), 1),
                    "mean_TP": round(g.tp_pts.mean(), 1), "med_TP": round(g.tp_pts.median(), 1),
                    "p95_TP": round(g.tp_pts.quantile(.95), 1), "maxStreak": mx})
    return pd.DataFrame(out)
