"""Backtest the two readings of the indicator on 30m front-month NQ.

RULE A "labels"  : the flips the chart actually labels -> trend_up (crossover).
                   Always in the market, reverse on each flip.
RULE B "candles" : Dylan's rule -> green long, red short, gray flat.
                   candle = +1 (trend_up AND slope up) / -1 (down AND slope down) / 0.
Both enter on the close of the bar whose state changed. No lookahead.
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

POINT = 20.0  # $ per NQ point


def positions(state, close, index):
    """state: array of -1/0/+1 per bar. Trade at that bar's close."""
    trades = []
    pos, entry, entry_t = 0, np.nan, None
    for i in range(len(state)):
        s = state[i]
        if s != pos:
            if pos != 0:
                trades.append((entry_t, index[i], pos, entry, close[i], pos * (close[i] - entry)))
            if s != 0:
                entry, entry_t = close[i], index[i]
            pos = s
    if pos != 0:
        trades.append((entry_t, index[-1], pos, entry, close[-1], pos * (close[-1] - entry)))
    return pd.DataFrame(trades, columns=["entry", "exit", "dir", "px_in", "px_out", "pts"])


def summarize(tr, name, cost_pts=1.0):
    if len(tr) == 0:
        return None
    net = tr.pts - cost_pts
    wins, losses = tr[tr.pts > 0], tr[tr.pts <= 0]
    return {
        "rule": name,
        "trades": len(tr),
        "wins": len(wins),
        "losses": len(losses),
        "win%": round(100 * len(wins) / len(tr), 1),
        "gross_pts": round(tr.pts.sum(), 1),
        "net_pts": round(net.sum(), 1),
        "net_$": round(net.sum() * POINT),
        "avg_win": round(wins.pts.mean(), 1) if len(wins) else 0,
        "avg_loss": round(losses.pts.mean(), 1) if len(losses) else 0,
        "PF": round(wins.pts.sum() / abs(losses.pts.sum()), 3) if len(losses) and losses.pts.sum() != 0 else float("inf"),
    }


if __name__ == "__main__":
    bars = pd.read_parquet("out/bars_30m.parquet")
    sk, lk, trend_up, slope_up, candle = indicator(bars.close.values)
    close = bars.close.values
    idx = bars.index

    rule_a = np.where(trend_up, 1, -1)
    rule_b = candle

    for label, lo, hi in [("FULL 2025-09 -> 2026-08-06", None, None),
                          ("JULY 1 -> AUG 6 2026", "2026-07-01", "2026-08-07")]:
        m = np.ones(len(bars), bool) if lo is None else ((idx >= lo) & (idx < hi))
        print(f"\n===== {label} =====")
        rows = []
        for nm, st in [("A crossover (labels)", rule_a), ("B candles (green/red/gray)", rule_b)]:
            tr = positions(st[m], close[m], idx[m])
            r = summarize(tr, nm)
            rows.append(r)
            if lo is not None:
                print(f"\n-- {nm} trade list --")
                t2 = tr.copy()
                t2["entry"] = t2.entry.dt.tz_convert("America/Chicago").dt.strftime("%m-%d %H:%M")
                t2["exit"] = t2.exit.dt.tz_convert("America/Chicago").dt.strftime("%m-%d %H:%M")
                t2["dir"] = np.where(t2.dir > 0, "LONG", "SHORT")
                t2["pts"] = t2.pts.round(2)
                print(t2.to_string(index=False))
        print(f"\n-- summary: {label} --")
        print(pd.DataFrame(rows).to_string(index=False))
