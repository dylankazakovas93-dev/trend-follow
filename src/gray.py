"""Codex's narrower question: after a primary flip, do we trade every colour
resumption out of gray, or only the FIRST confirmed colour and then hold?

A  crossover only, ignore colour entirely
B  every green/red run, flat on gray          (trade every resumption)
C  first confirmed colour after a primary flip, then hold to the next flip
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from backtest import positions, summarize

def rule_c(trend_up, candle):
    """Arm on each primary flip; enter on first candle agreeing with the new
    primary direction; hold until the primary flips again."""
    n = len(trend_up)
    st = np.zeros(n, int)
    armed, pos = False, 0
    for i in range(1, n):
        if trend_up[i] != trend_up[i-1]:
            armed, pos = True, 0
        want = 1 if trend_up[i] else -1
        if armed and candle[i] == want:
            pos, armed = want, False
        st[i] = pos
    return st

bars = pd.read_parquet("out/bars_30m_long.parquet")
close, idx = bars.close.values, bars.index
rows = []
for s, l in [(50,150),(25,75),(15,45)]:
    sk,lk,tu,su,c = indicator(close,s,l)
    for nm, st in [("A ignore colour", np.where(tu,1,-1)),
                   ("B every resumption", c),
                   ("C first colour, then hold", rule_c(tu,c))]:
        tr = positions(st, close, idx)
        x = summarize(tr, nm, 1.0)
        rows.append({"lengths":f"{s}/{l}", "rule":nm, "trades":x["trades"],
                     "win%":x["win%"], "gross":x["gross_pts"], "net@1pt":x["net_pts"], "PF":x["PF"]})
d = pd.DataFrame(rows)
print("2014 -> 2026-08-06\n")
print(d.to_string(index=False))
print("\n\nSecond half only (2020-07 onward):\n")
m = idx >= pd.Timestamp("2020-07-01", tz="UTC")
rows=[]
for s,l in [(50,150),(25,75),(15,45)]:
    sk,lk,tu,su,c = indicator(close,s,l)
    for nm, st in [("A ignore colour", np.where(tu,1,-1)),
                   ("B every resumption", c),
                   ("C first colour, then hold", rule_c(tu,c))]:
        tr = positions(st[m], close[m], idx[m])
        x = summarize(tr, nm, 1.0)
        rows.append({"lengths":f"{s}/{l}", "rule":nm, "trades":x["trades"],
                     "win%":x["win%"], "net@1pt":x["net_pts"], "PF":x["PF"]})
print(pd.DataFrame(rows).to_string(index=False))
