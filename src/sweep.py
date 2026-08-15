"""Does making the engine faster catch 1% trends earlier -- and what does it cost?

Halving both lengths on 30m bars is equivalent to keeping them on 15m bars, so a
length sweep covers the 'use a faster timeframe' axis without rebuilding bars.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from backtest import positions, summarize
from lag import lag_profile

bars = pd.read_parquet("out/bars_30m_long.parquet")
close, idx = bars.close.values, bars.index

combos = [(10, 30), (15, 45), (25, 75), (50, 150), (100, 300), (150, 450)]
rows = []
for s, l in combos:
    sk, lk, trend_up, slope_up, candle = indicator(close, s, l)
    state = np.where(trend_up, 1, -1)
    d1 = lag_profile(close, state, 0.01)
    w1 = d1[~d1.already]; det1 = w1[w1.detected]
    d5 = lag_profile(close, state, 0.05)
    w5 = d5[~d5.already]; det5 = w5[w5.detected]
    tr = positions(state, close, idx)
    g = summarize(tr, "x", 0.0); n1 = summarize(tr, "x", 1.0)
    rows.append({
        "lengths": f"{s}/{l}",
        "flips": g["trades"],
        "1% detected": f"{100*w1.detected.mean():.0f}%",
        "1% med gone": f"{100*det1.frac_gone.median():.0f}%",
        "1% in 1st half": f"{100*(det1.frac_gone<0.5).mean():.0f}%",
        "5% med gone": f"{100*det5.frac_gone.median():.0f}%",
        "gross pts": g["gross_pts"],
        "net@1pt": n1["net_pts"],
        "PF": g["PF"],
    })
print("2014 -> 2026-08-06, 30m NQ front month, always-in crossover state\n")
print(pd.DataFrame(rows).to_string(index=False))
