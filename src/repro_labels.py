"""Reproduce the on-chart labels: they fire on trend_up flips and print round(close,1)."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

bars = pd.read_parquet("out/bars_30m.parquet")
sk, lk, trend_up, slope_up, candle = indicator(bars.close.values)
bars["sk"], bars["lk"], bars["trend_up"], bars["candle"] = sk, lk, trend_up, candle

flip = trend_up != np.concatenate([[False], trend_up[:-1]])
flip[0] = False
lab = bars[flip].copy()
lab["dir"] = np.where(lab.trend_up, "UP", "DN")
lab["label"] = lab.close.round(1)
lab = lab.loc["2026-05-01":]
chi = lab.index.tz_convert("America/Chicago")
for t, c, d, l in zip(chi, lab.index, lab.dir, lab.label):
    txt = f"{l:.1f}".rstrip("0").rstrip(".") if l == round(l, 1) else f"{l}"
    print(f"{t:%Y-%m-%d %H:%M} CT  {d}  {txt}")
