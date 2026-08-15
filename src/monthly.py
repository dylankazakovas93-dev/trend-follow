import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from backtest import positions, summarize

path = sys.argv[1] if len(sys.argv) > 1 else "out/bars_30m.parquet"
bars = pd.read_parquet(path)
sk, lk, trend_up, slope_up, candle = indicator(bars.close.values)
close, idx = bars.close.values, bars.index
rules = {"A crossover": np.where(trend_up, 1, -1), "B candles": candle}

months = pd.PeriodIndex(idx, freq="M").unique()
rows = []
for m in months:
    sel = pd.PeriodIndex(idx, freq="M") == m
    if sel.sum() < 20:
        continue
    r = {"month": str(m)}
    for nm, st in rules.items():
        tr = positions(st[sel], close[sel], idx[sel])
        s = summarize(tr, nm)
        r[f"{nm} net"] = s["net_pts"] if s else 0
        r[f"{nm} n"] = s["trades"] if s else 0
    rows.append(r)
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print("\nTOTALS:", {c: round(df[c].sum(), 1) for c in df.columns if c != "month"})
pos = (df["A crossover net"] > 0).sum()
print(f"\nA crossover: {pos}/{len(df)} months positive")
print(f"B candles:   {(df['B candles net']>0).sum()}/{len(df)} months positive")
