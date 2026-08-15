"""Are the 2-3% swings the state gets 'wrong' actually counter-trend legs?

A zigzag leg is not an economically distinct trend. A 2-3% leg is often a
pullback inside a larger move -- in which case a trend filter SHOULD be on the
other side of it. Split small-leg accuracy by whether the leg runs with or
against the larger swing that contains it.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from capture import zigzag

bars = pd.read_parquet("out/bars_30m_long.parquet")
close = bars.close.values
sk, lk, trend_up, slope_up, candle = indicator(close)
state = np.where(trend_up, 1, -1)

parent = zigzag(close, 0.05)          # large structure
par_dir = np.zeros(len(close), int)
for a, b in zip(parent[:-1], parent[1:]):
    par_dir[a:b] = 1 if close[b] > close[a] else -1

child = zigzag(close, 0.02)           # the legs we scored before
rows = []
for a, b in zip(child[:-1], child[1:]):
    if b - a < 2 or par_dir[a] == 0:
        continue
    sign = 1 if close[b] > close[a] else -1
    rows.append({
        "pct": 100 * abs(close[b] - close[a]) / close[a],
        "with_parent": sign == par_dir[a],
        "right_side": (state[a:b] == sign).mean(),
    })
d = pd.DataFrame(rows)
d["bucket"] = pd.cut(d.pct, [0, 3, 5, 8, 100], labels=["2-3%", "3-5%", "5-8%", "8%+"])

print("Right-side %% of each leg, split by alignment with the containing 5% trend:\n")
t = d.groupby(["bucket", "with_parent"], observed=True).agg(
    n=("pct", "size"), right_side=("right_side", lambda s: round(100 * s.mean(), 1))).reset_index()
t["leg"] = np.where(t.with_parent, "with the larger trend", "AGAINST it (a pullback)")
print(t[["bucket", "leg", "n", "right_side"]].to_string(index=False))
