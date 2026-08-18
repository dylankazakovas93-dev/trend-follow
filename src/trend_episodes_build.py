"""Build resumption-event ledgers for every timeframe. Saves out/resumptions_<tf>.parquet
(all years, tagged is_year) -- reporting/testing elsewhere filters to IS only."""
import sys, time, pandas as pd
sys.path.insert(0, "src")
from trend_episodes import build_episode_ledger

TFS = [
    ("1m", "out/bars_1m_full.parquet", 1),
    ("3m", "out/bars_3m_full.parquet", 3),
    ("5m", "out/bars_5m_full.parquet", 5),
    ("15m", "out/bars_15m_full.parquet", 15),
    ("30m", "out/bars_30m_full.parquet", 30),
    ("60m", "out/bars_1h_full.parquet", 60),
]

t0 = time.time()
for name, path, mins in TFS:
    tt = time.time()
    b = pd.read_parquet(path).sort_index()
    per_bar, res = build_episode_ledger(b, mins)
    res.to_parquet(f"out/resumptions_{name}.parquet")
    n_is = int(res.is_year.sum()) if len(res) else 0
    print(f"{name}: bars={len(b)} resumptions={len(res)} (IS={n_is})  {time.time()-tt:.1f}s", flush=True)

print(f"total elapsed {time.time()-t0:.1f}s")
