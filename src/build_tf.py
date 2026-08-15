"""Streaming front-month bar builder at an arbitrary interval."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq

RAW = "/home/user/nq_raw/NQ_OHLCV_1S_2010_2026.parquet"
start, freq, out = sys.argv[1], sys.argv[2], sys.argv[3]
START = pd.Timestamp("2010-01-01", tz="UTC").value
f = pq.ParquetFile(RAW); md = f.metadata
parts = []
for i in range(md.num_row_groups):
    rg = md.row_group(i)
    st = next(rg.column(c).statistics for c in range(rg.num_columns)
              if rg.column(c).path_in_schema == "ts_event")
    if st.max < START:
        continue
    df = f.read_row_groups([i], columns=["ts_event","instrument_id","open","high","low","close","volume"]).to_pandas()
    df = df[df.ts_event >= START]
    if df.empty: continue
    df["ts"] = pd.to_datetime(df.ts_event, utc=True)
    df = df[df.close/1e9 >= 1000.0]
    if df.empty: continue
    chi = df.ts.dt.tz_convert("America/Chicago")
    df["session_date"] = (chi + pd.Timedelta(hours=7)).dt.date
    df["slot"] = df.ts.dt.floor(freq)
    g = df.groupby(["session_date","instrument_id","slot"])
    parts.append(pd.DataFrame({"open":g.open.first(),"high":g.high.max(),"low":g.low.min(),
                               "close":g.close.last(),"volume":g.volume.sum()}).reset_index())
raw = pd.concat(parts, ignore_index=True)
g = raw.groupby(["session_date","instrument_id","slot"])
raw = pd.DataFrame({"open":g.open.first(),"high":g.high.max(),"low":g.low.min(),
                    "close":g.close.last(),"volume":g.volume.sum()}).reset_index()
vol = raw.groupby(["session_date","instrument_id"]).volume.sum().reset_index()
front = vol.sort_values("volume").groupby("session_date").tail(1).set_index("session_date").instrument_id
raw["front_id"] = raw.session_date.map(front)
b = raw[raw.instrument_id == raw.front_id].sort_values("slot").set_index("slot")
for c in ["open","high","low","close"]:
    b[c] = b[c]/1e9
b.index.name = "bar_start_utc"
b[["open","high","low","close","volume"]].to_parquet(out)
print(f"{freq}: {len(b):,} bars  {b.index[0]} -> {b.index[-1]}")
