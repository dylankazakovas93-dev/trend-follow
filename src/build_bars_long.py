"""Stream the whole file row-group by row-group and build front-month 30m bars.
Memory stays bounded to one row group; only aggregated bars are retained."""
import numpy as np, pandas as pd, pyarrow.parquet as pq

RAW = "/home/user/nq_raw/NQ_OHLCV_1S_2010_2026.parquet"
START = pd.Timestamp("2014-01-01", tz="UTC").value
f = pq.ParquetFile(RAW)
md = f.metadata
parts = []
for i in range(md.num_row_groups):
    rg = md.row_group(i)
    st = None
    for c in range(rg.num_columns):
        if rg.column(c).path_in_schema == "ts_event":
            st = rg.column(c).statistics
            break
    if st.max < START:
        continue
    t = f.read_row_groups([i], columns=["ts_event", "instrument_id", "open", "high", "low", "close", "volume"])
    df = t.to_pandas()
    df = df[df.ts_event >= START]
    if df.empty:
        continue
    df["ts"] = pd.to_datetime(df.ts_event, utc=True)
    df = df[df.close / 1e9 >= 1000.0]
    if df.empty:
        continue
    chi = df.ts.dt.tz_convert("America/Chicago")
    df["session_date"] = (chi + pd.Timedelta(hours=7)).dt.date
    df["slot"] = df.ts.dt.floor("30min")
    g = df.groupby(["session_date", "instrument_id", "slot"])
    part = pd.DataFrame({
        "open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
        "close": g.close.last(), "volume": g.volume.sum(), "n": g.size(),
    }).reset_index()
    parts.append(part)
    if i % 25 == 0:
        print(f"rg {i}/{md.num_row_groups}  parts={len(parts)}", flush=True)

raw = pd.concat(parts, ignore_index=True)
# merge partial slots that straddled a row-group boundary
g = raw.groupby(["session_date", "instrument_id", "slot"])
raw = pd.DataFrame({
    "open": g.open.first(), "high": g.high.max(), "low": g.low.min(),
    "close": g.close.last(), "volume": g.volume.sum(), "n": g["n"].sum(),
}).reset_index()

# front month = highest total volume per session date
vol = raw.groupby(["session_date", "instrument_id"]).volume.sum().reset_index()
front = vol.sort_values("volume").groupby("session_date").tail(1).set_index("session_date").instrument_id
raw["front_id"] = raw.session_date.map(front)
bars = raw[raw.instrument_id == raw.front_id].copy()
bars = bars.sort_values("slot").set_index("slot")
for c in ["open", "high", "low", "close"]:
    bars[c] = bars[c] / 1e9
bars.index.name = "bar_start_utc"
bars[["open", "high", "low", "close", "volume", "instrument_id", "session_date"]].to_parquet("out/bars_30m_long.parquet")
print("bars:", len(bars), bars.index[0], "->", bars.index[-1])
