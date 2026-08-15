"""Build front-month 30m bars from the canonical 1s parquet.

Convention: bars are [start, end) labelled at start, UTC clock-aligned.
30m divides the hour, and CME session boundaries fall on the hour/half-hour,
so clock alignment matches TradingView's session-anchored alignment.
Empty intervals stay absent (no synthetic bars).
"""
import sys
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

RAW = "/home/user/nq_raw/NQ_OHLCV_1S_2010_2026.parquet"


def _overlapping_row_groups(f, lo_ns, hi_ns):
    md = f.metadata
    keep = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        for c in range(rg.num_columns):
            col = rg.column(c)
            if col.path_in_schema == "ts_event":
                st = col.statistics
                if not (st.max < lo_ns or st.min >= hi_ns):
                    keep.append(i)
                break
    return keep


def load_seconds(start, end):
    lo_ns = pd.Timestamp(start, tz="UTC").value
    hi_ns = pd.Timestamp(end, tz="UTC").value
    f = pq.ParquetFile(RAW)
    rgs = _overlapping_row_groups(f, lo_ns, hi_ns)
    t = f.read_row_groups(rgs, columns=["ts_event", "instrument_id", "open", "high", "low", "close", "volume"])
    t = t.filter((pc.field("ts_event") >= lo_ns) & (pc.field("ts_event") < hi_ns))
    df = t.to_pandas()
    df["ts"] = pd.to_datetime(df.ts_event, utc=True)
    return df


def pick_front_month(df, min_price=1000.0):
    """Front month = highest-volume instrument per session date, among ID/price
    scales consistent with the NQ index level. Splice is non-adjusted, matching
    TradingView's default continuous contract."""
    px = df.close / 1e9
    cand = df[px >= min_price].copy()
    chi = cand.ts.dt.tz_convert("America/Chicago")
    cand["session_date"] = (chi + pd.Timedelta(hours=7)).dt.date  # rolls at 17:00 Chicago
    vol = cand.groupby(["session_date", "instrument_id"]).volume.sum().reset_index()
    front = vol.sort_values("volume").groupby("session_date").tail(1)
    front = front.set_index("session_date").instrument_id
    cand["front_id"] = cand.session_date.map(front)
    out = cand[cand.instrument_id == cand.front_id]
    return out, front


def to_bars(sec, minutes=30):
    step = pd.Timedelta(minutes=minutes)
    idx = sec.ts.dt.floor(step)
    g = sec.groupby(idx)
    bars = pd.DataFrame({
        "open": g.open.first() / 1e9,
        "high": g.high.max() / 1e9,
        "low": g.low.min() / 1e9,
        "close": g.close.last() / 1e9,
        "volume": g.volume.sum(),
        "seconds": g.size(),
    })
    bars.index.name = "bar_start_utc"
    return bars


if __name__ == "__main__":
    start, end, mins, outpath = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    sec = load_seconds(start, end)
    print(f"seconds loaded: {len(sec):,}")
    front, fmap = pick_front_month(sec)
    print(f"front-month seconds: {len(front):,}")
    print("contract splice:")
    changes = fmap[fmap != fmap.shift(1)]
    for d, i in changes.items():
        print(f"   from {d}: instrument_id {i}")
    bars = to_bars(front, mins)
    bars.to_parquet(outpath)
    print(f"bars: {len(bars):,}  {bars.index[0]} -> {bars.index[-1]}")
