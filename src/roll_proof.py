"""Is the roll jump a real overnight move, or two different contracts?

For each roll boundary, compare:
  (a) SPLICED   : old contract at 15:00  ->  NEW contract at next 08:30
  (b) SAME-CONTRACT: old contract at 15:00 -> OLD contract at next 08:30
(b) is what a trader actually holding the position experiences overnight.
"""
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc

RAW = "/home/user/nq_raw/NQ_OHLCV_1S_2010_2026.parquet"
IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]

bars = pd.read_parquet("out/bars_30m_full.parquet")
chi = bars.index.tz_convert("America/Chicago")
bars = bars.assign(hhmm=chi.hour*100+chi.minute,
                   session_date=pd.to_datetime((chi+pd.Timedelta(hours=7)).date))
rth = bars[(bars.hhmm >= 830) & (bars.hhmm < 1500)]
g = rth.groupby("session_date")
close15 = g.close.last(); open830 = g.close.first()
last_ts = g.apply(lambda d: d.index[-1], include_groups=False)
first_ts = g.apply(lambda d: d.index[0], include_groups=False)
iid = g.instrument_id.last()

info = pd.DataFrame({"c15": close15, "o830": open830, "t15": last_ts, "t830": first_ts, "id": iid})
info["next_id"] = info.id.shift(-1)
info["next_o830"] = info.o830.shift(-1)
info["next_t830"] = info.t830.shift(-1)
info = info.dropna()
rolls = info[(info.id != info.next_id) & (info.index.year.isin(IS))]
print(f"{len(rolls)} roll boundaries in the in-sample years\n")

f = pq.ParquetFile(RAW); md = f.metadata


def price_at(ts, instrument, window_s=1800):
    """Last trade price of `instrument` in the 30 min ending at ts."""
    hi = pd.Timestamp(ts).value + window_s * 10**9
    lo = pd.Timestamp(ts).value
    keep = []
    for i in range(md.num_row_groups):
        rg = md.row_group(i)
        st = next(rg.column(c).statistics for c in range(rg.num_columns)
                  if rg.column(c).path_in_schema == "ts_event")
        if not (st.max < lo or st.min >= hi):
            keep.append(i)
    if not keep:
        return np.nan
    t = f.read_row_groups(keep, columns=["ts_event", "instrument_id", "close"])
    t = t.filter((pc.field("ts_event") >= lo) & (pc.field("ts_event") < hi) &
                 (pc.field("instrument_id") == int(instrument)))
    if t.num_rows == 0:
        return np.nan
    return t.column("close")[-1].as_py() / 1e9


rows = []
for d, r in rolls.iterrows():
    old_next = price_at(r.next_t830, r.id)     # OLD contract, next morning
    if np.isnan(old_next):
        continue
    rows.append({
        "roll date": str(d.date()),
        "old id": int(r.id), "new id": int(r.next_id),
        "old @15:00": round(r.c15, 2),
        "NEW @08:30": round(r.next_o830, 2),
        "OLD @08:30": round(old_next, 2),
        "spliced move": round(r.next_o830 - r.c15, 1),
        "real move": round(old_next - r.c15, 1),
        "contract basis": round(r.next_o830 - old_next, 1),
    })
df = pd.DataFrame(rows)
print(df.to_string(index=False))
print(f"\nMean SPLICED overnight move on roll nights : {df['spliced move'].mean():>8.1f} pts")
print(f"Mean REAL overnight move on roll nights    : {df['real move'].mean():>8.1f} pts")
print(f"Mean contract basis (pure carry, not a move): {df['contract basis'].mean():>8.1f} pts")
df.to_csv("out/roll_proof.csv", index=False)
