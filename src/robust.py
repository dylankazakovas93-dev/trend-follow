"""Is the faster setting real or just the best of six guesses?

Split the sample and check every combo in both halves independently, plus
year-by-year consistency for the leaders.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from backtest import positions, summarize

bars = pd.read_parquet("out/bars_30m_long.parquet")
close, idx = bars.close.values, bars.index
combos = [(10,30),(15,45),(20,60),(25,75),(35,105),(50,150),(100,300)]
split = pd.Timestamp("2020-07-01", tz="UTC")

print("Net points after 1.0 pt round trip, two independent halves\n")
rows=[]
for s,l in combos:
    sk,lk,tu,su,c = indicator(close,s,l)
    st = np.where(tu,1,-1)
    r={"lengths":f"{s}/{l}"}
    for nm,m in [("1st half 2014-2020",idx<split),("2nd half 2020-2026",idx>=split)]:
        tr=positions(st[m],close[m],idx[m]); x=summarize(tr,"x",1.0)
        r[nm]=x["net_pts"]; r[nm+" n"]=x["trades"]
    rows.append(r)
d=pd.DataFrame(rows)
print(d.to_string(index=False))

print("\n\nYear-by-year net points after 1.0 pt, leading candidates vs baseline\n")
yr=idx.year
out=[]
for y in sorted(set(yr)):
    m=yr==y
    r={"year":y}
    for s,l in [(15,45),(25,75),(50,150)]:
        sk,lk,tu,su,c = indicator(close,s,l)
        st=np.where(tu,1,-1)
        tr=positions(st[m],close[m],idx[m]); x=summarize(tr,"x",1.0)
        r[f"{s}/{l}"]=x["net_pts"] if x else 0
    out.append(r)
d2=pd.DataFrame(out)
print(d2.to_string(index=False))
print("\npositive years:", {c:int((d2[c]>0).sum()) for c in ["15/45","25/75","50/150"]}, f"of {len(d2)}")
