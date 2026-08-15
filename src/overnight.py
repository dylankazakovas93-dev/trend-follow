"""Can anything usefully condition the overnight hold?

Baseline is holding long every night. A filter only earns its keep if it beats
that -- skipping nights is only worth it if the skipped nights were bad.
Tested: Kaufman efficiency ratio, the day's own RTH return, volatility,
and the Kalman state. IN-SAMPLE YEARS ONLY.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]

bars = pd.read_parquet("out/bars_30m_full.parquet")
chi = bars.index.tz_convert("America/Chicago")
bars = bars.assign(hhmm=chi.hour*100 + chi.minute,
                   session_date=pd.to_datetime((chi + pd.Timedelta(hours=7)).date))
bars["is_rth"] = (bars.hhmm >= 830) & (bars.hhmm < 1500)
close = bars.close.values
sk, lk, tu, _, _ = indicator(close, 50, 150)
bars["st"] = np.where(tu, 1, -1)


def er(x, n):
    """Kaufman efficiency ratio: net move / summed absolute moves."""
    out = np.full(len(x), np.nan)
    dif = np.abs(np.diff(x, prepend=x[0]))
    for i in range(n, len(x)):
        s = dif[i-n+1:i+1].sum()
        out[i] = abs(x[i] - x[i-n]) / s if s > 0 else np.nan
    return out


bars["er20"] = er(close, 20)
bars["er50"] = er(close, 50)
ret = np.diff(np.log(close), prepend=0.0)
bars["vol50"] = pd.Series(ret).rolling(50).std().values

d = bars[bars.index.year.isin(IS)]
rth = d[d.is_rth]
g = rth.groupby("session_date")
o, c = g.close.first(), g.close.last()
day = pd.DataFrame({
    "rth_ret": c - o,
    "on_ret": o.shift(-1) - c,
    "st": g.st.last(),
    "er20": g.er20.last(),
    "er50": g.er50.last(),
    "vol50": g.vol50.last(),
}).dropna()

base = day.on_ret
print(f"BASELINE: long every night, n={len(base)}, total {base.sum():,.0f} pts, "
      f"mean {base.mean():.2f}, t={base.mean()/(base.std()/np.sqrt(len(base))):.2f}\n")

def report(name, sel, sign=1):
    r = day.on_ret[sel] * sign
    if len(r) < 40:
        return None
    return {"filter": name, "nights": len(r), "% of nights": round(100*len(r)/len(day)),
            "total": round(r.sum()), "mean": round(r.mean(), 2),
            "t": round(r.mean()/(r.std()/np.sqrt(len(r))), 2),
            "vs baseline mean": round(r.mean() - base.mean(), 2)}

rows = []
for col in ["er20", "er50"]:
    q = day[col].quantile([.33, .67]).values
    rows.append(report(f"{col} low  (choppy)", day[col] <= q[0]))
    rows.append(report(f"{col} mid", (day[col] > q[0]) & (day[col] < q[1])))
    rows.append(report(f"{col} high (clean trend)", day[col] >= q[1]))
q = day.vol50.quantile([.33, .67]).values
rows.append(report("vol low", day.vol50 <= q[0]))
rows.append(report("vol high", day.vol50 >= q[1]))
q = day.rth_ret.quantile([.33, .67]).values
rows.append(report("RTH day was weak", day.rth_ret <= q[0]))
rows.append(report("RTH day was strong", day.rth_ret >= q[1]))
rows.append(report("Kalman green at 15:00", day.st == 1))
rows.append(report("Kalman red at 15:00", day.st == -1))
print(pd.DataFrame([r for r in rows if r]).to_string(index=False))
