"""Session-conditioned tests. IN-SAMPLE YEARS ONLY.

Unlike every filter tried so far, session timing is NOT derived from the two
Kalman lines -- it is exogenous. Overnight drift in equity index futures is
also a well-documented effect independent of any indicator, so this is tested
on its own first, before any conditioning on the signal.

RTH  = [08:30, 15:00) America/Chicago
ETH  = the overnight stretch, 17:00 prior day -> 08:30
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

IS_YEARS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]

bars = pd.read_parquet("out/bars_30m_full.parquet")
chi = bars.index.tz_convert("America/Chicago")
bars = bars.assign(
    ct=chi,
    hhmm=chi.hour * 100 + chi.minute,
    session_date=pd.to_datetime((chi + pd.Timedelta(hours=7)).date),
)
bars["is_rth"] = (bars.hhmm >= 830) & (bars.hhmm < 1500)

# --- unconditional: what do the two clocks earn on their own? ---
rows = []
for y_set, tag in [(IS_YEARS, "in-sample years")]:
    d = bars[bars.index.year.isin(y_set)]
    g = d[d.is_rth].groupby("session_date")
    rth_open = g.close.first(); rth_close = g.close.last()
    rth_ret = (rth_close - rth_open).dropna()
    # overnight = this session's RTH open minus previous session's RTH close
    on_ret = (rth_open - rth_close.shift(1)).dropna()
    for nm, r in [("RTH  08:30->15:00", rth_ret), ("Overnight 15:00->08:30", on_ret)]:
        rows.append({"window": nm, "sessions": len(r), "total_pts": round(r.sum()),
                     "mean_pts": round(r.mean(), 2), "median": round(r.median(), 2),
                     "%positive": round(100 * (r > 0).mean(), 1),
                     "t_stat": round(r.mean() / (r.std() / np.sqrt(len(r))), 2)})
print("UNCONDITIONAL buy-and-hold by clock, in-sample years, NQ points per session\n")
print(pd.DataFrame(rows).to_string(index=False))

# --- now condition the overnight hold on the signal state at the RTH close ---
close = bars.close.values
for s, l in [(15, 45), (50, 150)]:
    sk, lk, tu, su, cand = indicator(close, s, l)
    bars[f"st_{s}"] = np.where(tu, 1, -1)

print("\n\nOVERNIGHT HOLD, direction set by the signal at 15:00, exit at 08:30\n")
out = []
d = bars[bars.index.year.isin(IS_YEARS)]
rth = d[d.is_rth]
g = rth.groupby("session_date")
rth_open = g.close.first(); rth_close = g.close.last()
for s in (15, 50):
    st_at_close = g[f"st_{s}"].last()
    nxt_open = rth_open.shift(-1)
    move = (nxt_open - rth_close).dropna()
    st = st_at_close.reindex(move.index)
    for nm, sel in [("long only when green", st == 1), ("short only when red", st == -1),
                    ("both directions", st.notna())]:
        r = move[sel] * (st[sel] if nm == "both directions" else 1)
        if nm == "short only when red":
            r = -move[sel]
        out.append({"lengths": f"{s}/{s*3}", "rule": nm, "n": len(r),
                    "total_pts": round(r.sum()), "mean": round(r.mean(), 2),
                    "%pos": round(100 * (r > 0).mean(), 1),
                    "t_stat": round(r.mean() / (r.std() / np.sqrt(len(r))), 2)})
print(pd.DataFrame(out).to_string(index=False))
