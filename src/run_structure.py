"""Run the structure engine on 30m / 1h / 4h and cross-compare. IS YEARS ONLY."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from structure import structure_state, resample_from_30m
from backtest import positions, summarize
from validate import assert_contiguous, mark_instrument_changes

IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]
TOL, K = 0.2, 2

bars = pd.read_parquet("out/bars_30m_full.parquet").sort_index()
assert_contiguous(bars.index, "30m bars")           # fails loudly on calendar jumps
print(f"30m bars {len(bars):,}  {bars.index[0].date()} -> {bars.index[-1].date()}")

tf = {"30m": bars}
for name, factor in [("1h", 2), ("4h", 8)]:
    tf[name] = resample_from_30m(bars, factor)
    print(f"{name} bars {len(tf[name]):,}")

state = {}
for name, b in tf.items():
    st, inval, a = structure_state(b.high.values, b.low.values, b.close.values, k=K, tol=TOL)
    state[name] = pd.Series(st, index=b.index)
    tf[name] = b.assign(state=st, inval=inval, atr=a)

print("\nTime spent in each structure state (all bars):")
for name in ["30m", "1h", "4h"]:
    s = state[name]
    print(f"  {name:>3}:  up {100*(s==1).mean():5.1f}%   down {100*(s==-1).mean():5.1f}%   "
          f"undefined {100*(s==0).mean():5.1f}%   flips {int((s.diff()!=0).sum()):,}")

# --- align higher timeframes onto the 30m clock using COMPLETED bars only ---
al = pd.DataFrame(index=bars.index)
al["s30"] = state["30m"].values
for name in ["1h", "4h"]:
    b = tf[name]
    done_at = b.t_end.values + np.timedelta64(30, "m")     # bar is known only after it closes
    pos = np.searchsorted(done_at, bars.index.values, side="right") - 1
    v = np.where(pos >= 0, b.state.values[np.clip(pos, 0, None)], 0)
    al[f"s{name}"] = v

print("\nAgreement between timeframes (all bars):")
print(f"  30m == 4h : {100*(al.s30==al.s4h).mean():.1f}%")
print(f"  30m == 1h : {100*(al.s30==al.s1h).mean():.1f}%")
print(f"  all three agree and non-zero: {100*((al.s30==al.s1h)&(al.s1h==al.s4h)&(al.s30!=0)).mean():.1f}%")

close, idx = bars.close.values, bars.index
rolls = mark_instrument_changes(bars.instrument_id.values)

def ev(name, st):
    st = np.asarray(st).copy()
    st[rolls] = 0                                  # never hold across a contract change
    tr = positions(st, close, idx)
    tr = tr[np.isin(tr.entry.dt.year, IS)]
    if len(tr) == 0: return None
    s = summarize(tr, name, 1.0)
    # symmetric barrier on entries
    ch = np.where(st[1:] != st[:-1])[0] + 1
    ch = ch[np.isin(idx.year[ch], IS) & (st[ch] != 0)]
    w = l = 0
    for i in ch:
        e = close[i]; d = st[i]; j2 = min(i+1+1500, len(close))
        h, lo = bars.high.values[i+1:j2], bars.low.values[i+1:j2]
        if len(h) == 0: continue
        up = np.argmax(h >= e+60) if (h >= e+60).any() else np.inf
        dn = np.argmax(lo <= e-60) if (lo <= e-60).any() else np.inf
        if up == np.inf and dn == np.inf: continue
        fu = up < dn
        w += (d > 0) == fu; l += (d > 0) != fu
    s["±60pt"] = f"{100*w/(w+l):.1f}%" if w+l else "-"
    return s

rows = []
rows.append(ev("30m structure alone", al.s30))
rows.append(ev("1h structure alone", al.s1h))
rows.append(ev("4h structure alone", al.s4h))
rows.append(ev("4h filter + 30m entry", np.where(al.s30 == al.s4h, al.s30, 0)))
rows.append(ev("4h filter + 1h entry", np.where(al.s1h == al.s4h, al.s1h, 0)))
rows.append(ev("all three aligned", np.where((al.s30 == al.s1h) & (al.s1h == al.s4h), al.s30, 0)))
print("\nIN-SAMPLE YEARS, 1 pt round-trip cost, flat across contract rolls\n")
print(pd.DataFrame([r for r in rows if r])[
    ["rule","trades","win%","gross_pts","net_pts","PF","±60pt"]].to_string(index=False))
