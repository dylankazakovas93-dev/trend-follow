"""Q2: does a properly implemented Kalman detect intraday trends better?

BigBeluga's version vs a local-linear-trend Kalman with adaptive process noise
and a slope t-statistic signal. IN-SAMPLE YEARS ONLY for every reported number;
both filters run continuously so their recursive state is correct at each year's
start.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from proper_kalman import kalman_llt, state_from_tstat
from backtest import positions, summarize
from capture import zigzag
from lag import lag_profile

IS_YEARS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]


def is_mask(idx):
    return np.isin(idx.year, IS_YEARS)


def evaluate(name, state, bars, cost=1.0):
    close, high, low, idx = bars.close.values, bars.high.values, bars.low.values, bars.index
    m = is_mask(idx)
    # P&L: trades whose entry falls in an in-sample year
    tr = positions(state, close, idx)
    tr = tr[np.isin(tr.entry.dt.year, IS_YEARS)]
    s = summarize(tr, name, cost)
    # lag on 1% swings, pooled over in-sample years
    fr = []
    for y in IS_YEARS:
        sel = idx.year == y
        if sel.sum() < 500:
            continue
        fr.append(lag_profile(close[sel], state[sel], 0.01))
    d = pd.concat(fr) if fr else pd.DataFrame()
    w = d[~d.already]; det = w[w.detected]
    # symmetric barrier continuation, in-sample flips, +-60 pts
    ch = np.where(state[1:] != state[:-1])[0] + 1
    ch = ch[m[ch] & (state[ch] != 0)]
    win = loss = 0
    for i in ch:
        e = close[i]; dd = state[i]
        j2 = min(i+1+1500, len(close))
        h, l = high[i+1:j2], low[i+1:j2]
        if len(h) == 0: continue
        up = np.argmax(h >= e+60) if (h >= e+60).any() else np.inf
        dn = np.argmax(l <= e-60) if (l <= e-60).any() else np.inf
        if up == np.inf and dn == np.inf: continue
        fu = up < dn
        win += (dd > 0) == fu; loss += (dd > 0) != fu
    return {
        "signal": name,
        "trades": s["trades"], "win%": s["win%"],
        "gross": s["gross_pts"], "net@1pt": s["net_pts"], "PF": s["PF"],
        "1% detect": f"{100*w.detected.mean():.0f}%" if len(w) else "-",
        "1% med gone": f"{100*det.frac_gone.median():.0f}%" if len(det) else "-",
        "±60pt cont": f"{100*win/(win+loss):.1f}%" if win+loss else "-",
    }


if __name__ == "__main__":
    bars = pd.read_parquet("out/bars_30m_full.parquet")
    close = bars.close.values
    rows = []
    for s, l in [(50,150),(15,45)]:
        sk, lk, tu, su, c = indicator(close, s, l)
        rows.append(evaluate(f"BigBeluga {s}/{l}", np.where(tu,1,-1), bars))
    for q in (1e-5, 1e-4, 1e-3, 1e-2):
        for adaptive in (False, True):
            lvl, vel, ts = kalman_llt(close, q=q, r=1.0, adaptive=adaptive)
            st = state_from_tstat(ts, k_in=1.0)
            tag = "adaptive" if adaptive else "fixed   "
            rows.append(evaluate(f"LLT q={q:g} {tag}", st, bars))
    print("IN-SAMPLE YEARS ONLY:", IS_YEARS, "\n")
    print(pd.DataFrame(rows).to_string(index=False))
