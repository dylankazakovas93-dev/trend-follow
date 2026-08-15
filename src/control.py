"""Control: does MFE/MAE > 1 actually mean anything?

Run the identical filter and identical measurement on a driftless series built
by IID-bootstrapping the real 30m returns. That destroys every trend, every
autocorrelation, every regime -- there is provably nothing to detect. If
MFE/MAE still comes out well above 1, the ratio is manufactured by the exit
rule, not by predictive power.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from proper_kalman import kalman_llt, state_from_tstat

rng = np.random.default_rng(0)
bars = pd.read_parquet("out/bars_30m_full.parquet")
real_close = bars.close.values
ret = np.diff(np.log(real_close))
rng_hl = (bars.high.values - bars.low.values) / bars.close.values


def measure(close, high, low, state):
    n = len(close)
    ch = np.where(state[1:] != state[:-1])[0] + 1
    ch = ch[state[ch] != 0]
    mfe = []; mae = []; real = []
    for i in ch:
        e = close[i]; d = state[i]; j = i + 1
        while j < n and state[j] == d:
            j += 1
        if j >= n: continue
        h, l = high[i+1:j+1], low[i+1:j+1]
        mfe.append((h.max()-e) if d > 0 else (e-l.min()))
        mae.append((e-l.min()) if d > 0 else (h.max()-e))
        real.append(d * (close[j]-e))
    mfe = np.array(mfe); mae = np.array(mae); real = np.array(real)
    return len(real), mfe.mean(), mae.mean(), mfe.mean()/mae.mean(), real.mean()


def synth():
    r = rng.choice(ret, size=len(ret), replace=True)      # IID bootstrap: no trends
    c = real_close[0] * np.exp(np.cumsum(np.concatenate([[0.0], r])))
    hl = rng.choice(rng_hl, size=len(c), replace=True) * c
    h = c + hl * rng.uniform(0.2, 0.8, len(c))
    l = h - hl
    l = np.minimum(l, c); h = np.maximum(h, c)
    return c, h, l


print("MFE/MAE on REAL prices vs on bootstrapped noise with identical machinery\n")
rows = []
for tag, fn in [("BigBeluga 15/45", lambda c: np.where(indicator(c,15,45)[2],1,-1)),
                ("Proper fastest adaptive", lambda c: state_from_tstat(kalman_llt(c,q=1e-2,r=1.0,adaptive=True)[2],1.0))]:
    n0, f0, a0, r0, p0 = measure(real_close, bars.high.values, bars.low.values, fn(real_close))
    ratios = []; pnl = []
    for _ in range(5):
        c, h, l = synth()
        nn, ff, aa, rr, pp = measure(c, h, l, fn(c))
        ratios.append(rr); pnl.append(pp)
    rows.append({"signal": tag, "REAL MFE/MAE": round(r0,2), "REAL pts/trade": round(p0,2),
                 "NOISE MFE/MAE": round(np.mean(ratios),2), "NOISE pts/trade": round(np.mean(pnl),2)})
print(pd.DataFrame(rows).to_string(index=False))
