"""Why 97% detection is not an edge: recall is not precision.

The 97% is computed over moves that TURNED OUT to be 1% moves -- the zigzag
labels them using future information. It answers "of the real moves, how many
did we flag?" (recall). It says nothing about "of our flags, how many were real
moves?" (precision). Trading requires the second one.

Also computes the MAE/MFE that Dylan asked for, over every signal.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from proper_kalman import kalman_llt, state_from_tstat
from capture import zigzag

IS_YEARS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]


def analyse(name, state, bars, move_pct=0.01):
    close = bars.close.values; high = bars.high.values; low = bars.low.values
    idx = bars.index; n = len(close)
    ism = np.isin(idx.year, IS_YEARS)

    # ---- ground truth: the real 1% swings (offline labels) ----
    piv = zigzag(close, move_pct)
    truth = []
    for a, b in zip(piv[:-1], piv[1:]):
        if b - a >= 2 and ism[a]:
            truth.append((a, b, 1 if close[b] > close[a] else -1))

    ch = np.where(state[1:] != state[:-1])[0] + 1
    ch = ch[ism[ch] & (state[ch] != 0)]

    # ---- recall: of real moves, how many were flagged correctly during them ----
    caught = 0
    for a, b, sgn in truth:
        if (state[a:b] == sgn).any():
            caught += 1

    # ---- precision + MAE/MFE: of our signals, what actually followed ----
    mfe, mae, hit_target = [], [], 0
    tgt = None
    for i in ch:
        e = close[i]; d = state[i]
        j = i + 1
        while j < n and state[j] == d:
            j += 1
        if j <= i + 1:
            continue
        h, l = high[i+1:j], low[i+1:j]
        f = (h.max() - e) if d > 0 else (e - l.min())
        adv = (e - l.min()) if d > 0 else (h.max() - e)
        mfe.append(f); mae.append(adv)
        if f >= move_pct * e:
            hit_target += 1
    mfe = np.array(mfe); mae = np.array(mae)
    return {
        "signal": name,
        "signals": len(ch),
        "real 1% moves": len(truth),
        "recall": f"{100*caught/len(truth):.0f}%",
        "precision": f"{100*hit_target/len(mfe):.0f}%",
        "mean MFE": round(mfe.mean(), 1),
        "mean MAE": round(mae.mean(), 1),
        "MFE/MAE": round(mfe.mean()/mae.mean(), 3),
        "median MFE": round(np.median(mfe), 1),
        "median MAE": round(np.median(mae), 1),
    }


if __name__ == "__main__":
    bars = pd.read_parquet("out/bars_30m_full.parquet")
    close = bars.close.values
    rows = []
    for s, l in [(50,150),(15,45)]:
        sk, lk, tu, su, c = indicator(close, s, l)
        rows.append(analyse(f"BigBeluga {s}/{l}", np.where(tu,1,-1), bars))
    for q, ad, tag in [(1e-5, False, "slow fixed"), (1e-3, True, "fast adaptive"), (1e-2, True, "fastest adaptive")]:
        lvl, vel, ts = kalman_llt(close, q=q, r=1.0, adaptive=ad)
        rows.append(analyse(f"Proper Kalman {tag}", state_from_tstat(ts, 1.0), bars))
    print("IN-SAMPLE YEARS ONLY. Target move = 1% (~290 NQ points).\n")
    print(pd.DataFrame(rows).to_string(index=False))
