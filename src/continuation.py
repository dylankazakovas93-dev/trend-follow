"""Dylan's question, stated precisely.

When the state flips, is price more likely to travel T points IN the flagged
direction before it travels T points against? Symmetric barrier, so 50% is a
coin flip and there is no edge smuggled in through an asymmetric target.

This is the cleanest possible form of "is the trend 60% likely to continue".
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

HORIZON = 1500


def barrier_hits(high, low, close, flips, dirs, T):
    win = loss = unres = 0
    n = len(close)
    for i, d in zip(flips, dirs):
        e = close[i]
        j2 = min(i + 1 + HORIZON, n)
        h, l = high[i+1:j2], low[i+1:j2]
        if len(h) == 0:
            continue
        up = np.argmax(h >= e + T) if (h >= e + T).any() else np.inf
        dn = np.argmax(l <= e - T) if (l <= e - T).any() else np.inf
        if up == np.inf and dn == np.inf:
            unres += 1; continue
        first_up = up < dn
        if (d > 0 and first_up) or (d < 0 and not first_up):
            win += 1
        else:
            loss += 1
    tot = win + loss
    return (100.0 * win / tot if tot else np.nan), tot, unres


def run(path, tf_label, combos, targets):
    bars = pd.read_parquet(path)
    close, high, low = bars.close.values, bars.high.values, bars.low.values
    out = []
    for s, l in combos:
        sk, lk, tu, su, c = indicator(close, s, l)
        st = np.where(tu, 1, -1)
        ch = np.where(st[1:] != st[:-1])[0] + 1
        dirs = st[ch]
        row = {"tf": tf_label, "lengths": f"{s}/{l}", "flips": len(ch)}
        for T in targets:
            pctw, tot, unres = barrier_hits(high, low, close, ch, dirs, T)
            row[f"±{T}pt"] = f"{pctw:.1f}%"
        out.append(row)
    return out


if __name__ == "__main__":
    rows = []
    rows += run("out/bars_1m.parquet",  "1m",  [(50,150),(15,45)], [10,20,40,80])
    rows += run("out/bars_5m.parquet",  "5m",  [(50,150),(15,45)], [20,40,80,150])
    rows += run("out/bars_15m.parquet", "15m", [(50,150),(15,45)], [40,80,150,300])
    print("Probability the flagged direction reaches +T before -T   (2024 -> 2026-08-06)")
    print("50.0% = coin flip. Nothing here is cost-adjusted.\n")
    for r in rows:
        print(r)


def asym(path, tf_label, combos, T):
    """P(reach +2T before -T). A driftless random walk gives 33.3%.
    Above that is positive skew -- the edge trend following actually has."""
    bars = pd.read_parquet(path)
    close, high, low = bars.close.values, bars.high.values, bars.low.values
    n = len(close); out = []
    for s, l in combos:
        sk, lk, tu, su, c = indicator(close, s, l)
        st = np.where(tu, 1, -1)
        ch = np.where(st[1:] != st[:-1])[0] + 1
        win = loss = 0
        for i in ch:
            d = st[i]; e = close[i]
            j2 = min(i + 1 + HORIZON, n)
            h, lo = high[i+1:j2], low[i+1:j2]
            if len(h) == 0: continue
            tgt, stp = (e + 2*T, e - T) if d > 0 else (e - 2*T, e + T)
            if d > 0:
                a = np.argmax(h >= tgt) if (h >= tgt).any() else np.inf
                b = np.argmax(lo <= stp) if (lo <= stp).any() else np.inf
            else:
                a = np.argmax(lo <= tgt) if (lo <= tgt).any() else np.inf
                b = np.argmax(h >= stp) if (h >= stp).any() else np.inf
            if a == np.inf and b == np.inf: continue
            win += a < b; loss += not (a < b)
        r = 100.0*win/(win+loss)
        out.append({"tf": tf_label, "lengths": f"{s}/{l}", "target": f"+{2*T} / -{T}",
                    "n": win+loss, "hit": f"{r:.1f}%", "vs 33.3% baseline": f"{r-33.33:+.1f}",
                    "expectancy_pts": round((r/100)*2*T - (1-r/100)*T, 1)})
    return out
