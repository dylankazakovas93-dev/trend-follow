"""How good is this as a TREND IDENTIFIER (separate from P&L)?

Swings are found with a causal-free zigzag on close (offline labels, used only
to score the signal — the signal itself never sees them). For each swing we ask:
what fraction of the swing did the state have the correct sign?
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator


def zigzag(close, pct):
    """Non-overlapping alternating swings of at least `pct` retracement.

    Tracks running high and low separately; a pivot is confirmed only when
    price retraces `pct` from the running extreme, and the pivot is placed at
    that extreme. Offline by construction — used only to score the signal.
    """
    piv = []
    direction = 0
    hi_i, hi_v = 0, close[0]
    lo_i, lo_v = 0, close[0]
    for i in range(1, len(close)):
        c = close[i]
        if c > hi_v:
            hi_i, hi_v = i, c
        if c < lo_v:
            lo_i, lo_v = i, c
        if direction >= 0 and c <= hi_v * (1 - pct):
            piv.append(hi_i)
            direction = -1
            lo_i, lo_v = i, c
        elif direction <= 0 and c >= lo_v * (1 + pct):
            piv.append(lo_i)
            direction = 1
            hi_i, hi_v = i, c
    return piv


def score(close, state, pct):
    piv = zigzag(close, pct)
    rows = []
    for a, b in zip(piv[:-1], piv[1:]):
        if b - a < 2:
            continue
        sign = 1 if close[b] > close[a] else -1
        seg = state[a:b]
        correct = (seg == sign).mean()
        move = abs(close[b] - close[a])
        # how far into the swing before state first turns correct
        hit = np.where(seg == sign)[0]
        lag = hit[0] / len(seg) if len(hit) else np.nan
        rows.append({"pct_move": 100 * move / close[a], "pts": move, "sign": sign,
                     "bars": b - a, "frac_correct": correct, "entry_lag_frac": lag,
                     "ever_correct": len(hit) > 0})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "out/bars_30m.parquet"
    bars = pd.read_parquet(path)
    sk, lk, trend_up, slope_up, candle = indicator(bars.close.values)
    close = bars.close.values
    st_a = np.where(trend_up, 1, -1)
    print(f"sample: {bars.index[0].date()} -> {bars.index[-1].date()}  ({len(bars):,} 30m bars)\n")
    for pct in (0.005, 0.01, 0.02, 0.03, 0.05):
        d = score(close, st_a, pct)
        big = d[d.pct_move >= 100 * pct]
        print(f"swing threshold {100*pct:>4.1f}%  n={len(big):4d}  "
              f"median move {big.pct_move.median():5.2f}%  "
              f"ever-correct {100*big.ever_correct.mean():5.1f}%  "
              f"mean frac of swing on right side {100*big.frac_correct.mean():5.1f}%  "
              f"median entry lag {100*big.entry_lag_frac.median():5.1f}% into swing")
    print("\nBy swing size (2% zigzag):")
    d = score(close, st_a, 0.02)
    d["bucket"] = pd.cut(d.pct_move, [0, 2, 3, 5, 8, 100])
    print(d.groupby("bucket", observed=True).agg(
        n=("pts", "size"), median_move_pct=("pct_move", "median"),
        pct_right_side=("frac_correct", lambda s: round(100 * s.mean(), 1))).to_string())
