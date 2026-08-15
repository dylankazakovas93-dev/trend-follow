"""True detection lag: conditioned on the state being WRONG when a swing begins,
how much of the swing is gone before it flips correct?

('entry lag 0%' in the earlier table often just meant the state was already
pointing the right way -- that is not detection.)
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator
from capture import zigzag


def lag_profile(close, state, pct):
    piv = zigzag(close, pct)
    rows = []
    for a, b in zip(piv[:-1], piv[1:]):
        if b - a < 2:
            continue
        sign = 1 if close[b] > close[a] else -1
        move = close[b] - close[a]
        seg = state[a:b]
        already = seg[0] == sign
        hit = np.where(seg == sign)[0]
        if len(hit) == 0:
            rows.append({"already": already, "detected": False, "frac_gone": np.nan, "pct": 100*abs(move)/close[a]})
            continue
        i = hit[0]
        frac = abs(close[a + i] - close[a]) / abs(move)
        rows.append({"already": already, "detected": True, "frac_gone": frac, "pct": 100*abs(move)/close[a]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    bars = pd.read_parquet("out/bars_30m_long.parquet")
    close = bars.close.values
    sk, lk, trend_up, slope_up, candle = indicator(close)
    state = np.where(trend_up, 1, -1)
    print("Conditioned on the state being WRONG at the swing's start:\n")
    print(f"{'swing':>7} {'n wrong':>8} {'detected':>9} {'median % of move gone':>22} {'caught in 1st half':>20}")
    for pct in (0.01, 0.02, 0.03, 0.05):
        d = lag_profile(close, state, pct)
        w = d[~d.already]
        det = w[w.detected]
        early = (det.frac_gone < 0.5).mean() * 100
        print(f"{100*pct:>6.0f}% {len(w):>8} {100*w.detected.mean():>8.0f}% "
              f"{100*det.frac_gone.median():>21.0f}% {early:>19.0f}%")
    print("\n(and how often it was already correct at the start -- persistence, not detection)")
    for pct in (0.01, 0.02, 0.03, 0.05):
        d = lag_profile(close, state, pct)
        print(f"  {100*pct:>3.0f}% swings: already correct at start {100*d.already.mean():.0f}%  (n={len(d)})")
