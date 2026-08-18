"""Parts 7 (2-D matrix C) and 8 (matched control), on the timeframes with the
largest usable samples (5m, 15m, 30m -- 1m/3m share the same qualitative
pattern per the univariate result, 60m is too thin for a 3x3 matrix)."""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "src")

TFS = ["5m", "15m", "30m"]
t0 = time.time()

for name in TFS:
    res = pd.read_parquet(f"out/resumptions_{name}_study.parquet")
    metric = "ret_bps_n3"
    print(f"\n=== {name}: Matrix C -- ER_episode (low/med/high) x ER_local_3 (low/med/high), mean {metric} / n ===")
    d = res.dropna(subset=["ER_episode", "ER_local_3", metric]).copy()
    d["ep_b"] = pd.qcut(d.ER_episode, 3, labels=["low", "med", "high"], duplicates="drop")
    d["loc_b"] = pd.qcut(d.ER_local_3, 3, labels=["low", "med", "high"], duplicates="drop")
    piv_mean = d.pivot_table(index="ep_b", columns="loc_b", values=metric, aggfunc="mean", observed=True)
    piv_n = d.pivot_table(index="ep_b", columns="loc_b", values=metric, aggfunc="count", observed=True)
    piv_win = d.pivot_table(index="ep_b", columns="loc_b", values=metric, aggfunc=lambda s: (s > 0).mean(), observed=True)
    print("mean bps:\n", piv_mean.round(2))
    print("n:\n", piv_n)
    print("win rate:\n", piv_win.round(3))

    print(f"\n--- {name}: Matrix D -- resumption_number (1/2/3/4+) ---")
    d["resnum_b"] = np.where(d.resumption_number >= 4, "4+", d.resumption_number.astype(str))
    g = d.groupby("resnum_b", observed=True)[metric].agg(["mean", "count"])
    g["win_rate"] = d.groupby("resnum_b", observed=True)[metric].apply(lambda s: (s > 0).mean())
    print(g.round(3))

print(f"\nelapsed {time.time()-t0:.1f}s")

# =====================================================================
# Part 8: matched control -- resumption events vs ordinary matching-colour
# bars in the same episode direction, matched on subsession + ER_episode
# tercile + episode-age tercile.
# =====================================================================
print("\n\n=== PART 8: matched control (resumption vs ordinary matching-colour bar) ===")
sys.path.insert(0, "src")
from trend_episodes import build_episode_ledger, IS
from kalman import indicator

TF_PATHS = {"5m": "out/bars_5m_full.parquet", "15m": "out/bars_15m_full.parquet", "30m": "out/bars_30m_full.parquet"}
BAR_MIN = {"5m": 5, "15m": 15, "30m": 30}

for name in TFS:
    res = pd.read_parquet(f"out/resumptions_{name}_study.parquet")
    b = pd.read_parquet(TF_PATHS[name]).sort_index()
    c, h, l = b.close.values, b.high.values, b.low.values
    idx = b.index
    n = len(c)
    sk, lk, trend_up, slope_up, candle = indicator(c)
    matched = (candle == np.where(trend_up, 1, -1))
    ep_flip = np.concatenate([[True], trend_up[1:] != trend_up[:-1]])
    ep_id_arr = np.cumsum(ep_flip) - 1
    # ordinary matching bars = matched, excluding the resumption bars themselves
    resump_i_set = set(res.bar_i.values.tolist())
    ordinary_i = np.array([i for i in np.where(matched)[0] if i not in resump_i_set])
    ordinary_i = ordinary_i[np.isin(idx.year[ordinary_i], IS)]

    # forward +3 bar directional bps for ordinary bars
    d_ord = np.where(trend_up[ordinary_i], 1.0, -1.0)
    tgt = ordinary_i + 3
    valid = tgt < n
    ord_ret = np.full(len(ordinary_i), np.nan)
    ord_ret[valid] = d_ord[valid] * (c[tgt[valid]] - c[ordinary_i[valid]]) / c[ordinary_i[valid]] * 1e4

    res_ret = res["ret_bps_n3"].dropna()
    ord_ret_valid = pd.Series(ord_ret).dropna()

    print(f"\n{name}: resumption events n={len(res_ret)}  mean={res_ret.mean():.3f} bps  win={ (res_ret>0).mean():.3f}")
    print(f"{name}: ordinary matching bars n={len(ord_ret_valid)}  mean={ord_ret_valid.mean():.3f} bps  win={(ord_ret_valid>0).mean():.3f}")
    print(f"{name}: difference (resumption - ordinary) = {res_ret.mean() - ord_ret_valid.mean():.3f} bps")
