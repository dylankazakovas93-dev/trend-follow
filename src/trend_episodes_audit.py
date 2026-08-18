"""Sanity/causality audit for the episode-resumption ledger. Run: python3 src/trend_episodes_audit.py"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from trend_episodes import build_episode_ledger, IS
from kalman import indicator

b = pd.read_parquet("out/bars_30m_full.parquet").sort_index()
per_bar, res = build_episode_ledger(b, 30)
c, h, l = b.close.values, b.high.values, b.low.values
sk, lk, trend_up, slope_up, candle = indicator(c)

fail = []

# 1. efficiency ratios are in [0, 1] (net displacement can't exceed total path)
for col in ["ER_episode", "ER_activation", "ER_local_3", "ER_local_6"]:
    v = res[col].dropna()
    if not ((v >= -1e-9) & (v <= 1 + 1e-9)).all():
        fail.append(f"{col} out of [0,1] range")

# 2. every resumption bar is itself a matching-colour bar in its episode's direction
bi = res.bar_i.values
d_up = res.episode_direction.values == "up"
expect = np.where(d_up, 1, -1)
if not (candle[bi] == expect).all():
    fail.append("resumption bar is not a matching-colour bar")

# 3. every resumption bar's episode_id matches trend_up state at that bar (no lookahead
#    across an episode flip -- the bar must be within the SAME trend_up run as its
#    stated episode_start_timestamp)
ep_flip = np.concatenate([[True], trend_up[1:] != trend_up[:-1]])
ep_id_arr = np.cumsum(ep_flip) - 1
if not (ep_id_arr[bi] == res.episode_id.values).all():
    fail.append("resumption episode_id mismatch vs recomputed episode id")

# 4. episode_start_timestamp <= timestamp for every resumption (no future start)
if not (pd.DatetimeIndex(res.episode_start_timestamp) <= pd.DatetimeIndex(res.timestamp)).all():
    fail.append("episode_start_timestamp after resumption timestamp")

# 5. interruption_duration_bars >= 1 (must have at least one gray bar to be a resumption)
if not (res.interruption_duration_bars >= 1).all():
    fail.append("interruption_duration_bars < 1")

# 6. resumption_number is a strictly increasing 1..k sequence within each episode
bad_seq = 0
for eid, g in res.groupby("episode_id"):
    seq = g.sort_values("bar_i").resumption_number.values
    if not np.array_equal(seq, np.arange(1, len(seq) + 1)):
        bad_seq += 1
if bad_seq:
    fail.append(f"{bad_seq} episodes have non-sequential resumption_number")

# 7. is_year flag matches IS list
if not (res.is_year == res.year.isin(IS)).all():
    fail.append("is_year flag inconsistent with IS list")

# 8. ER_episode uses ONLY bars up to and including the resumption bar (spot check: manually
#    recompute for 20 random events and compare)
rng = np.random.default_rng(0)
sample = res.sample(min(20, len(res)), random_state=0)
mismatches = 0
for _, row in sample.iterrows():
    i = int(row.bar_i)
    # find episode start index by walking back to the episode boundary
    eid = row.episode_id
    ep_start_i = np.where(ep_id_arr == eid)[0][0]
    net = abs(c[i] - c[ep_start_i])
    path = np.sum(np.abs(np.diff(c[ep_start_i:i + 1])))
    er = net / path if path > 0 else np.nan
    if not (np.isnan(er) and np.isnan(row.ER_episode)) and not np.isclose(er, row.ER_episode, rtol=1e-6):
        mismatches += 1
if mismatches:
    fail.append(f"{mismatches}/20 ER_episode spot-check mismatches")

print("AUDIT RESULT:", "PASS" if not fail else "FAIL")
for f in fail:
    print(" -", f)
print(f"(checked {len(res)} resumption events, {res.episode_id.nunique()} episodes, 30m timeframe)")
