"""The 'real' version of the ENTER/WAIT/CANCEL research: backward-induction
optimal-stopping labels, richer post-signal path features, a per-step model
(one classifier per k, since the decision problem at k=0 is not the same
problem as at k=3), and a train-only pattern-matching (KNN) feature.

Optimal-stopping construction (labels only -- never fed as features):
  V(K_MAX) = max(R(K_MAX), 0)                       # enter at the deadline, or cancel
  V(k)     = max(R(k), V(k+1))          for k < K_MAX
  label_enter(k) = 1 if R(k) >= V(k+1) else 0        # "entering now beats waiting"
This is the textbook backward-induction value of an American-option-style
stopping problem: at every bar the agent compares the payoff of stopping
(entering) right now against the value of the best available continuation.
Cancel is implicit -- if no R(k) ever clears 0, V bottoms out at 0 (never
enter) automatically, exactly matching "cancel the setup if it deteriorates".
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from ml_boxtap import GOLD_IS, K_MAX


def add_optimal_stopping_labels(ds):
    ds = ds.sort_values(["signal_id", "k"]).copy()
    ds["label_enter"] = np.nan
    ds["V_next"] = np.nan
    for sid, g in ds.groupby("signal_id"):
        g = g.sort_values("k")
        ks = g.k.values
        Rs = g.R.values
        idxs = g.index.values
        V_next = 0.0   # V(K_MAX+1) := cancel value
        # walk backward from the last available k to the first
        for pos in range(len(ks) - 1, -1, -1):
            r = Rs[pos]
            if np.isnan(r):
                continue
            label = 1 if r >= V_next else 0
            ds.loc[idxs[pos], "label_enter"] = label
            ds.loc[idxs[pos], "V_next"] = V_next
            V_next = max(r, V_next)
    return ds


def add_rich_sequential_features(D, ds):
    """Extra post-signal path features beyond the v1 set: momentum-of-the-
    move-since-signal, efficiency-since-signal vs pre-tap efficiency, worst-
    point recovery (flush-and-recover shape), and cumulative rejection count."""
    c, h, l, atr50 = D["c"], D["h"], D["l"], D["atr50"]
    out_rows = []
    for sid, g in ds.groupby("signal_id"):
        g = g.sort_values("k")
        j0 = g.confirm_i.iloc[0]
        d = g.dir.iloc[0]
        worst = 0.0     # worst (most adverse) point reached so far, direction-signed, in ATR
        adverse_bar_count = 0
        prev_ret = 0.0
        for _, row in g.iterrows():
            j = int(row.entry_i)
            a = atr50[j]
            ret_now = row.ret_since_signal
            accel = ret_now - prev_ret          # bar-to-bar change in the since-signal move
            prev_ret = ret_now
            worst_mag = max(-row.mae_since_signal, 0.0)   # magnitude of the deepest adverse point so far
            worst = max(worst, worst_mag)
            # recovery_from_worst: how far price has come back from its worst point since signal
            recovery = ret_now + worst
            adv_wick = row.rejection_last_bar
            if adv_wick > 0.3:
                adverse_bar_count += 1
            path_len = abs(row.mfe_since_signal) + abs(row.mae_since_signal)
            eff_since = abs(ret_now) / path_len if path_len > 0 else np.nan
            out_rows.append(dict(signal_id=sid, k=row.k, accel_since_signal=accel,
                                  recovery_from_worst=recovery, adverse_bar_count=adverse_bar_count,
                                  eff_since_signal=eff_since))
    extra = pd.DataFrame(out_rows)
    return ds.merge(extra, on=["signal_id", "k"], how="left")
