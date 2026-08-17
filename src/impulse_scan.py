"""Build the impulse -> pullback -> {pullback-close, recovery} event set for
one timeframe. Frozen definitions per the research spec: impulse = fresh
M*ATR cross over X completed bars; pullback = first bar within max_bars that
retraces P*ATR from the post-impulse running extreme; entry A = pullback-bar
close; entry B = first bar satisfying one of 3 recovery rules after the
pullback bar. All indices are causal positions into the timeframe's own bar
array; entry timestamps are converted to the bar's CLOSE (label + bar_minutes)
before being hard to the 1m execution engine, exactly as fixed for the
zone-tap system earlier in this session.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from impulse import load_tf, find_impulses, impulse_features, find_pullback, find_recovery, kalman_tags

P_LIST = (0.25, 0.5, 1.0, 1.5)
REC_MODES = ("r1", "r2", "r3")


def build_events(tfpath, bar_minutes, X=3, M_min=0.5, pullback_max_bars=5, recovery_max_bars=10):
    D = load_tf(tfpath)
    idx = D["idx"]
    imp = find_impulses(D, M=M_min, X=X)
    up_idx = np.where(imp["up_fresh"])[0]
    dn_idx = np.where(imp["dn_fresh"])[0]
    cand = [(i, 1) for i in up_idx] + [(i, -1) for i in dn_idx]
    cand.sort(key=lambda t: t[0])

    rowsA, rowsB = [], []
    for i0, direction in cand:
        feats = impulse_features(D, i0, X, direction)
        for P in P_LIST:
            pb = find_pullback(D, i0, direction, P=P, max_bars=pullback_max_bars)
            if pb is None:
                continue
            jp = pb["j"]
            tags = kalman_tags(D, i0, i0, jp, direction)
            base = dict(i0=i0, jp=jp, direction=direction, X=X, M=M_min, P=P,
                        pullback_bars=pb["bars"], pullback_depth=pb["depth"],
                        **feats, **tags)

            # Entry A: pullback-close
            rowsA.append(dict(base, entry_i=jp, entry_kind="A"))

            # Entry B: 3 recovery variants
            pull_extreme_price = D["l"][jp] if direction > 0 else D["h"][jp]
            for mode in REC_MODES:
                r = find_recovery(D, jp, direction, mode, pull_extreme_price, pb["extreme"],
                                   max_bars=recovery_max_bars)
                if r is None:
                    continue
                rowsB.append(dict(base, entry_i=r["j"], entry_kind=f"B_{mode}",
                                   recovery_bars=r["bars"]))

    dfA = pd.DataFrame(rowsA)
    dfB = pd.DataFrame(rowsB)
    for df in (dfA, dfB):
        if len(df):
            df["t"] = idx[df["entry_i"].values]
            df["year"] = df["t"].dt.year
            df["entry_px"] = D["c"][df["entry_i"].values]
            df["entry_atr"] = D["atr"][df["entry_i"].values]
            df["entry_ts"] = df["t"] + pd.Timedelta(minutes=bar_minutes)   # bar close
    return D, dfA, dfB
