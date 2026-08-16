"""Walk-forward selection of the adaptive bracket. FINAL OOS touched once, at the end."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "src/adaptive")
import dataset as DS
from engine2 import precompute
from engine import session_end_index
from model import ExcursionModel, brackets, FEATURES, CAP_BPS, TICK
from evaluate import execute, stats, yearly, COST_PTS

TRAIN, VALID, OOS = DS.TRAIN, DS.VALID, DS.OOS


def load():
    F, m1, iid = DS.build_dataset()
    sess = session_end_index(m1)
    paths = precompute(m1, F.t, iid, sess, DS.HORIZON)
    F = F.reset_index(drop=True)
    return F, paths


def fixed_bracket(F, sl_pct, tp_pct):
    sl = np.ceil(sl_pct/100*F.entry_price.values/TICK)*TICK
    tp = np.ceil(tp_pct/100*F.entry_price.values/TICK)*TICK
    cap = np.floor(0.01*F.entry_price.values/TICK)*TICK
    return np.minimum(sl, cap), np.minimum(tp, cap)


def adaptive_bracket(train_df, apply_df, kind, qm, qf, k):
    m = ExcursionModel(kind=kind, q_mae=qm, q_mfe=qf).fit(train_df)
    pm, pf = m.predict(apply_df)
    return brackets(pm, pf, apply_df.entry_price.values, k_sl=k, k_tp=k), m


def subset(F, paths, years):
    idx = np.where(F.year.isin(years))[0]
    return F.iloc[idx].reset_index(drop=True), [paths[i] for i in idx]


if __name__ == "__main__":
    F, paths = load()
    KINDS = ["quantile", "ridge", "tree"]
    # The 1% cap truncates the MAE distribution at its ~40th percentile
    # (58.6% of trades have a true MAE above 1%), so the quantiles that can
    # actually produce a sub-cap bracket are the lower ones. Searching 60-80%
    # only produces 81 copies of a fixed 1% bracket.
    QM = [0.25, 0.35, 0.45]; QF = [0.30, 0.40, 0.50]; KS = [0.8, 1.0, 1.2]
    folds = [(TRAIN, [2020]), (TRAIN + [2020], [2022])]
    rows = []
    for kind in KINDS:
        for qm in QM:
            for qf in QF:
                for k in KS:
                    tr_s, va_s = [], []
                    for tr_y, va_y in folds:
                        trd, _ = subset(F, paths, tr_y)
                        vad, vap = subset(F, paths, va_y)
                        trd2, trp = subset(F, paths, tr_y)
                        (sl, tp), m = adaptive_bracket(trd, vad, kind, qm, qf, k)
                        d = execute(vap, vad.entry_price.values, vad["dir"].values, sl, tp, vad.t, COST_PTS)
                        s = stats(d)
                        cap = 0.01*vad.entry_price.values
                        s["slClamp%"] = round(100*np.mean(sl >= np.floor(cap/TICK)*TICK - 1e-9), 1)
                        s["tpClamp%"] = round(100*np.mean(tp >= np.floor(cap/TICK)*TICK - 1e-9), 1)
                        va_s.append(s)
                        (sl2, tp2), _ = adaptive_bracket(trd, trd2, kind, qm, qf, k)
                        d2 = execute(trp, trd2.entry_price.values, trd2["dir"].values, sl2, tp2, trd2.t, COST_PTS)
                        tr_s.append(stats(d2))
                    if any(x is None for x in va_s + tr_s):
                        continue
                    vn = sum(x["n"] for x in va_s)
                    vPF = sum(x["grossP"] for x in va_s) / max(sum(x["grossL"] for x in va_s), 1e-9)
                    tPF = sum(x["grossP"] for x in tr_s) / max(sum(x["grossL"] for x in tr_s), 1e-9)
                    vexp = np.average([x["exp_bps"] for x in va_s], weights=[x["n"] for x in va_s])
                    worst = min(x["worstYr"] for x in va_s)
                    decay = tPF - vPF
                    score = (min(vPF, 2.0) - 1.0) * 2 + (vexp / 20.0) - max(decay, 0) * 1.5 \
                            + (0.5 if worst > -300 else 0) + (0.3 if vn >= 120 else 0)
                    rows.append({"kind": kind, "q_mae": qm, "q_mfe": qf, "k": k,
                                 "train_PF": round(tPF, 3), "valid_PF": round(vPF, 3),
                                 "decay": round(decay, 3), "valid_n": vn,
                                 "valid_exp_bps": round(vexp, 2), "valid_worstYr": worst,
                                 "valid_meanSL": round(np.mean([x["mean_SL"] for x in va_s]), 1),
                                 "valid_meanTP": round(np.mean([x["mean_TP"] for x in va_s]), 1),
                                 "slClamp%": round(np.mean([x["slClamp%"] for x in va_s]),1),
                                 "tpClamp%": round(np.mean([x["tpClamp%"] for x in va_s]),1),
                                 "valid_win%": round(np.average([x["win%"] for x in va_s], weights=[x["n"] for x in va_s]),1),
                                 "score": round(score, 3)})
    C = pd.DataFrame(rows).sort_values("score", ascending=False)
    C.to_csv("out/adaptive_exit_candidates.csv", index=False)
    pd.set_option("display.width", 240)
    print(f"{len(C)} candidates evaluated on walk-forward folds (TRAIN->2020, TRAIN+2020->2022)")
    print("FINAL OOS (2024, 2026) NOT touched during selection\n")
    print(C.head(14).to_string(index=False))
