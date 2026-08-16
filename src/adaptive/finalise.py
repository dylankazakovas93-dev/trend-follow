"""Baselines, final OOS run (once), yearly tables, robustness."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "src/adaptive")
import dataset as DS
from run_experiment import load, subset, fixed_bracket, adaptive_bracket
from model import ExcursionModel, brackets, FEATURES, TICK
from evaluate import execute, stats, yearly, COST_PTS

TRAIN, VALID, OOS = DS.TRAIN, DS.VALID, DS.OOS
# Selected on walk-forward folds ONLY. Ridge preferred over the marginally
# better tree (valid PF 1.632 vs 1.653) because it is a readable linear
# expression and the gap is inside fold noise.
SEL = dict(kind="ridge", qm=0.45, qf=0.40, k=1.0)

F, paths = load()


def run_fixed(dfF, dfP, sl_pct, tp_pct, cost=COST_PTS):
    sl, tp = fixed_bracket(dfF, sl_pct, tp_pct)
    return execute(dfP, dfF.entry_price.values, dfF["dir"].values, sl, tp, dfF.t, cost)


def run_adaptive(train_df, apply_df, apply_paths, sel=SEL, cost=COST_PTS, feats=None):
    m = ExcursionModel(kind=sel["kind"], q_mae=sel["qm"], q_mfe=sel["qf"])
    if feats is not None:
        import model as M
        old = M.FEATURES[:]
        M.FEATURES = feats
        m.fit(train_df); pm, pf = m.predict(apply_df)
        M.FEATURES = old
    else:
        m.fit(train_df); pm, pf = m.predict(apply_df)
    sl, tp = brackets(pm, pf, apply_df.entry_price.values, sel["k"], sel["k"])
    d = execute(apply_paths, apply_df.entry_price.values, apply_df["dir"].values, sl, tp, apply_df.t, cost)
    return d, m, sl, tp
