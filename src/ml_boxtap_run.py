"""Driver: build dataset, label, walk-forward validate, ablate, sanity-check,
and simulate the ENTER/WAIT/CANCEL policy vs the frozen baseline -- IS only.
"""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "src")
from ml_boxtap import (GOLD_IS, K_MAX, RR, BUF_ATR, load_gold_30m, build_base_signal,
                        base_features, build_dataset, label_R)
import engine
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

t0 = time.time()
b30 = load_gold_30m()
D, tap_i, confirm_i, direction = build_base_signal(b30)
base_df = base_features(D)
print(f"base signals (all years): {len(tap_i)}  features built in {time.time()-t0:.1f}s")

ds = build_dataset(D, tap_i, confirm_i, direction, base_df)
print(f"dataset rows (signal,k pairs), IS only: {len(ds)}  signals: {ds.signal_id.nunique()}")

m1 = pd.read_parquet("/tmp/claude-0/-home-user-trend-follow/3df42bcb-ebf6-5378-8738-5c9a05c34045/scratchpad/gold.parquet")
m1 = m1.sort_values("ts").set_index("ts")
iid = np.zeros(len(m1), dtype=int)
sess_last = np.arange(len(m1))

ds = label_R(ds, m1, iid, sess_last)
ds = ds.dropna(subset=["R"]).reset_index(drop=True)
ds["y"] = (ds.R > 0).astype(int)
print(f"labeled rows: {len(ds)}  base rate P(R>0): {ds.y.mean():.3f}  mean R: {ds.R.mean():.3f}")
ds.to_parquet("out/ml_boxtap_dataset.parquet")

FEATS = {
    "base": ["ret_1","ret_3","ret_5","ret_10","ret_20","rv_10","rv_20","rv_50","vol_of_vol",
              "atr_ratio","efficiency_ratio","body3","upwick3","dnwick3","z_move","adx","rsi"],
    "hurst": ["hurst_short","hurst_med","hurst_long","d_hurst_med"],
    "vr": ["vr2","vr4","vr8"],
    "time": ["hour_sin","hour_cos","dow","session"],
    "seq": ["ret_since_signal","mfe_since_signal","mae_since_signal","rejection_last_bar",
             "retested_since_signal","bars_since_signal"],
}
ABLATIONS = {
    "base": FEATS["base"],
    "+hurst": FEATS["base"] + FEATS["hurst"],
    "+vr": FEATS["base"] + FEATS["vr"],
    "+time": FEATS["base"] + FEATS["time"],
    "+seq": FEATS["base"] + FEATS["seq"],
    "full": FEATS["base"] + FEATS["hurst"] + FEATS["vr"] + FEATS["time"] + FEATS["seq"],
}

FOLD_YEARS = GOLD_IS   # [2018,2020,2022,2024,2026] chronological rotation
FOLDS = [(FOLD_YEARS[:i], FOLD_YEARS[i]) for i in range(1, len(FOLD_YEARS))]
print("\nwalk-forward folds (train years -> test year):")
for tr, te in FOLDS:
    print(" ", tr, "->", te)

def fit_eval(cols, model_name, train, test, permute=False):
    tr = train.dropna(subset=cols)
    te = test.dropna(subset=cols)
    if len(tr) < 30 or len(te) < 10 or te.y.nunique() < 2:
        return None
    ytr = tr.y.values.copy()
    if permute:
        np.random.default_rng(0).shuffle(ytr)
    sc = StandardScaler().fit(tr[cols])
    Xtr, Xte = sc.transform(tr[cols]), sc.transform(te[cols])
    if model_name == "logreg":
        clf = LogisticRegression(max_iter=2000, C=1.0)
    else:
        clf = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0)
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    if te.y.nunique() < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(te.y, p)
    return auc, p, clf, sc

print("\n=== ABLATION (walk-forward mean AUC across folds), logreg vs GBM ===")
abl_rows = []
for name, cols in ABLATIONS.items():
    for model_name in ("logreg", "gbm"):
        aucs = []
        for tr_years, te_year in FOLDS:
            train = ds[ds.year.isin(tr_years)]
            test = ds[ds.year == te_year]
            r = fit_eval(cols, model_name, train, test)
            if r: aucs.append(r[0])
        if aucs:
            abl_rows.append(dict(features=name, model=model_name, mean_auc=round(np.nanmean(aucs),3),
                                  folds=len(aucs), auc_by_fold=[round(a,3) for a in aucs]))
print(pd.DataFrame(abl_rows).to_string(index=False))
pd.DataFrame(abl_rows).to_csv("out/ml_boxtap_ablation.csv", index=False)

print("\n=== NULL/PERMUTATION SANITY CHECK (full features, shuffled train labels) ===")
null_aucs = []
for tr_years, te_year in FOLDS:
    train = ds[ds.year.isin(tr_years)]
    test = ds[ds.year == te_year]
    r = fit_eval(ABLATIONS["full"], "gbm", train, test, permute=True)
    if r: null_aucs.append(r[0])
print("null (shuffled-label) mean AUC:", round(np.nanmean(null_aucs),3), " vs real full-feature GBM mean AUC above")

print(f"\ntotal elapsed: {time.time()-t0:.1f}s")

print("\n=== POLICY SIMULATION: ENTER/WAIT/CANCEL (full features, GBM, threshold=0.5) vs baseline (always enter at k=0) ===")
policy_rows = []
for tr_years, te_year in FOLDS:
    train = ds[ds.year.isin(tr_years)].dropna(subset=ABLATIONS["full"])
    test = ds[ds.year == te_year].dropna(subset=ABLATIONS["full"])
    if len(train) < 30 or len(test) < 10:
        continue
    sc = StandardScaler().fit(train[ABLATIONS["full"]])
    clf = GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, random_state=0)
    clf.fit(sc.transform(train[ABLATIONS["full"]]), train.y)
    test = test.copy()
    test["p"] = clf.predict_proba(sc.transform(test[ABLATIONS["full"]]))[:, 1]

    # policy: for each signal, take the k=0..K_MAX candidate rows in order, enter at
    # the first bar where p>=0.5; else cancel (never traded).
    chosen = []
    for sid, g in test.groupby("signal_id"):
        g = g.sort_values("k")
        hit = g[g.p >= 0.5]
        if len(hit):
            chosen.append(hit.iloc[0])
    pol = pd.DataFrame(chosen)
    base = test[test.k == 0]   # baseline: always the standard immediate confirm entry

    def summarize(d):
        if len(d) < 5:
            return dict(n=len(d), win=np.nan, PF=np.nan, exp_R=np.nan)
        win = d.R[d.R > 0].sum(); loss = abs(d.R[d.R <= 0].sum())
        return dict(n=len(d), win=round(100*(d.R>0).mean(),1),
                     PF=round(win/loss,3) if loss>0 else np.nan, exp_R=round(d.R.mean(),3))

    n_signals = test.signal_id.nunique()
    prow = dict(test_year=te_year, n_signals=n_signals,
                participation_pct=round(100*len(pol)/n_signals,1) if n_signals else np.nan)
    prow.update({f"policy_{k}":v for k,v in summarize(pol).items()})
    prow.update({f"baseline_{k}":v for k,v in summarize(base).items()})
    policy_rows.append(prow)

pdf = pd.DataFrame(policy_rows)
print(pdf.to_string(index=False))
pdf.to_csv("out/ml_boxtap_policy_sim.csv", index=False)
