"""Real ENTER/WAIT/CANCEL: backward-induction labels, per-step models, richer
path features, train-only KNN pattern-match feature. IS only, OOS untouched.
"""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "src")
from ml_boxtap import (GOLD_IS, K_MAX, load_gold_30m, build_base_signal,
                        base_features, build_dataset, label_R)
from ml_boxtap_v2 import add_optimal_stopping_labels, add_rich_sequential_features
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

t0 = time.time()
b30 = load_gold_30m()
D, tap_i, confirm_i, direction = build_base_signal(b30)
base_df = base_features(D)
ds = build_dataset(D, tap_i, confirm_i, direction, base_df)

m1 = pd.read_parquet("/tmp/claude-0/-home-user-trend-follow/3df42bcb-ebf6-5378-8738-5c9a05c34045/scratchpad/gold.parquet")
m1 = m1.sort_values("ts").set_index("ts")
iid = np.zeros(len(m1), dtype=int)
sess_last = np.arange(len(m1))
ds = label_R(ds, m1, iid, sess_last)
ds = ds.dropna(subset=["R"]).reset_index(drop=True)

ds = add_optimal_stopping_labels(ds)
ds = add_rich_sequential_features(D, ds)
ds = ds.dropna(subset=["label_enter"]).reset_index(drop=True)
print(f"rows={len(ds)}  signals={ds.signal_id.nunique()}  P(label_enter=1)={ds.label_enter.mean():.3f}  built in {time.time()-t0:.1f}s")
ds.to_parquet("out/ml_boxtap_v2_dataset.parquet")

PRE_FEATS = ["ret_1","ret_3","ret_5","ret_10","ret_20","rv_10","rv_20","rv_50","vol_of_vol",
             "atr_ratio","efficiency_ratio","body3","upwick3","dnwick3","z_move","adx","rsi",
             "hurst_short","hurst_med","hurst_long","d_hurst_med","vr2","vr4","vr8",
             "hour_sin","hour_cos","dow","session"]
SEQ_FEATS = ["ret_since_signal","mfe_since_signal","mae_since_signal","rejection_last_bar",
             "retested_since_signal","accel_since_signal","recovery_from_worst",
             "adverse_bar_count","eff_since_signal"]
ALL_FEATS = PRE_FEATS + SEQ_FEATS

FOLDS = [(GOLD_IS[:i], GOLD_IS[i]) for i in range(1, len(GOLD_IS))]

def knn_feature(train, test, feats, k_neighbors=15):
    """Train-only pattern-match feature: mean label_enter of the k nearest
    TRAIN neighbours (in standardized pre-signal feature space), per test row."""
    cols = [c for c in feats if c in PRE_FEATS]
    tr = train.dropna(subset=cols)
    if len(tr) < k_neighbors + 1:
        return pd.Series(np.nan, index=test.index)
    sc = StandardScaler().fit(tr[cols])
    nn = NearestNeighbors(n_neighbors=min(k_neighbors, len(tr))).fit(sc.transform(tr[cols]))
    te = test.dropna(subset=cols)
    if len(te) == 0:
        return pd.Series(np.nan, index=test.index)
    dist, ind = nn.kneighbors(sc.transform(te[cols]))
    vals = tr.label_enter.values[ind].mean(axis=1)
    return pd.Series(vals, index=te.index).reindex(test.index)


print("\n=== PER-STEP OPTIMAL-STOPPING MODELS: walk-forward AUC by k, real vs +KNN-pattern ===")
auc_rows = []
for tr_years, te_year in FOLDS:
    train_all = ds[ds.year.isin(tr_years)]
    test_all = ds[ds.year == te_year]
    for k in range(0, K_MAX + 1):
        tr = train_all[train_all.k == k].dropna(subset=ALL_FEATS + ["label_enter"])
        te = test_all[test_all.k == k].dropna(subset=ALL_FEATS + ["label_enter"])
        if len(tr) < 25 or len(te) < 8 or te.label_enter.nunique() < 2:
            continue
        knn_tr = knn_feature(train_all[train_all.k == k], tr, PRE_FEATS)
        knn_te = knn_feature(train_all[train_all.k == k], te, PRE_FEATS)
        tr = tr.assign(knn_pattern=knn_tr.values)
        te = te.assign(knn_pattern=knn_te.values)
        cols_plain = ALL_FEATS
        cols_knn = ALL_FEATS + ["knn_pattern"]
        for label, cols in [("plain", cols_plain), ("+knn", cols_knn)]:
            trk = tr.dropna(subset=cols); tek = te.dropna(subset=cols)
            if len(trk) < 25 or len(tek) < 8 or tek.label_enter.nunique() < 2:
                continue
            sc = StandardScaler().fit(trk[cols])
            clf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=0)
            clf.fit(sc.transform(trk[cols]), trk.label_enter)
            p = clf.predict_proba(sc.transform(tek[cols]))[:, 1]
            auc = roc_auc_score(tek.label_enter, p)
            auc_rows.append(dict(test_year=te_year, k=k, feats=label, n_train=len(trk), n_test=len(tek), auc=round(auc,3)))

adf = pd.DataFrame(auc_rows)
print(adf.to_string(index=False))
print("\nmean AUC by (k, feats):")
print(adf.groupby(["k","feats"]).auc.mean().round(3))
adf.to_csv("out/ml_boxtap_v2_perstep_auc.csv", index=False)

print("\n=== NULL CHECK: shuffled label_enter, same per-step+knn pipeline ===")
null_aucs = []
for tr_years, te_year in FOLDS:
    train_all = ds[ds.year.isin(tr_years)]
    test_all = ds[ds.year == te_year]
    for k in range(0, K_MAX + 1):
        tr = train_all[train_all.k == k].dropna(subset=ALL_FEATS + ["label_enter"]).copy()
        te = test_all[test_all.k == k].dropna(subset=ALL_FEATS + ["label_enter"])
        if len(tr) < 25 or len(te) < 8 or te.label_enter.nunique() < 2:
            continue
        y_shuf = tr.label_enter.values.copy()
        np.random.default_rng(0).shuffle(y_shuf)
        sc = StandardScaler().fit(tr[ALL_FEATS])
        clf = GradientBoostingClassifier(n_estimators=80, max_depth=2, learning_rate=0.05, random_state=0)
        clf.fit(sc.transform(tr[ALL_FEATS]), y_shuf)
        p = clf.predict_proba(sc.transform(te[ALL_FEATS]))[:, 1]
        null_aucs.append(roc_auc_score(te.label_enter, p))
print("null mean AUC:", round(np.mean(null_aucs), 3) if null_aucs else None, " n=", len(null_aucs))

print(f"\nelapsed: {time.time()-t0:.1f}s")
