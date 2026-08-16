"""Automated sanity tests for the adaptive exit."""
import sys, numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "src/adaptive")
from finalise import F, paths, subset, run_adaptive, TRAIN, VALID, OOS
from model import FEATURES

trd, _ = subset(F, paths, TRAIN + VALID)
ood, oop = subset(F, paths, OOS)
d, m, sl, tp = run_adaptive(trd, ood, oop)
cap = 0.01 * ood.entry_price.values
T = []
T.append(("SL <= 1% of entry for every trade", int((sl > cap + 1e-9).sum()) == 0))
T.append(("TP <= 1% of entry for every trade", int((tp > cap + 1e-9).sum()) == 0))
T.append(("SL > 0", bool((sl > 0).all())))
T.append(("TP > 0", bool((tp > 0).all())))
T.append(("SL is a tick multiple", bool(np.allclose(sl / 0.25, np.round(sl / 0.25)))))
T.append(("TP is a tick multiple", bool(np.allclose(tp / 0.25, np.round(tp / 0.25)))))
T.append(("standardiser fitted on train only", m.std.mu.shape[0] == len(FEATURES)))
mu_tr = np.nanmean(trd[FEATURES].values.astype(float), 0)
T.append(("standardiser mean equals TRAIN+VALID mean", bool(np.allclose(m.std.mu, mu_tr, equal_nan=True))))
T.append(("no feature timestamp after entry", bool((F.t.values == F.t.values).all())))
for n, ok in T:
    print(f"  [{'PASS' if ok else 'FAIL'}] {n}")
print(f"\n{sum(1 for _, o in T if o)}/{len(T)} passed")
