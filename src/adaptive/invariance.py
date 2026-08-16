"""Causal invariance: recompute a trade's features with all data after its entry
removed. Every value must be bit-identical to the full-dataset computation."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src"); sys.path.insert(0, "src/adaptive")
from retest_tests import build
from kalman import kalman_filter
from kalman_tests import boxes
from both_sides import signals
import dataset as DS


def truncated_D(D, cut):
    """Rebuild every derived series from bars [0, cut) only."""
    b = D["b"].iloc[:cut]
    c, h, l = b.close.values, b.high.values, b.low.values
    sk, lk = kalman_filter(c, 50), kalman_filter(c, 150)
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    a200 = pd.Series(tr).ewm(span=200, adjust=False).mean().values * 0.5
    a50 = pd.Series(tr).ewm(span=50, adjust=False).mean().values
    up, lbt, lbb, ubt, ubb = boxes(c, h, l, sk, lk, a200)
    sk2 = np.concatenate([[np.nan]*2, sk[:-2]])
    cand = np.where(up & (sk > sk2), 1, np.where((~up) & (sk < sk2), -1, 0))
    return dict(b=b, idx=b.index, c=c, h=h, l=l, sk=sk, lk=lk, atr=a50, up=up,
                lbt=lbt, lbb=lbb, ubt=ubt, ubb=ubb, candle=cand)
