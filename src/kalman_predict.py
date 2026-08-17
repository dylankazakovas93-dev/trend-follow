"""Does the causal Kalman state at t predict future NQ move magnitude/direction?

Strictly separate from the (dead) impulse->pullback->continuation hypothesis.
This asks a narrower, prior question: does the indicator's own state, before
any move, carry information about what's about to happen -- or does it only
look good in hindsight once a trend has developed.

Causality: every feature at bar i uses only sk[<=i], lk[<=i], c/h/l[<=i],
atr[<=i]. Outcome labels use only forward data (that's what a label is).
Kalman filter itself is untouched (from src/kalman.py), no re-tuning.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from impulse import load_tf
from kalman_tests import IS
OOS = [2012, 2013, 2014, 2016, 2017, 2019, 2021, 2023, 2025]


def features(D, vol_col=None):
    c, h, l, sk, lk, atr = D["c"], D["h"], D["l"], D["sk"], D["lk"], D["atr"]
    up, lbt, lbb, ubt, ubb = D["up"], D["lbt"], D["lbb"], D["ubt"], D["ubb"]
    n = len(c)

    fast_slope = np.full(n, np.nan); fast_slope[2:] = sk[2:] - sk[:-2]
    slow_slope = np.full(n, np.nan); slow_slope[2:] = lk[2:] - lk[:-2]
    d_fast_slope = np.concatenate([[np.nan], np.diff(fast_slope)])
    d_slow_slope = np.concatenate([[np.nan], np.diff(slow_slope)])
    sep = sk - lk
    sep_atr = np.divide(sep, atr, out=np.full(n, np.nan), where=atr > 0)
    d_sep = np.concatenate([[np.nan], np.diff(sep)])
    expanding = np.abs(sep) > np.concatenate([[np.nan], np.abs(sep[:-1])])

    px_fast_atr = np.divide(c - sk, atr, out=np.full(n, np.nan), where=atr > 0)
    px_slow_atr = np.divide(c - lk, atr, out=np.full(n, np.nan), where=atr > 0)
    above_both = (c > sk) & (c > lk)
    below_both = (c < sk) & (c < lk)
    between = ~above_both & ~below_both

    # bars since cross / bars since slope-sign flips
    def bars_since(bool_flip):
        out = np.full(n, np.nan)
        last = -1
        for i in range(n):
            if bool_flip[i]:
                last = i
            out[i] = i - last if last >= 0 else np.nan
        return out

    cross_flip = np.concatenate([[False], up[1:] != up[:-1]])
    bars_since_cross = bars_since(cross_flip)
    fs_sign = np.sign(np.nan_to_num(fast_slope, nan=0.0))
    ss_sign = np.sign(np.nan_to_num(slow_slope, nan=0.0))
    fs_flip = np.concatenate([[False], (fs_sign[1:] != fs_sign[:-1]) & (fs_sign[1:] != 0)])
    ss_flip = np.concatenate([[False], (ss_sign[1:] != ss_sign[:-1]) & (ss_sign[1:] != 0)])
    bars_since_fast_flip = bars_since(fs_flip)
    bars_since_slow_flip = bars_since(ss_flip)
    bars_since_box = bars_since(cross_flip)     # a box is (re)created on every flip

    # distance to / touching the currently-active box (in the current trend dir)
    box_top = np.where(up, lbt, ubt)
    box_bot = np.where(up, lbb, ubb)
    dist_to_box = np.where(up, (l - box_top), (box_bot - h))     # >0 = away from box
    dist_to_box_atr = np.divide(dist_to_box, atr, out=np.full(n, np.nan), where=atr > 0)
    touching_box = (l <= box_top) & (h >= box_bot) & np.isfinite(box_top)

    # compression/expansion z-score of |separation| vs its own trailing history
    abs_sep = np.abs(sep)
    roll_mean = pd.Series(abs_sep).rolling(20, min_periods=10).mean().values
    roll_std = pd.Series(abs_sep).rolling(20, min_periods=10).std().values
    compression_z = np.divide(abs_sep - roll_mean, roll_std, out=np.full(n, np.nan), where=roll_std > 0)

    # baseline market controls
    ret = np.diff(np.log(c), prepend=np.log(c[0]))
    rv100 = pd.Series(ret).rolling(100, min_periods=50).std().values
    atr_pct = pd.Series(atr).rolling(2000, min_periods=200).rank(pct=True).values
    recent_abs_ret = np.full(n, np.nan); recent_abs_ret[3:] = np.abs(c[3:] - c[:-3]) / atr[3:]
    recent_sgn_ret = np.full(n, np.nan); recent_sgn_ret[3:] = (c[3:] - c[:-3]) / atr[3:]

    df = pd.DataFrame({
        "fast_slope_atr": fast_slope / np.where(atr > 0, atr, np.nan),
        "slow_slope_atr": slow_slope / np.where(atr > 0, atr, np.nan),
        "fast_slope_sign": fs_sign, "slow_slope_sign": ss_sign,
        "fast_above_slow": up.astype(float),
        "sep_atr": sep_atr, "abs_sep_atr": np.abs(sep_atr),
        "d_fast_slope_atr": d_fast_slope / np.where(atr > 0, atr, np.nan),
        "d_slow_slope_atr": d_slow_slope / np.where(atr > 0, atr, np.nan),
        "d_sep_atr": d_sep / np.where(atr > 0, atr, np.nan),
        "expanding": expanding.astype(float),
        "px_fast_atr": px_fast_atr, "px_slow_atr": px_slow_atr,
        "above_both": above_both.astype(float), "below_both": below_both.astype(float),
        "between_lines": between.astype(float),
        "bars_since_cross": bars_since_cross,
        "bars_since_fast_flip": bars_since_fast_flip,
        "bars_since_slow_flip": bars_since_slow_flip,
        "bars_since_box": bars_since_box,
        "dist_to_box_atr": dist_to_box_atr, "touching_box": touching_box.astype(float),
        "compression_z": compression_z,
        "atr_pct": atr_pct, "rv100": rv100,
        "recent_abs_ret_atr": recent_abs_ret, "recent_sgn_ret_atr": recent_sgn_ret,
    })
    if vol_col is not None:
        relv = vol_col / pd.Series(vol_col).rolling(20, min_periods=10).mean().values
        df["relv"] = relv
    return df


def session_bucket(idx):
    chi = idx.tz_convert("America/Chicago")
    hm = chi.hour * 60 + chi.minute
    b = np.full(len(idx), "premarket", dtype=object)
    b[(hm >= 8 * 60 + 30) & (hm < 10 * 60)] = "first90"
    b[(hm >= 10 * 60) & (hm < 13 * 60 + 30)] = "mid"
    b[(hm >= 13 * 60 + 30) & (hm < 15 * 60)] = "final90"
    return b
