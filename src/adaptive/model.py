"""Low-capacity conditional MAE/MFE models + bracket derivation.

Feature set (9), chosen on TRAIN diagnostics and correlation pruning only:
  atr30_pct        volatility level          MAE spread 3.7x, MFE trend 0.91
  dist_ema_atr     distance from slow line   MAE trend 0.95
  prev_range_atr   decisiveness of the bar   MAE trend -0.68 (inverse)
  rvol20           volume confirmation       MAE trend -0.57 (inverse)
  adx              trend strength            MAE 0.54 / MFE 0.42
  mom10_atr        momentum into entry       MAE trend 0.74
  zone_width_atr   zone geometry             MAE trend -0.63
  dist_to_zone_atr distance to the edge      MFE trend 0.81
  prev_body_ratio  bar body share            MAE 0.60 / MFE -0.52
Dropped as redundant: atr5_pct, atr1_pct (r=0.65-0.90 with atr30_pct),
vol_ratio_1_30, range3_atr (r=0.76-0.80 with prev_range_atr).
Dropped as uninformative: rv_ratio, mins_since_open, prev_lwick_ratio,
since_flip, prior_touches.
"""
import numpy as np, pandas as pd
from sklearn.linear_model import QuantileRegressor, Ridge
from sklearn.tree import DecisionTreeRegressor

FEATURES = ["atr30_pct", "dist_ema_atr", "prev_range_atr", "rvol20", "adx",
            "mom10_atr", "zone_width_atr", "dist_to_zone_atr", "prev_body_ratio"]
CAP_BPS = 100.0          # 1% of entry price
TICK = 0.25


class Standardiser:
    """Fitted on training rows only; never refit on validation or OOS."""
    def __init__(self): self.mu = None; self.sd = None
    def fit(self, X):
        self.mu = np.nanmean(X, 0); self.sd = np.nanstd(X, 0); self.sd[self.sd == 0] = 1.0
        return self
    def transform(self, X):
        Z = (np.where(np.isnan(X), self.mu, X) - self.mu) / self.sd
        return np.clip(Z, -4, 4)


class ExcursionModel:
    """Predicts a chosen quantile of MAE and of MFE, in bps of entry price."""
    def __init__(self, kind="quantile", q_mae=0.70, q_mfe=0.60, alpha=1.0, depth=3):
        self.kind, self.q_mae, self.q_mfe, self.alpha, self.depth = kind, q_mae, q_mfe, alpha, depth

    def fit(self, df):
        X = df[FEATURES].values.astype(float)
        self.std = Standardiser().fit(X)
        Z = self.std.transform(X)
        ymae, ymfe = np.log(df.MAE_pct.clip(lower=1.0)), np.log(df.MFE_pct.clip(lower=1.0))
        if self.kind == "quantile":
            self.m_mae = QuantileRegressor(quantile=self.q_mae, alpha=self.alpha, solver="highs").fit(Z, ymae)
            self.m_mfe = QuantileRegressor(quantile=self.q_mfe, alpha=self.alpha, solver="highs").fit(Z, ymfe)
        elif self.kind == "ridge":
            self.m_mae = Ridge(alpha=10.0).fit(Z, ymae)
            self.m_mfe = Ridge(alpha=10.0).fit(Z, ymfe)
            # shift a ridge central prediction up to the requested quantile using
            # the TRAINING residual quantile only
            self.off_mae = np.quantile(ymae - self.m_mae.predict(Z), self.q_mae)
            self.off_mfe = np.quantile(ymfe - self.m_mfe.predict(Z), self.q_mfe)
        else:
            self.m_mae = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=40,
                                               random_state=0).fit(Z, ymae)
            self.m_mfe = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=40,
                                               random_state=0).fit(Z, ymfe)
            self.off_mae = np.quantile(ymae - self.m_mae.predict(Z), self.q_mae)
            self.off_mfe = np.quantile(ymfe - self.m_mfe.predict(Z), self.q_mfe)
        self.fallback_mae = float(np.quantile(df.MAE_pct, self.q_mae))
        self.fallback_mfe = float(np.quantile(df.MFE_pct, self.q_mfe))
        return self

    def predict(self, df):
        X = df[FEATURES].values.astype(float)
        Z = self.std.transform(X)
        if self.kind == "quantile":
            mae, mfe = np.exp(self.m_mae.predict(Z)), np.exp(self.m_mfe.predict(Z))
        else:
            mae = np.exp(self.m_mae.predict(Z) + self.off_mae)
            mfe = np.exp(self.m_mfe.predict(Z) + self.off_mfe)
        mae = np.where(np.isfinite(mae) & (mae > 0), mae, self.fallback_mae)
        mfe = np.where(np.isfinite(mfe) & (mfe > 0), mfe, self.fallback_mfe)
        return mae, mfe


def brackets(pred_mae_bps, pred_mfe_bps, entry_px, k_sl=1.0, k_tp=1.0):
    """bps -> point distances, tick-rounded AWAY from entry, hard-capped at 1%."""
    sl = pred_mae_bps * k_sl / 1e4 * entry_px
    tp = pred_mfe_bps * k_tp / 1e4 * entry_px
    cap = 0.01 * entry_px
    sl = np.ceil(sl / TICK) * TICK          # round away: never a tighter stop than intended
    tp = np.ceil(tp / TICK) * TICK          # round away: never an easier target than intended
    sl = np.minimum(sl, np.floor(cap / TICK) * TICK)
    tp = np.minimum(tp, np.floor(cap / TICK) * TICK)
    sl = np.maximum(sl, TICK); tp = np.maximum(tp, TICK)
    return sl, tp
