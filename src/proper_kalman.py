"""A real Kalman filter, for comparison with the BigBeluga one.

Local linear trend model: the state is [level, velocity], so the filter
estimates a SLOPE, not just a smoothed level. Two things follow that an EMA
crossover structurally cannot express:

  1. With a velocity state the level estimate leads price during a persistent
     move instead of trailing it -- this is the anti-lag property.
  2. The filter carries its own covariance, so velocity / sqrt(P_vv) is a
     t-statistic: "is the slope I estimate distinguishable from zero, given how
     uncertain I currently am?" A crossover has no notion of confidence.

Adaptivity is via normalised innovation squared. If the filter is being
surprised more than its own model predicts, it inflates process noise and
becomes responsive; when reality matches the model it smooths hard. THIS is the
feedback loop the Pine version is missing -- its covariance update never sees
price at all.

Everything is causal: state at bar i uses observations up to and including i.
"""
import numpy as np


def kalman_llt(y, q=1e-4, r=1.0, adaptive=True, nis_win=50, nis_cap=25.0):
    n = len(y)
    lvl = np.empty(n); vel = np.empty(n); tstat = np.empty(n)
    x = np.array([y[0], 0.0])
    P = np.array([[1.0, 0.0], [0.0, 1.0]])
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    H = np.array([1.0, 0.0])
    Qb = np.array([[0.25, 0.5], [0.5, 1.0]])
    nis_hist = np.zeros(nis_win); k = 0; filled = 0
    infl = 1.0
    for i in range(n):
        # predict
        x = F @ x
        P = F @ P @ F.T + q * infl * Qb
        # innovation
        S = P[0, 0] + r
        e = y[i] - x[0]
        # adapt: how surprised are we, relative to our own predicted variance?
        if adaptive:
            nis_hist[k] = (e * e) / S
            k = (k + 1) % nis_win
            filled = min(filled + 1, nis_win)
            m = nis_hist[:filled].mean() if filled else 1.0
            infl = min(max(m, 1.0), nis_cap)
        # update
        K = P[:, 0] / S
        x = x + K * e
        P = P - np.outer(K, P[0, :])
        lvl[i] = x[0]; vel[i] = x[1]
        pvv = P[1, 1]
        tstat[i] = x[1] / np.sqrt(pvv) if pvv > 0 else 0.0
    return lvl, vel, tstat


def state_from_tstat(tstat, k_in=1.0, k_out=0.0):
    """Long while the slope t-stat is convincingly positive, short while
    convincingly negative, with hysteresis so it does not chatter at zero."""
    n = len(tstat)
    st = np.zeros(n, int)
    pos = 0
    for i in range(n):
        t = tstat[i]
        if pos == 0:
            if t > k_in: pos = 1
            elif t < -k_in: pos = -1
        elif pos == 1:
            if t < -k_in: pos = -1
            elif t < k_out: pos = 0
        else:
            if t > k_in: pos = 1
            elif t > -k_out: pos = 0
        st[i] = pos
    return st
