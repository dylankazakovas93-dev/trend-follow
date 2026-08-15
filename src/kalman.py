"""Faithful port of Kalman Trend Levels [BigBeluga] (Pine v5).

The filter is a scalar Kalman with fixed measurement noise R*length and
process noise Q/length, so the gain converges to a constant and each line is
an EMA in steady state. Everything is causal: only src, src[1], src[2].
"""
import numpy as np


def kalman_filter(src, length, R=0.01, Q=0.1):
    n = len(src)
    est = np.full(n, np.nan)
    estimate = np.nan
    error_est = 1.0
    error_meas = R * length
    for i in range(n):
        if np.isnan(estimate):
            estimate = src[i - 1] if i >= 1 else np.nan
        prediction = estimate
        kalman_gain = error_est / (error_est + error_meas)
        estimate = prediction + kalman_gain * (src[i] - prediction)
        error_est = (1 - kalman_gain) * error_est + Q / length
        est[i] = estimate
    return est


def indicator(close, short_len=50, long_len=150):
    """Returns the three colour states the script draws.

    trend_up   : short_kalman > long_kalman        -> thick line colour, labels
    slope_up   : short_kalman > short_kalman[2]    -> thin line colour
    candle     : +1 green / -1 red / 0 gray        -> plotcandle colour
    """
    close = np.asarray(close, dtype=float)
    sk = kalman_filter(close, short_len)
    lk = kalman_filter(close, long_len)

    trend_up = sk > lk
    sk2 = np.concatenate([np.full(2, np.nan), sk[:-2]])
    slope_up = sk > sk2
    slope_dn = sk < sk2

    candle = np.where(trend_up & slope_up, 1, np.where(~trend_up & slope_dn, -1, 0))
    return sk, lk, trend_up, slope_up, candle
