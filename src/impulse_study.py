"""Event study for the impulse -> pullback -> continuation hypothesis.

All forward-return / MFE / MAE / threshold-race measurement is done on the
1-minute execution path (not the signal timeframe's own bars), so horizons
like "5 minutes" and "15 minutes" are exact regardless of whether the signal
came from 1m/5m/30m data. This mirrors how the existing bracket engine
(engine2.py) already resolves trades on m1 -- same causality, same session
boundaries, same instrument-continuity handling.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
import engine

HOR_MIN = (5, 15, 30, 60, 120)
THRESH = (0.25, 0.5, 1.0, 1.5, 2.0)


def load_m1():
    m1 = pd.read_parquet("out/bars_1m_full.parquet").sort_index()
    b30 = pd.read_parquet("out/bars_30m_full.parquet")
    sess_map = b30.groupby("session_date").instrument_id.first()
    chi = m1.index.tz_convert("America/Chicago")
    sess_date = (chi + pd.Timedelta(hours=7)).date
    iid = pd.Series(sess_date).map(sess_map).values
    sess_last = engine.session_end_index(m1)
    return m1, iid, sess_last


def event_paths(m1, iid, sess_last, ts_list, cap=1440):
    """Forward 1m path per event: running max-high/min-low/close array, plus
    session-end offset. cap=1440 (1 trading day) is generous for the
    horizons/thresholds tested here."""
    h, l, c = m1.high.values, m1.low.values, m1.close.values
    n = len(c)
    pos = m1.index.searchsorted(pd.DatetimeIndex(ts_list), side="left")
    out = []
    for p in pos:
        if p >= n:
            out.append(None); continue
        end = min(p + cap, n)
        ii = iid[p:end]
        bad = np.where(ii != ii[0])[0]
        k = bad[0] if len(bad) else end - p
        if k < 2:
            out.append(None); continue
        out.append({"p": p, "k": k,
                     "runmax": np.maximum.accumulate(h[p:p + k]),
                     "runmin": np.minimum.accumulate(l[p:p + k]),
                     "close": c[p:p + k],
                     "sess": min(sess_last[p] - p, k - 1)})
    return out


def measure(paths, entry_px, dirs, atr, sess_flat=True, mfe_cap_min=None):
    """For every event: forward return at each horizon (minutes = bar offset
    on m1), MFE/MAE (+ time to each), and which side of each +/-thr*ATR pair
    is reached first. Returns a DataFrame, one row per event.

    mfe_cap_min bounds the MFE/MAE/race measurement window (in minutes).
    Without a cap, the window defaults to the full remaining session, which
    can be many hours away -- over that long a horizon price will almost
    always make both a new high and a new low relative to entry regardless
    of any real short-horizon edge, which mechanically forces MFE ~= MAE and
    hides genuine near-term signal. Bound it to match the horizons you
    actually care about."""
    rows = []
    for k, pth in enumerate(paths):
        row = {"idx": k}
        if pth is None:
            rows.append(row); continue
        e, d, a = entry_px[k], dirs[k], atr[k]
        rmax, rmin, cc = pth["runmax"], pth["runmin"], pth["close"]
        limit = pth["sess"] if sess_flat else pth["k"] - 1
        if mfe_cap_min is not None:
            limit = min(limit, mfe_cap_min)

        for hmin in HOR_MIN:
            j = min(hmin, limit)
            row[f"fwd_{hmin}m_bps"] = 1e4 * d * (cc[j] - e) / e

        # MFE / MAE over the (session-limited) path, causal by construction
        seg_max = rmax[:limit + 1]; seg_min = rmin[:limit + 1]
        if d > 0:
            mfe = seg_max - e; mae = e - seg_min
        else:
            mfe = e - seg_min; mae = seg_max - e
        t_mfe = int(np.argmax(mfe)); t_mae = int(np.argmax(mae))
        row["mfe_atr"] = mfe[t_mfe] / a if a > 0 else np.nan
        row["mae_atr"] = mae[t_mae] / a if a > 0 else np.nan
        row["t_mfe_min"] = t_mfe
        row["t_mae_min"] = t_mae

        for thr in THRESH:
            fav = e + d * thr * a
            adv = e - d * thr * a
            if d > 0:
                i_fav = np.searchsorted(rmax[:limit + 1], fav, side="left")
                i_adv = np.searchsorted(-rmin[:limit + 1], -adv, side="left")
            else:
                i_fav = np.searchsorted(-rmin[:limit + 1], -fav, side="left")
                i_adv = np.searchsorted(rmax[:limit + 1], adv, side="left")
            i_fav = i_fav if i_fav <= limit else 10**9
            i_adv = i_adv if i_adv <= limit else 10**9
            if i_fav == 10**9 and i_adv == 10**9:
                res = "neither"
            elif i_fav < i_adv:
                res = "fav_first"
            elif i_adv < i_fav:
                res = "adv_first"
            else:
                res = "adv_first"     # same-bar tie -> conservative
            row[f"race_{thr}"] = res
        rows.append(row)
    return pd.DataFrame(rows)


def measure_outcomes(paths, entry_px, atr, horizons=(15, 30, 60, 120)):
    """Every-bar outcome labels for the Kalman-prediction study: absolute and
    signed forward return at each horizon (bps + ATR-normalised), forward
    high-low range, max absolute excursion, and upside/downside MFE. No
    direction assumed -- these are raw price outcomes, not signal-relative."""
    n = len(paths)
    cols = {}
    for hmin in horizons:
        cols[f"absret_{hmin}m_bps"] = np.full(n, np.nan)
        cols[f"absret_{hmin}m_atr"] = np.full(n, np.nan)
        cols[f"sgnret_{hmin}m_atr"] = np.full(n, np.nan)
        cols[f"range_{hmin}m_atr"] = np.full(n, np.nan)
        cols[f"maxexc_{hmin}m_atr"] = np.full(n, np.nan)
        cols[f"up_mfe_{hmin}m_atr"] = np.full(n, np.nan)
        cols[f"dn_mfe_{hmin}m_atr"] = np.full(n, np.nan)

    for k, pth in enumerate(paths):
        if pth is None:
            continue
        e, a = entry_px[k], atr[k]
        if not (a > 0):
            continue
        rmax, rmin, cc = pth["runmax"], pth["runmin"], pth["close"]
        limit = pth["k"] - 1
        for hmin in horizons:
            j = min(hmin, limit)
            close_j = cc[j]
            cols[f"absret_{hmin}m_bps"][k] = 1e4 * abs(close_j - e) / e
            cols[f"absret_{hmin}m_atr"][k] = abs(close_j - e) / a
            cols[f"sgnret_{hmin}m_atr"][k] = (close_j - e) / a
            hi = rmax[j]; lo = rmin[j]
            cols[f"range_{hmin}m_atr"][k] = (hi - lo) / a
            cols[f"maxexc_{hmin}m_atr"][k] = max(hi - e, e - lo) / a
            cols[f"up_mfe_{hmin}m_atr"][k] = (hi - e) / a
            cols[f"dn_mfe_{hmin}m_atr"][k] = (e - lo) / a
    return pd.DataFrame(cols)
