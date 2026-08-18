"""ML research on the box-tap+confirm gold system: skip/take AND delayed/
conditional entry (ENTER NOW / WAIT / CANCEL), approximating systematic
discretion around the frozen, unchanged box-tap setup.

Base signal (frozen, unchanged): box tap + close beyond fast Kalman line
within 1-2 bars = "confirm bar". Frozen bracket for labeling and execution:
stop = |entry - slow_kalman| + buf_atr*ATR50, buf_atr=0.3, TP = 2.0*stop,
no session-flat (gold), cap=90 trading days. These are exactly the settings
already validated as the best net-of-slippage config this session.

Everything a decision at bar t may use must be computable from bars <= t.
Labels (the eventual R if entered at bar t) use forward data ONLY as a
training target, never as a feature.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import kalman_filter
from kalman_tests import boxes
from retest_tests import hurst_rolling
import engine2

GOLD_IS = [2018, 2020, 2022, 2024, 2026]     # the 5 designated IS years -- OOS never touched
RR = 2.0
BUF_ATR = 0.3
K_MAX = 4          # bars beyond the confirm bar the policy may wait
SLIP_PTS = 2 * 4 * 0.1


def load_gold_30m():
    b30 = pd.read_parquet("/tmp/claude-0/-home-user-trend-follow/3df42bcb-ebf6-5378-8738-5c9a05c34045/scratchpad/gold_30m.parquet")
    return b30


def build_base_signal(b30):
    c, h, l, o = b30.close.values, b30.high.values, b30.low.values, b30.open.values
    idx = b30.index
    n = len(c)
    sk = kalman_filter(c, 50); lk = kalman_filter(c, 150)
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    atr200 = pd.Series(tr).ewm(span=200, adjust=False).mean().values * 0.5
    atr50 = pd.Series(tr).ewm(span=50, adjust=False).mean().values
    atr14 = pd.Series(tr).ewm(span=14, adjust=False).mean().values
    up, lbt, lbb, ubt, ubb = boxes(c, h, l, sk, lk, atr200)
    sk2 = np.concatenate([[np.nan] * 2, sk[:-2]])
    slope_up, slope_dn = sk > sk2, sk < sk2
    candle = np.where(up & slope_up, 1, np.where((~up) & slope_dn, -1, 0))
    flip = np.concatenate([[True], up[1:] != up[:-1]])
    bars_since_flip = np.zeros(n, dtype=int)
    last = 0
    for i in range(n):
        if flip[i]:
            last = i
        bars_since_flip[i] = i - last

    def fresh(m):
        m = np.nan_to_num(m, nan=False).astype(bool)
        return m & ~np.concatenate([[False], m[:-1]])

    tap_long = fresh((l <= lbt) & (h >= lbb)) & (candle == 1) & (c > lbt)
    tap_short = fresh((h >= ubb) & (l <= ubt)) & (candle == -1) & (c < ubb)

    def confirm(mask, is_long_):
        out = []
        for i in np.where(mask)[0]:
            for j in (i + 1, i + 2):
                if j >= n:
                    break
                if is_long_ and c[j] > sk[j]:
                    out.append((i, j, 1)); break
                if (not is_long_) and c[j] < sk[j]:
                    out.append((i, j, -1)); break
        return out

    conf = confirm(tap_long, True) + confirm(tap_short, False)
    conf.sort(key=lambda x: x[1])

    D = dict(c=c, h=h, l=l, o=o, idx=idx, sk=sk, lk=lk, atr50=atr50, atr14=atr14,
             atr200=atr200, up=up, lbt=lbt, lbb=lbb, ubt=ubt, ubb=ubb,
             bars_since_flip=bars_since_flip, n=n)
    tap_i = np.array([i for i, j, d in conf])
    confirm_i = np.array([j for i, j, d in conf])
    direction = np.array([d for i, j, d in conf], dtype=float)
    return D, tap_i, confirm_i, direction


def variance_ratio(logp, k, win=200):
    """Rolling variance ratio VR(k) = Var(k-period return) / (k * Var(1-period
    return)), causal (uses only the trailing `win` bars up to and including i).
    VR=1 -> pure random walk, >1 persistent, <1 mean-reverting."""
    n = len(logp)
    ret1 = np.diff(logp, prepend=logp[0])
    retk = logp - np.concatenate([np.full(k, np.nan), logp[:-k]])
    out = np.full(n, np.nan)
    for i in range(win, n, 5):    # step=5 like hurst_rolling, forward-filled
        v1 = np.var(ret1[i - win:i])
        vk = np.nanvar(retk[i - win:i])
        if v1 > 0 and np.isfinite(vk):
            out[i] = vk / (k * v1)
    return pd.Series(out).ffill().values


def base_features(D):
    """Causal state features computable at any bar i from bars <= i."""
    c, h, l, o, atr50, atr14 = D["c"], D["h"], D["l"], D["o"], D["atr50"], D["atr14"]
    n = len(c)
    logp = np.log(c)

    ret = {}
    for k in (1, 3, 5, 10, 20):
        r = np.full(n, np.nan); r[k:] = (c[k:] - c[:-k]) / atr50[k:]
        ret[f"ret_{k}"] = r

    lret = np.diff(logp, prepend=logp[0])
    rv = {}
    for w in (10, 20, 50):
        rv[f"rv_{w}"] = pd.Series(lret).rolling(w, min_periods=w // 2).std().values
    vol_of_vol = pd.Series(rv["rv_10"]).rolling(20, min_periods=10).std().values

    atr_ratio = atr14 / np.where(atr50 > 0, atr50, np.nan)     # expansion/contraction

    hurst_short = hurst_rolling(logp, win=50, step=5)
    hurst_med = hurst_rolling(logp, win=150, step=5)
    hurst_long = hurst_rolling(logp, win=300, step=10)
    d_hurst_med = np.concatenate([[np.nan] * 5, hurst_med[5:] - hurst_med[:-5]])

    vr2 = variance_ratio(logp, 2, win=200)
    vr4 = variance_ratio(logp, 4, win=200)
    vr8 = variance_ratio(logp, 8, win=200)

    # Kaufman efficiency ratio (trend vs chop), trailing window
    win_er = 20
    net = np.full(n, np.nan); net[win_er:] = np.abs(c[win_er:] - c[:-win_er])
    path = pd.Series(np.abs(np.diff(c, prepend=c[0]))).rolling(win_er, min_periods=win_er).sum().values
    er = net / np.where(path > 0, path, np.nan)

    rng = np.maximum(h - l, 1e-9)
    body = np.abs(c - o) / rng
    up_wick = (h - np.maximum(o, c)) / rng
    dn_wick = (np.minimum(o, c) - l) / rng
    body3 = pd.Series(body).rolling(3, min_periods=1).mean().values
    upwick3 = pd.Series(up_wick).rolling(3, min_periods=1).mean().values
    dnwick3 = pd.Series(dn_wick).rolling(3, min_periods=1).mean().values

    z_move = ret["ret_1"] / np.where(rv["rv_10"] > 0, rv["rv_10"], np.nan)   # jump/abnormal-move z

    idx = D["idx"]
    ny = idx.tz_convert("America/New_York")
    hm = ny.hour * 60 + ny.minute
    hour_sin = np.sin(2 * np.pi * hm / 1440)
    hour_cos = np.cos(2 * np.pi * hm / 1440)
    dow = ny.dayofweek.values.astype(float)
    session = np.select(
        [((hm >= 18 * 60) & (hm < 20 * 60)), ((hm >= 20 * 60) | (hm < 3 * 60)),
         ((hm >= 3 * 60) & (hm < 9 * 60 + 30)), ((hm >= 9 * 60 + 30) & (hm < 12 * 60)),
         ((hm >= 12 * 60) & (hm < 16 * 60))],
        [0, 1, 2, 3, 4], default=5)

    df = pd.DataFrame({**ret, **rv,
                        "vol_of_vol": vol_of_vol, "atr_ratio": atr_ratio,
                        "hurst_short": hurst_short, "hurst_med": hurst_med, "hurst_long": hurst_long,
                        "d_hurst_med": d_hurst_med,
                        "vr2": vr2, "vr4": vr4, "vr8": vr8,
                        "efficiency_ratio": er, "body3": body3, "upwick3": upwick3, "dnwick3": dnwick3,
                        "z_move": z_move, "hour_sin": hour_sin, "hour_cos": hour_cos, "dow": dow,
                        "session": session})
    return df


def adx_rsi(h, l, c, period=14):
    up_move = np.diff(h, prepend=h[0])
    dn_move = -np.diff(l, prepend=l[0])
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    prev = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))
    atr = pd.Series(tr).ewm(alpha=1/period, adjust=False).mean().values
    plus_di = 100 * pd.Series(plus_dm).ewm(alpha=1/period, adjust=False).mean().values / np.where(atr>0, atr, np.nan)
    minus_di = 100 * pd.Series(minus_dm).ewm(alpha=1/period, adjust=False).mean().values / np.where(atr>0, atr, np.nan)
    dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di+minus_di)>0, plus_di+minus_di, np.nan)
    adx = pd.Series(dx).ewm(alpha=1/period, adjust=False).mean().values

    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain).ewm(alpha=1/period, adjust=False).mean().values
    avg_loss = pd.Series(loss).ewm(alpha=1/period, adjust=False).mean().values
    rs = avg_gain / np.where(avg_loss>0, avg_loss, np.nan)
    rsi = 100 - 100/(1+rs)
    return adx, rsi


def build_dataset(D, tap_i, confirm_i, direction, base_df):
    """One row per (signal, k) candidate decision point, k=0..K_MAX bars after
    the confirm bar. Features = base_df at bar (confirm_i+k) [pre-signal state,
    causal] + since-signal path state computed only from bars in [confirm_i,
    confirm_i+k] [also fully causal -- no information beyond bar confirm_i+k
    is used]. Label = R if entered at that bar's close with the frozen
    bracket, resolved on the forward 1-minute-equivalent 30m path -- used ONLY
    as a training target, never as an input feature.
    """
    c, h, l, lk, atr50, idx = D["c"], D["h"], D["l"], D["lk"], D["atr50"], D["idx"]
    n = D["n"]
    adx, rsi = adx_rsi(h, l, c)

    lbt, lbb, ubt, ubb = D["lbt"], D["lbb"], D["ubt"], D["ubb"]
    rows = []
    for sidx, (i0, j0, d) in enumerate(zip(tap_i, confirm_i, direction)):
        year = idx[j0].year
        if year not in GOLD_IS:
            continue
        run_max = c[j0]; run_min = c[j0]
        retested = False
        rejected_last = 0.0
        for k in range(0, K_MAX + 1):
            j = j0 + k
            if j >= n:
                break
            run_max = max(run_max, h[j]); run_min = min(run_min, l[j])
            a = atr50[j]
            if not (a > 0):
                continue
            ret_since = d * (c[j] - c[j0]) / a
            mfe_since = d * (run_max - c[j0]) / a if d > 0 else d * (run_min - c[j0]) / a
            mae_since = d * (run_min - c[j0]) / a if d > 0 else d * (run_max - c[j0]) / a
            mfe_since = max(mfe_since, 0.0); mae_since = min(mae_since, 0.0)
            # rejection: wick against the trade direction on THIS bar, in ATR units
            rejected_last = (h[j] - c[j]) / a if d > 0 else (c[j] - l[j]) / a
            # retest: has price come back to touch the originating box edge since confirm
            if d > 0 and l[j] <= lbt[i0]:
                retested = True
            if d < 0 and h[j] >= ubb[i0]:
                retested = True
            row = base_df.iloc[j].to_dict()
            row.update(dict(signal_id=sidx, tap_i=i0, confirm_i=j0, k=k, entry_i=j,
                             dir=d, year=year, adx=adx[j], rsi=rsi[j],
                             ret_since_signal=ret_since, mfe_since_signal=mfe_since,
                             mae_since_signal=mae_since, rejection_last_bar=rejected_last,
                             retested_since_signal=float(retested), bars_since_signal=k,
                             stop_dist=abs(c[j] - lk[j]) + BUF_ATR * a, entry_px=c[j],
                             entry_ts=idx[j] + pd.Timedelta(minutes=30)))
            rows.append(row)
    return pd.DataFrame(rows)


def label_R(df, m1, iid, sess_last):
    et = pd.DatetimeIndex(df.entry_ts)
    paths = engine2.precompute(m1, et, iid, sess_last, cap=90 * 1440)
    off, pnl, how = engine2.resolve(paths, df.entry_px.values, df.dir.values, df.stop_dist.values, RR, 1.0, False)
    filled = off >= 0
    pnl_net = pnl.copy(); pnl_net[filled] -= SLIP_PTS
    R = np.where(filled, pnl_net / df.stop_dist.values, np.nan)
    df = df.copy()
    df["R"] = R
    df["how"] = how
    df["filled"] = filled
    return df
