"""Causal MAE/MFE dataset + entry-time feature set for the box-displacement legs.

Entry convention: the signal is confirmed at the close of a 30m bar; the entry
timestamp T is that bar's close, and the fill price is that close. Every feature
must be computable from information whose interval ENDED at or before T.

MAE/MFE horizon matches the canonical `run` exit: 4320 one-minute bars (3 days),
truncated at a contract change.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from retest_tests import build
from both_sides import signals
from engine import atr_series, atr_at, session_end_index

TICK = 0.25
HORIZON = 4320
IS_YEARS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]
TRAIN, VALID, OOS = [2010, 2011, 2015, 2018], [2020, 2022], [2024, 2026]


def wilder_adx(high, low, close, n=14):
    up = np.diff(high, prepend=high[0])
    dn = -np.diff(low, prepend=low[0])
    plus = np.where((up > dn) & (up > 0), up, 0.0)
    minus = np.where((dn > up) & (dn > 0), dn, 0.0)
    prev = np.concatenate([[close[0]], close[:-1]])
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev), np.abs(low - prev)))
    atr = pd.Series(tr).ewm(alpha=1/n, adjust=False).mean().values
    pdi = 100 * pd.Series(plus).ewm(alpha=1/n, adjust=False).mean().values / np.where(atr == 0, np.nan, atr)
    mdi = 100 * pd.Series(minus).ewm(alpha=1/n, adjust=False).mean().values / np.where(atr == 0, np.nan, atr)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) == 0, np.nan, pdi + mdi)
    return pd.Series(dx).ewm(alpha=1/n, adjust=False).mean().values


def build_dataset():
    D = build()
    b30, idx30, c30 = D["b"], D["idx"], D["c"]
    h30, l30 = D["h"], D["l"]
    o30 = b30.open.values
    v30 = b30.volume.values.astype(float)

    fl, fs, bl, bs = signals(D, w=0.6, x=0.25, bx=0.25, bk=3)
    ent = np.concatenate([bl, bs])
    dr = np.concatenate([np.ones(len(bl)), -np.ones(len(bs))])
    o = np.argsort(ent); ent, dr = ent[o], dr[o]
    keep = np.isin(idx30.year[ent], IS_YEARS)
    ent, dr = ent[keep], dr[keep]
    T = idx30[ent] + pd.Timedelta(minutes=30)          # entry timestamp = bar close
    px = c30[ent]

    m1 = pd.read_parquet("out/bars_1m_full.parquet").sort_index()
    iid = pd.Series(b30.instrument_id.values, index=idx30).reindex(m1.index, method="ffill").values
    m5 = m1.groupby(pd.Grouper(freq="5min")).agg(high=("high", "max"), low=("low", "min"),
                                                 close=("close", "last")).dropna()

    # ---------- causal state series on 30m ----------
    a30 = atr_series(b30, 50)
    adx = wilder_adx(h30, l30, c30, 14)
    prev_range = h30 - l30
    prev_body = np.abs(c30 - o30)
    lower_wick = np.minimum(o30, c30) - l30
    r3 = pd.Series(prev_range).rolling(3).mean().values
    volma20 = pd.Series(v30).rolling(20).mean().values
    volma5 = pd.Series(v30).rolling(5).mean().values
    ret = np.diff(np.log(c30), prepend=0.0)
    rv_s = pd.Series(ret).rolling(20).std().values
    rv_l = pd.Series(ret).rolling(100).std().values
    mom10 = c30 - np.concatenate([[c30[0]]*10, c30[:-10]])

    def at30(arr):
        return atr_at(b30, arr, T)

    # ATRs from each timeframe, each from the last bar closed by T
    A30 = at30(a30)
    A5 = atr_at(m5, atr_series(m5, 50), T)
    A1 = atr_at(m1, atr_series(m1, 50), T)

    # zone geometry, frozen at T
    lbt, lbb, ubt, ubb = D["lbt"], D["lbb"], D["ubt"], D["ubb"]
    up = D["up"]
    zone_top = np.where(dr > 0, lbt[ent], ubt[ent])
    zone_bot = np.where(dr > 0, lbb[ent], ubb[ent])
    zone_edge = np.where(dr > 0, lbt[ent], ubb[ent])       # the side price reacted from

    # bars since the trend flip that created the zone (causal)
    flip = np.zeros(len(c30), int)
    last = 0
    for i in range(1, len(c30)):
        if up[i] != up[i-1]:
            last = i
        flip[i] = last
    since_flip = ent - flip[ent]

    # prior touches of this zone, counted strictly before the entry bar
    touch = np.nan_to_num((l30 <= lbt) & (h30 >= lbb), nan=False).astype(bool)
    touch_s = np.nan_to_num((h30 >= ubb) & (l30 <= ubt), nan=False).astype(bool)
    prior_touches = np.zeros(len(ent))
    for k, i in enumerate(ent):
        t = touch if dr[k] > 0 else touch_s
        prior_touches[k] = t[flip[i]:i].sum()

    F = pd.DataFrame({
        "entry_i": ent, "t": T, "dir": dr, "entry_price": px, "year": idx30.year[ent],
        # --- volatility ---
        "atr30_pct": 1e4 * A30 / px,
        "atr5_pct": 1e4 * A5 / px,
        "atr1_pct": 1e4 * A1 / px,
        "vol_ratio_1_30": A1 / A30,
        "rv_ratio": at30(rv_s) / at30(rv_l),
        # --- previous candle geometry (bar that closed at T) ---
        "prev_range_atr": at30(prev_range) / A30,
        "prev_body_ratio": at30(prev_body) / np.where(at30(prev_range) == 0, np.nan, at30(prev_range)),
        "prev_lwick_ratio": at30(lower_wick) / np.where(at30(prev_range) == 0, np.nan, at30(prev_range)),
        "range3_atr": at30(r3) / A30,
        # --- volume ---
        "rvol20": at30(v30) / at30(volma20),
        "vol_trend": at30(volma5) / at30(volma20),
        # --- trend ---
        "adx": at30(adx),
        "mom10_atr": dr * at30(mom10) / A30,
        "dist_ema_atr": np.abs(px - D["lk"][ent]) / A30,
        # --- time ---
        "mins_since_open": ((T.tz_convert("America/Chicago") - T.tz_convert("America/Chicago").normalize())
                            .total_seconds().values / 60 - 510) % 1440,
        # --- zone geometry, frozen at T ---
        "zone_width_atr": np.abs(zone_top - zone_bot) / A30,
        "dist_to_zone_atr": np.abs(px - zone_edge) / A30,
        "since_flip": since_flip,
        "prior_touches": prior_touches,
    })

    # ---------- labels: MAE / MFE over the canonical horizon ----------
    hh, ll, cc = m1.high.values, m1.low.values, m1.close.values
    pos = m1.index.searchsorted(pd.DatetimeIndex(T), side="left")
    mae = np.full(len(ent), np.nan); mfe = np.full(len(ent), np.nan)
    t2mae = np.full(len(ent), np.nan); t2mfe = np.full(len(ent), np.nan)
    for k, p in enumerate(pos):
        if p >= len(cc):
            continue
        end = min(p + HORIZON, len(cc))
        ii = iid[p:end]
        bad = np.where(ii != ii[0])[0]
        n = bad[0] if len(bad) else end - p
        if n < 2:
            continue
        H, L = hh[p:p+n], ll[p:p+n]
        e, d = px[k], dr[k]
        if d > 0:
            fav, adv = H - e, e - L
        else:
            fav, adv = e - L, H - e
        mfe[k] = max(fav.max(), 0.0); mae[k] = max(adv.max(), 0.0)
        t2mfe[k] = int(np.argmax(fav)); t2mae[k] = int(np.argmax(adv))
    F["MAE_points"], F["MFE_points"] = mae, mfe
    F["time_to_MAE"], F["time_to_MFE"] = t2mae, t2mfe
    F["MAE_pct"] = 1e4 * mae / px
    F["MFE_pct"] = 1e4 * mfe / px
    F["MAE_ATR"] = mae / A30
    F["MFE_ATR"] = mfe / A30
    F["split"] = np.where(F.year.isin(TRAIN), "TRAIN",
                  np.where(F.year.isin(VALID), "VALID", "OOS"))
    return F.dropna(subset=["MAE_points", "MFE_points"]).reset_index(drop=True), m1, iid
