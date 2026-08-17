"""Baseline characterization of the 'mu +/- k*sigma/sqrt(dev)' mean-reversion
indicator (VIX/VXN-implied daily sigma + Initial Balance extension bands),
ported faithfully from the Pine v6 source. NQ only (auto params: sigma mult
1.25, IB=60min, sigmaOffset=15.75pts hardcoded).

Causal: sigmaDay uses the PRIOR trading day's VXN close (never same-day),
matching request.security(vol_sym,"D",close[1]) in the Pine. IB range/levels
are only finalized once the IB window has actually completed. Level-touch
detection only looks forward from the bar where the level was created.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")

SIGMA_MULT = 1.25
IB_MINS = 60
SIGMA_OFFSET = 15.75   # NQ hardcoded
IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]
OOS = [2012, 2013, 2014, 2016, 2017, 2019, 2021, 2023, 2025]


def build_levels(m1, vxn, search_days=20):
    ny = m1.index.tz_convert("America/New_York")
    hm = ny.hour * 60 + ny.minute
    rth = (hm >= 9 * 60 + 30) & (hm < 16 * 60)
    rth_date = ny.date
    h, l, o, c = m1.high.values, m1.low.values, m1.open.values, m1.close.values
    n = len(m1)

    new_rth = rth & ~np.concatenate([[False], rth[:-1]])
    starts = np.where(new_rth)[0]

    vxn = vxn.dropna().sort_values("date").reset_index(drop=True)
    vxn_dates = vxn.date.dt.date.values
    vxn_vals = vxn.vxn.values

    rows = []
    for si in starts:
        d = rth_date[si]
        # prior trading day's VXN close (strictly before today, no lookahead)
        pos = np.searchsorted(vxn_dates, d, side="left") - 1
        if pos < 0:
            continue
        vxn_close = vxn_vals[pos]
        cash_open = o[si]

        # IB window: accumulate until IB_MINS minutes have elapsed from RTH start
        t0 = m1.index[si]
        end = si
        while end + 1 < n and (m1.index[end + 1] - t0).total_seconds() < IB_MINS * 60 and rth[end + 1]:
            end += 1
        if end + 1 >= n or not rth[end]:
            continue   # session cut off by data edge, skip
        ib_h = h[si:end + 1].max()
        ib_l = l[si:end + 1].min()
        ib_range = ib_h - ib_l
        ib_ext_up = ib_h + ib_range
        ib_ext_dn = ib_l - ib_range

        sigma_day = cash_open * (vxn_close / 100.0) / np.sqrt(252)
        imp_up = cash_open + SIGMA_MULT * sigma_day
        imp_dn = cash_open - SIGMA_MULT * sigma_day

        upper_mid = (ib_ext_up + imp_up) / 2
        lower_mid = (ib_ext_dn + imp_dn) / 2
        upper_level = upper_mid - SIGMA_OFFSET
        lower_level = lower_mid + SIGMA_OFFSET

        created_i = end + 1        # ibJustDone fires on the bar AFTER the IB window closes
        if created_i >= n:
            continue
        rows.append(dict(session_date=d, created_i=created_i, t=m1.index[created_i],
                          cash_open=cash_open, ib_h=ib_h, ib_l=ib_l, ib_range=ib_range,
                          vxn_close=vxn_close, sigma_day=sigma_day,
                          upper_level=upper_level, lower_level=lower_level,
                          price_at_creation=c[created_i]))

    df = pd.DataFrame(rows)
    df["year"] = pd.DatetimeIndex(df.t).year

    cap = search_days * 1440
    up_touch_i = np.full(len(df), -1, dtype=np.int64)
    lo_touch_i = np.full(len(df), -1, dtype=np.int64)
    for k, row in df.iterrows():
        s = row.created_i
        e = min(s + cap, n)
        seg_h, seg_l = h[s:e], l[s:e]
        up_mask = (seg_l <= row.upper_level) & (seg_h >= row.upper_level)
        lo_mask = (seg_l <= row.lower_level) & (seg_h >= row.lower_level)
        up_touch_i[k] = s + up_mask.argmax() if up_mask.any() else -1
        lo_touch_i[k] = s + lo_mask.argmax() if lo_mask.any() else -1

    df["up_touch_i"] = up_touch_i
    df["lo_touch_i"] = lo_touch_i
    df["up_touch_min"] = np.where(up_touch_i >= 0, up_touch_i - df.created_i.values, np.nan)
    df["lo_touch_min"] = np.where(lo_touch_i >= 0, lo_touch_i - df.created_i.values, np.nan)
    df["up_dist_pts"] = df.upper_level - df.price_at_creation
    df["lo_dist_pts"] = df.price_at_creation - df.lower_level
    return df
