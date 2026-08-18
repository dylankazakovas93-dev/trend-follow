"""Event study on the resumption ledgers (Parts 5-9). IS-year events only.
Forward returns use native bar horizons (+1/+3/+6 bars) uniformly across
timeframes, plus fixed-minute horizons (15/30/60/120min) on sub-30m
timeframes only (omitted where the horizon is shorter than one bar, per spec).
"""
import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "src")
from trend_episodes import IS

TFS = [("1m", "out/bars_1m_full.parquet", 1), ("3m", "out/bars_3m_full.parquet", 3),
       ("5m", "out/bars_5m_full.parquet", 5), ("15m", "out/bars_15m_full.parquet", 15),
       ("30m", "out/bars_30m_full.parquet", 30), ("60m", "out/bars_1h_full.parquet", 60)]


def session_date(idx):
    chi = idx.tz_convert("America/Chicago")
    return (chi + pd.Timedelta(hours=7)).date


def fwd_returns(res, c, h, l, idx, bar_minutes):
    """Direction-adjusted forward bps + MFE/MAE bps for native +1/+3/+6 bars
    and (if bar_minutes <= 15) fixed 15/30/60/120-min horizons."""
    n = len(c)
    bi = res.bar_i.values
    d = np.where(res.episode_direction.values == "up", 1.0, -1.0)
    entry = c[bi]
    out = {}
    horizons_native = [1, 3, 6]
    for k in horizons_native:
        tgt = bi + k
        valid = tgt < n
        ret = np.full(len(res), np.nan)
        mfe = np.full(len(res), np.nan)
        mae = np.full(len(res), np.nan)
        for j in np.where(valid)[0]:
            i0, i1 = bi[j] + 1, tgt[j]
            if i1 < i0:
                continue
            wh, wl = h[i0:i1 + 1], l[i0:i1 + 1]
            if len(wh) == 0:
                continue
            e = entry[j]; dd = d[j]
            ret[j] = dd * (c[tgt[j]] - e) / e * 1e4
            if dd > 0:
                mfe[j] = (wh.max() - e) / e * 1e4
                mae[j] = (e - wl.min()) / e * 1e4
            else:
                mfe[j] = (e - wl.min()) / e * 1e4
                mae[j] = (wh.max() - e) / e * 1e4
        out[f"ret_bps_n{k}"] = ret
        out[f"mfe_bps_n{k}"] = mfe
        out[f"mae_bps_n{k}"] = mae

    if bar_minutes <= 15:
        for H in (15, 30, 60, 120):
            if H < bar_minutes:
                continue
            target_time = idx[bi] + pd.Timedelta(minutes=H)
            tgt = idx.searchsorted(target_time, side="left")
            valid = tgt < n
            ret = np.full(len(res), np.nan)
            mfe = np.full(len(res), np.nan)
            mae = np.full(len(res), np.nan)
            for j in np.where(valid)[0]:
                i0, i1 = bi[j] + 1, tgt[j]
                if i1 < i0:
                    continue
                wh, wl = h[i0:i1 + 1], l[i0:i1 + 1]
                if len(wh) == 0:
                    continue
                e = entry[j]; dd = d[j]
                ret[j] = dd * (c[tgt[j]] - e) / e * 1e4
                if dd > 0:
                    mfe[j] = (wh.max() - e) / e * 1e4
                    mae[j] = (e - wl.min()) / e * 1e4
                else:
                    mfe[j] = (e - wl.min()) / e * 1e4
                    mae[j] = (wh.max() - e) / e * 1e4
            out[f"ret_bps_m{H}"] = ret
            out[f"mfe_bps_m{H}"] = mfe
            out[f"mae_bps_m{H}"] = mae
    return pd.DataFrame(out, index=res.index)


def block_bootstrap_ci(res, col, group_col="episode_id", n_boot=500, seed=0):
    """Cluster (episode-level) block bootstrap CI for the mean of `col`."""
    rng = np.random.default_rng(seed)
    groups = res.groupby(group_col)[col].apply(lambda s: s.dropna().values)
    groups = [g for g in groups if len(g) > 0]
    if not groups:
        return (np.nan, np.nan, np.nan)
    G = len(groups)
    means = []
    for _ in range(n_boot):
        idxs = rng.integers(0, G, G)
        sample = np.concatenate([groups[k] for k in idxs])
        if len(sample):
            means.append(sample.mean())
    means = np.array(means)
    return (np.nanpercentile(means, 2.5), np.nanmean(means), np.nanpercentile(means, 97.5))


def quantile_table(res, bucket_col, metric_col="ret_bps_n3", n_bins=5, labels=None):
    valid = res.dropna(subset=[bucket_col, metric_col])
    if len(valid) < n_bins * 10:
        return None
    try:
        q = pd.qcut(valid[bucket_col], n_bins, duplicates="drop")
    except ValueError:
        return None
    g = valid.groupby(q, observed=True)
    tbl = g.apply(lambda d: pd.Series({
        "n": len(d), "mean_bps": d[metric_col].mean(), "median_bps": d[metric_col].median(),
        "win_rate": (d[metric_col] > 0).mean(),
        "mfe": d[f"mfe_bps_n3"].mean() if "mfe_bps_n3" in d else np.nan,
        "mae": d[f"mae_bps_n3"].mean() if "mae_bps_n3" in d else np.nan,
        "n_episodes": d.episode_id.nunique(),
        "n_sessions": d.session_date.nunique(),
    }), include_groups=False)
    tbl["mfe_mae"] = tbl["mfe"] / tbl["mae"]
    return tbl


results_summary = {}
t0 = time.time()
for name, path, mins in TFS:
    tt = time.time()
    res_all = pd.read_parquet(f"out/resumptions_{name}.parquet")
    res = res_all[res_all.is_year].copy()
    if len(res) < 100:
        print(f"{name}: too few IS resumptions ({len(res)}), skipping"); continue
    b = pd.read_parquet(path).sort_index()
    c, h, l = b.close.values, b.high.values, b.low.values
    idx = b.index
    res["session_date"] = session_date(pd.DatetimeIndex(res.timestamp))
    fwd = fwd_returns(res, c, h, l, idx, mins)
    res = pd.concat([res.reset_index(drop=True), fwd.reset_index(drop=True)], axis=1)
    res.to_parquet(f"out/resumptions_{name}_study.parquet")

    metric = "ret_bps_n3"
    qt = quantile_table(res, "ER_episode", metric)
    results_summary[name] = dict(res=res, ER_episode_quintiles=qt)
    print(f"{name}: n={len(res)} unique_episodes={res.episode_id.nunique()} unique_sessions={res.session_date.nunique()}  {time.time()-tt:.1f}s", flush=True)
    if qt is not None:
        print(qt.round(2).to_string())
    print()

print(f"total elapsed {time.time()-t0:.1f}s")
