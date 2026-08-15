"""Q1: can we tell the top 1% of trades apart AT THE FLIP, with no lookahead?

For every flip we record features computable from bars up to and including the
flip bar, then the outcome (points to the next flip). If any feature separates
the monsters from the noise, its deciles will show it.

IN-SAMPLE YEARS ONLY. The filter itself runs continuously across all bars --
it is recursive and needs contiguous history for its state to be correct at the
start of each in-sample year -- but every statistic reported is computed on
in-sample rows alone.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

IS_YEARS = {2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026}


def rolling(a, n, fn):
    out = np.full(len(a), np.nan)
    for i in range(n, len(a)):
        out[i] = fn(a[i-n:i])
    return out


def features(bars, short_len=15, long_len=45):
    c = bars.close.values; h = bars.high.values; l = bars.low.values
    v = bars.volume.values.astype(float)
    n = len(c)
    sk, lk, tu, su, cand = indicator(c, short_len, long_len)
    st = np.where(tu, 1, -1)

    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    atr = pd.Series(tr).ewm(span=50, adjust=False).mean().values

    ret = np.diff(np.log(c), prepend=np.log(c[0]))
    vol20 = pd.Series(ret).rolling(20).std().values
    vol100 = pd.Series(ret).rolling(100).std().values
    sma200 = pd.Series(c).rolling(200).mean().values
    vol_ma20 = pd.Series(v).rolling(20).mean().values
    vol_ma100 = pd.Series(v).rolling(100).mean().values

    # slower version of the same engine, for agreement
    sk2, lk2, tu2, _, _ = indicator(c, short_len * 4, long_len * 4)
    st2 = np.where(tu2, 1, -1)

    flips = np.where(st[1:] != st[:-1])[0] + 1
    prev_flip = np.concatenate([[0], flips[:-1]])

    rows = []
    for j, i in enumerate(flips):
        if i < 250 or i >= n - 1:
            continue
        nxt = flips[j+1] if j + 1 < len(flips) else n - 1
        d = st[i]
        rows.append({
            "t": bars.index[i],
            "dir": d,
            "pts": d * (c[nxt] - c[i]),
            "bars_held": nxt - i,
            # --- features, all known at bar i ---
            "atr_pct": 100 * atr[i] / c[i],
            "vol_ratio": vol20[i] / vol100[i] if vol100[i] else np.nan,
            "dist_anchor": (c[i] - sma200[i]) / atr[i],
            "dist_anchor_signed": d * (c[i] - sma200[i]) / atr[i],
            "htf_agree": 1.0 if st2[i] == d else 0.0,
            "vol_surge": v[i] / vol_ma20[i] if vol_ma20[i] else np.nan,
            "vol_trend": vol_ma20[i] / vol_ma100[i] if vol_ma100[i] else np.nan,
            "prev_run": i - prev_flip[j],
            "hour_ct": bars.index[i].tz_convert("America/Chicago").hour,
            "dow": bars.index[i].dayofweek,
            "kal_slope": d * (lk[i] - lk[i-10]) / atr[i],
        })
    f = pd.DataFrame(rows)
    f["year"] = f.t.dt.year
    return f


def decile_report(f, col, target_q=0.99):
    d = f.dropna(subset=[col]).copy()
    if d[col].nunique() < 5:
        g = d.groupby(col)
    else:
        d["bucket"] = pd.qcut(d[col], 5, duplicates="drop")
        g = d.groupby("bucket", observed=True)
    thr = f.pts.quantile(target_q)
    r = g.agg(n=("pts", "size"), mean_pts=("pts", "mean"),
              median_pts=("pts", "median"),
              pct_monster=("pts", lambda s: 100 * (s >= thr).mean()))
    return r.round(2)


if __name__ == "__main__":
    bars = pd.read_parquet(sys.argv[1] if len(sys.argv) > 1 else "out/bars_30m_full.parquet")
    f = features(bars)
    f_is = f[f.year.isin(IS_YEARS)].copy()
    print(f"all flips {len(f):,}   IN-SAMPLE flips {len(f_is):,}   years {sorted(f_is.year.unique())}")
    thr = f_is.pts.quantile(0.99)
    print(f"IS gross {f_is.pts.sum():+.0f} pts, median trade {f_is.pts.median():.1f}, "
          f"top-1% threshold {thr:.0f} pts, {(f_is.pts>=thr).sum()} monsters\n")
    for col in ["atr_pct","vol_ratio","dist_anchor_signed","htf_agree","vol_surge",
                "vol_trend","prev_run","kal_slope","hour_ct","dow"]:
        print(f"--- {col} ---")
        print(decile_report(f_is, col).to_string())
        print()
