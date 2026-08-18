"""Parent-trend-episode resumption study.

Definitions (all causal, canonical repo Kalman via kalman.indicator):
  broad direction  : trend_up = short_kalman > long_kalman
  candle state     : +1 green (trend_up & short_kalman rising vs 2 bars ago)
                      -1 red   (~trend_up & short_kalman falling vs 2 bars ago)
                       0 gray  otherwise
  episode          : a maximal run of bars with constant trend_up. episode_id
                     increments every time trend_up flips. episode_direction
                     is fixed for the whole episode (no "opposite" candle can
                     occur inside one episode, since candle=+1 requires
                     trend_up=True and candle=-1 requires trend_up=False).
  resumption event : within an episode, after at least one matching-colour bar
                     has occurred, one or more non-matching (gray) bars occur,
                     then the FIRST matching-colour bar after that gap. Only
                     that first bar counts -- not every subsequent matching bar.

Kalman/ATR/candle state is computed over the FULL continuous price history
(all years present in the parquet) because the filters and the episode/gray
state need continuous causal warm-up -- exactly how ATR, the Kalman lines,
and every regime feature elsewhere in this repo are computed. Only the final
event-level tables are filtered to IS years before being reported or tested;
no OOS-year statistic is ever computed or reported by this module.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from kalman import indicator

IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]


def _true_range(c, h, l):
    prev = np.concatenate([[c[0]], c[:-1]])
    return np.maximum(h - l, np.maximum(np.abs(h - prev), np.abs(l - prev)))


def _subsession_labels(idx):
    chi = idx.tz_convert("America/Chicago")
    frac = chi.hour + chi.minute / 60.0
    ny_active = (frac >= 8.5) & (frac < 15.0)
    return np.where(ny_active, "ny", "globex")


def build_episode_ledger(bars: pd.DataFrame, bar_minutes: float):
    """Single causal pass. Returns (per_bar_state: dict of np arrays,
    resumptions: pd.DataFrame) -- one row per resumption EVENT (not every bar).
    per_bar_state is kept for internal use / diagnostics, not persisted in full
    (millions of rows on 1m); the resumption table is the actual unit of study.
    """
    b = bars.sort_index()
    c, h, l = b.close.values, b.high.values, b.low.values
    idx = b.index
    n = len(c)

    sk, lk, trend_up, slope_up_thin, candle = indicator(c)
    atr50 = pd.Series(_true_range(c, h, l)).ewm(span=50, adjust=False).mean().values
    subsess = _subsession_labels(idx)
    sub_flip = np.concatenate([[True], subsess[1:] != subsess[:-1]])
    subsess_id = np.cumsum(sub_flip)

    ep_flip = np.concatenate([[True], trend_up[1:] != trend_up[:-1]])
    ep_id_arr = np.cumsum(ep_flip) - 1

    # per-bar outputs (kept in memory; not all persisted)
    ep_age_bars = np.zeros(n, dtype=np.int64)
    displacement = np.full(n, np.nan)
    displacement_atr = np.full(n, np.nan)
    displacement_pct = np.full(n, np.nan)
    fav_disp = np.full(n, np.nan)          # signed-in-favor displacement (>=0 once episode has moved favorably)
    max_fav = np.full(n, np.nan)           # running max favorable displacement so far
    max_adverse_retr = np.full(n, np.nan)  # running max giveback from the favorable peak
    matched = (candle == np.where(trend_up, 1, -1))
    gray_count_arr = np.zeros(n, dtype=np.int64)
    resump_count_arr = np.zeros(n, dtype=np.int64)

    resumptions = []

    ep_start_i = 0
    ep_start_price = c[0]
    path_ep = 0.0
    path_act = 0.0
    fav_peak = -np.inf
    fav_peak_i = 0
    had_matched = False
    in_gray = False
    last_match_i = -1
    first_match_i = -1
    gray_count = 0
    resump_count = 0
    subsess_start_i = 0

    for i in range(n):
        if ep_flip[i]:
            ep_start_i = i
            ep_start_price = c[i]
            path_ep = 0.0
            path_act = 0.0
            fav_peak = -np.inf
            fav_peak_i = i
            had_matched = False
            in_gray = False
            last_match_i = -1
            first_match_i = -1
            gray_count = 0
            resump_count = 0
        if sub_flip[i]:
            subsess_start_i = i

        if i > ep_start_i:
            path_ep += abs(c[i] - c[i - 1])
        d = trend_up[i]
        signed_disp = (c[i] - ep_start_price) if d else (ep_start_price - c[i])  # positive = favorable
        ep_age_bars[i] = i - ep_start_i
        displacement[i] = c[i] - ep_start_price
        displacement_pct[i] = (c[i] - ep_start_price) / ep_start_price if ep_start_price else np.nan
        a = atr50[i]
        displacement_atr[i] = displacement[i] / a if a and np.isfinite(a) and a > 0 else np.nan
        fav_disp[i] = signed_disp
        if signed_disp > fav_peak:
            fav_peak = signed_disp
            fav_peak_i = i
        max_fav[i] = fav_peak
        max_adverse_retr[i] = (fav_peak - signed_disp) if np.isfinite(fav_peak) else np.nan

        if had_matched and first_match_i >= 0 and i > first_match_i:
            path_act += abs(c[i] - c[i - 1])

        is_match = bool(matched[i])
        if is_match:
            if had_matched and in_gray:
                # ---- RESUMPTION EVENT ----
                resump_count += 1
                interruption_bars = i - last_match_i
                # net/path for episode-anchored efficiency (ER_episode)
                net_ep = abs(c[i] - ep_start_price)
                er_episode = net_ep / path_ep if path_ep > 0 else np.nan
                net_act = abs(c[i] - c[first_match_i])
                er_activation = net_act / path_act if path_act > 0 else np.nan

                def local_eff(N):
                    if i - N < 0:
                        return np.nan
                    net = abs(c[i] - c[i - N])
                    path = np.sum(np.abs(np.diff(c[i - N:i + 1])))
                    return net / path if path > 0 else np.nan

                er_local_3 = local_eff(3)
                er_local_6 = local_eff(6)

                retr_from_peak_bar_i = fav_peak_i
                interruption_retracement_pts = fav_peak - signed_disp
                interruption_retracement_pct = interruption_retracement_pts / ep_start_price if ep_start_price else np.nan
                interruption_retracement_atr = interruption_retracement_pts / a if a and np.isfinite(a) and a > 0 else np.nan
                pct_retr_from_mfe = (fav_peak - signed_disp) / fav_peak if fav_peak and np.isfinite(fav_peak) and fav_peak > 0 else np.nan

                resumptions.append(dict(
                    timestamp=idx[i], bar_i=i, episode_id=int(ep_id_arr[i]),
                    episode_direction=("up" if d else "down"),
                    episode_start_timestamp=idx[ep_start_i],
                    price_at_episode_start=ep_start_price, price_now=c[i],
                    resumption_number=resump_count,
                    interruption_duration_bars=interruption_bars,
                    interruption_duration_minutes=interruption_bars * bar_minutes,
                    interruption_retracement_pts=interruption_retracement_pts,
                    interruption_retracement_pct=interruption_retracement_pct,
                    interruption_retracement_atr=interruption_retracement_atr,
                    deepest_retracement_from_peak=max_adverse_retr[i],
                    distance_to_fast_kalman=abs(c[i] - sk[i]),
                    distance_to_slow_kalman=abs(c[i] - lk[i]),
                    ER_episode=er_episode, ER_activation=er_activation,
                    ER_local_3=er_local_3, ER_local_6=er_local_6,
                    episode_age_bars=ep_age_bars[i],
                    episode_age_minutes=ep_age_bars[i] * bar_minutes,
                    displacement_atr=displacement_atr[i],
                    displacement_pct=displacement_pct[i],
                    prior_resumptions=resump_count - 1,
                    pct_retracement_from_mfe=pct_retr_from_mfe,
                    time_since_last_match_minutes=interruption_bars * bar_minutes,
                    bars_since_last_new_extreme=i - fav_peak_i,
                    minutes_since_last_new_extreme=(i - fav_peak_i) * bar_minutes,
                    subsession=subsess[i],
                    minutes_since_subsession_start=(i - subsess_start_i) * bar_minutes,
                    gray_interruptions_so_far=gray_count,
                    fast_kalman=sk[i], slow_kalman=lk[i], close=c[i], atr50=a,
                ))
                in_gray = False
            else:
                if not had_matched:
                    had_matched = True
                    first_match_i = i
                in_gray = False
            last_match_i = i
        else:
            if had_matched:
                if not in_gray:
                    gray_count += 1
                in_gray = True

        gray_count_arr[i] = gray_count
        resump_count_arr[i] = resump_count

    per_bar = dict(idx=idx, c=c, trend_up=trend_up, candle=candle, ep_id=ep_id_arr,
                    ep_age_bars=ep_age_bars, displacement=displacement,
                    displacement_atr=displacement_atr, displacement_pct=displacement_pct,
                    max_fav=max_fav, max_adverse_retr=max_adverse_retr,
                    gray_count=gray_count_arr, resump_count=resump_count_arr,
                    sk=sk, lk=lk, atr50=atr50)
    res_df = pd.DataFrame(resumptions)
    if len(res_df):
        res_df["year"] = pd.DatetimeIndex(res_df.timestamp).year
        res_df["is_year"] = res_df["year"].isin(IS)
    return per_bar, res_df
