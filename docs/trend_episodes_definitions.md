# Trend-episode resumption study — definitions

Code: `src/trend_episodes.py` (episode/resumption ledger builder),
`src/trend_episodes_build.py` (per-timeframe build driver),
`src/trend_episodes_study.py` (event study: forward returns, quantile tables),
`src/trend_episodes_matrices.py` (2-D matrices, matched control),
`src/trend_episodes_audit.py` (causality/correctness audit).

Data: `out/resumptions_<tf>.parquet` (raw ledger, all years, `is_year` flag),
`out/resumptions_<tf>_study.parquet` (+ forward-return columns, IS years only).

## Kalman / candle state
Canonical repo implementation, `kalman.indicator()` — unchanged, not reimplemented:
- `trend_up = short_kalman > long_kalman` (broad regime)
- `candle = +1` if `trend_up` and `short_kalman > short_kalman[2]` (green)
- `candle = -1` if `~trend_up` and `short_kalman < short_kalman[2]` (red)
- `candle = 0` otherwise (gray)

## Episode
A maximal run of bars with constant `trend_up`. `episode_id` increments on every
flip. Because `candle=+1` requires `trend_up=True` and `candle=-1` requires
`trend_up=False`, an "opposite" candle color can never occur inside one episode
by construction — only matching-color or gray.

## Resumption event
Within an episode: at least one matching-colour bar has occurred (`had_matched`),
then one or more gray bars (`in_gray`), then the **first** matching-colour bar
after that gap. Only that first bar is the event — later same-colour bars in the
same run are not additional events.

## Efficiency measures (all causal, close-to-close)
- `ER_episode` = |price_now − price_at_episode_start| / Σ|bar-to-bar Δclose| from
  episode start through now.
- `ER_activation` = same, anchored to the episode's first matching-colour bar
  instead of the broad regime flip.
- `ER_local_3` / `ER_local_6` = same, over the trailing 3 / 6 bars ending at the
  resumption bar (fixed short window, not anchored).

## Causality
All Kalman/ATR/episode/gray-interruption state is computed as a single causal
forward pass over the **full continuous price history** (all years present in
the parquet), because the Kalman filter and the episode/gray state machine need
continuous warm-up and history — exactly how ATR and every other regime feature
in this repo is computed. Only the final **event-level** tables are filtered to
`is_year ∈ IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]` before being
reported, bucketed, bootstrapped, or tested against anything. No OOS-year
statistic is computed, printed, or used to pick a threshold anywhere in this
study.

## Forward-return / event-study convention
Direction-adjusted bps return, native bar horizons (+1/+3/+6 bars, all
timeframes) and fixed-minute horizons (15/30/60/120min, sub-15m timeframes
only, per "omit horizons shorter than one completed bar"). MFE/MAE computed
from the bar's own high/low over the window from entry+1 to the horizon bar,
direction-adjusted, in bps.

## Session / clustering
Session-date and sub-session (Globex / NY-RTH) use the same Chicago
17:00-rollover and 08:30–15:00 NY-active convention used everywhere else in
this repo. Statistical CIs use episode-level block bootstrap (resample whole
episodes with replacement, not individual bars), since resumptions inside the
same episode/session are not independent observations.
