# Kalman Trend Levels [BigBeluga] — independent reproduction

Faithful port of the Pine v5 indicator, run against the canonical NQ 1-second
dataset (`nq1sdata`), to settle what the indicator does and what it is worth.

## What the source actually says

    trend_up   = short_kalman > long_kalman          -> thick line colour AND the chart labels
    slope_up   = short_kalman > short_kalman[2]      -> thin line colour
    candle_col = trend_up and slope_up   -> green
                 not trend_up and slope_dn -> red
                 otherwise                 -> gray

The labelled flips on the chart come from `trend_up` alone. The candle colours
come from `trend_up AND` the 2-bar slope. These are two different rules.

## The filter

`error_meas = R*length` and process noise `Q/length` are both constant, so the
gain converges to a fixed value and each line is an EMA in steady state:

| length | steady-state gain | equivalent EMA |
|---|---|---|
| 50  | 0.061277 | 31.6 |
| 150 | 0.020861 | 94.9 |

`trend_up` is therefore a 32/95 EMA crossover. Nothing in the script looks
forward — it is fully causal and does not repaint.

## Layout

    src/build_bars.py       front-month 30m bars for a bounded window
    src/build_bars_long.py  streaming multi-year build
    src/kalman.py           the port
    src/repro_labels.py     reproduces the on-chart labels for verification
    src/backtest.py         both rules, trade lists and summaries
    src/monthly.py          month-by-month breakdown
    src/capture.py          trend-identification quality by swing size

Bars are `[start, end)` labelled at start, front month by daily volume,
non-adjusted splice (matching TradingView's default continuous contract).
