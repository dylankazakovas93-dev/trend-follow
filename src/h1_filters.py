"""60-minute structure with two additional gates:

  age : the structure must have been established and intact for X completed
        bars before we take it. Entry on the bar where age reaches X.
  ER  : Kaufman efficiency of the move over that establishment window --
        net displacement / summed absolute displacement. High ER = the trend
        got there cleanly rather than by grinding back and forth.

Position is held until the structure state changes or breaks. Flat across
contract changes. IN-SAMPLE YEARS ONLY.
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src")
from structure import structure_state, resample_from_30m
from backtest import positions, summarize
from validate import assert_contiguous, mark_instrument_changes

IS = [2010, 2011, 2015, 2018, 2020, 2022, 2024, 2026]

bars30 = pd.read_parquet("out/bars_30m_full.parquet").sort_index()
assert_contiguous(bars30.index, "30m bars")
h1 = resample_from_30m(bars30, 2)
close, high, low, idx = h1.close.values, h1.high.values, h1.low.values, h1.index
rolls = mark_instrument_changes(h1.instrument_id.values)
n = len(close)
print(f"1h bars {n:,}  {idx[0].date()} -> {idx[-1].date()}")


def kaufman_er(x, win):
    out = np.full(len(x), np.nan)
    d = np.abs(np.diff(x, prepend=x[0]))
    for i in range(win, len(x)):
        s = d[i-win+1:i+1].sum()
        out[i] = abs(x[i] - x[i-win]) / s if s > 0 else np.nan
    return out


def run_age(state):
    age = np.zeros(len(state), int)
    for i in range(1, len(state)):
        age[i] = age[i-1] + 1 if state[i] == state[i-1] else 0
    return age


def build_positions(state, age, er, X, er_min):
    """Enter when the structure is X bars old (and clean enough); hold to flip."""
    pos = np.zeros(n, int)
    cur = 0
    for i in range(n):
        if state[i] != state[i-1] if i else False:
            cur = 0
        if cur == 0 and state[i] != 0 and age[i] == X:
            if er_min is None or (not np.isnan(er[i]) and er[i] >= er_min):
                cur = state[i]
        if state[i] == 0 or (cur != 0 and state[i] != cur):
            cur = 0
        pos[i] = cur
    return pos


def ev(name, st, extra=None):
    st = np.asarray(st).copy()
    st[rolls] = 0
    tr = positions(st, close, idx)
    tr = tr[np.isin(tr.entry.dt.year, IS)]
    if len(tr) < 30:
        return None
    s = summarize(tr, name, 1.0)
    ch = np.where(st[1:] != st[:-1])[0] + 1
    ch = ch[np.isin(idx.year[ch], IS) & (st[ch] != 0)]
    w = l = 0
    for i in ch:
        e = close[i]; d = st[i]; j2 = min(i+1+750, n)
        h, lo = high[i+1:j2], low[i+1:j2]
        if len(h) == 0: continue
        u = np.argmax(h >= e+60) if (h >= e+60).any() else np.inf
        dn = np.argmax(lo <= e-60) if (lo <= e-60).any() else np.inf
        if u == np.inf and dn == np.inf: continue
        fu = u < dn
        w += (d > 0) == fu; l += (d > 0) != fu
    s["±60pt"] = round(100*w/(w+l), 1) if w+l else np.nan
    if extra: s.update(extra)
    return s


if __name__ == "__main__":
    for k in (2, 3):
        state, inval, a = structure_state(high, low, close, k=k, tol=0.2)
        age = run_age(state)
        rows = []
        base = ev("no gate", state, {"k": k, "age": 0, "ER": "-"})
        if base: rows.append(base)
        for X in (2, 4, 6, 10, 16):
            er = kaufman_er(close, X)
            for er_min in (None, 0.3, 0.5):
                p = build_positions(state, age, er, X, er_min)
                r = ev("gated", p, {"k": k, "age": X, "ER": er_min if er_min else "-"})
                if r: rows.append(r)
        d = pd.DataFrame(rows)[["k","age","ER","trades","win%","gross_pts","net_pts","PF","±60pt"]]
        print(f"\n===== 1h structure, pivot k={k}, tol=0.2, in-sample years =====")
        print(d.to_string(index=False))
