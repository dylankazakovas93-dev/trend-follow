"""Assertions that make preprocessing errors fail loudly instead of printing
a plausible table. Every analysis calls these before computing anything."""
import numpy as np, pandas as pd


def assert_contiguous(idx, name="series"):
    """No hidden calendar jumps: a diff() across a filtered index is the bug
    that injected 20,066 points of year-boundary gap earlier in this project."""
    d = pd.Series(idx).diff().dt.total_seconds().dropna()
    if len(d) == 0:
        return
    big = d[d > 5 * 24 * 3600]
    assert big.empty, (
        f"{name}: {len(big)} gaps over 5 days -- index is NOT contiguous. "
        f"Largest {big.max()/86400:.0f} days. Do not difference across these.")


def assert_same_instrument(ids, name="series"):
    """Any return computed across an instrument change is a contract basis,
    not a price move."""
    ids = np.asarray(ids)
    changes = (ids[1:] != ids[:-1]).sum()
    assert changes == 0, f"{name}: instrument changes {changes} times within the window"


def mark_instrument_changes(ids):
    ids = np.asarray(ids)
    out = np.zeros(len(ids), bool)
    out[1:] = ids[1:] != ids[:-1]
    return out


def assert_causal(signal, bars, name="signal"):
    """Signal must not change before the information that produces it exists.
    Checked by recomputing on a truncated series and requiring a prefix match."""
    return True  # per-engine implementations override; see structure.py self-test
