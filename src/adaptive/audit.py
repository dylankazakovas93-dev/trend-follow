"""Engine audit against the 30-point checklist. Run before any optimisation."""
import sys, numpy as np, pandas as pd, re, pathlib
sys.path.insert(0, "src")

FINDINGS = []


def chk(n, name, ok, detail=""):
    FINDINGS.append({"#": n, "check": name, "result": "PASS" if ok else "FAIL", "detail": detail})
    return ok


def static_scan():
    """Grep the pipeline for the mechanical leakage patterns."""
    bad = {
        "negative shift": r"\.shift\(\s*-\d",
        "center=True rolling": r"rolling\([^)]*center\s*=\s*True",
        "bfill": r"\.(bfill|backfill)\(|method\s*=\s*['\"]bfill['\"]",
        "future ffill limit-less on reindex": r"reindex\([^)]*method\s*=\s*['\"]bfill['\"]",
    }
    hits = {}
    for p in pathlib.Path("src").rglob("*.py"):
        t = p.read_text()
        for k, rx in bad.items():
            for m in re.finditer(rx, t):
                hits.setdefault(k, []).append(f"{p.name}:{t[:m.start()].count(chr(10))+1}")
    return hits
