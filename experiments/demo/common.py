"""Shared by plot.py and summarise.py: load ``results/<tag>/*.json`` and assemble each panel's data.
Nothing here runs a simulation; everything is read from the result files."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TUNE_SEED = 100

# panel 3: (family, f) -> arm name. f = 0 of FedAvg-mean and plain gossip are the panel-1/2 runs.
BYZ_FAMILIES = ("mean", "trimmed", "gossip", "clipped")


def byz_arm(family: str, f: int) -> str:
    if f == 0 and family == "mean":
        return "fedavg"
    if f == 0 and family == "gossip":
        return "gossip_complete"
    return f"byz_{family}_f{f}"


def load(tag: str) -> dict[str, dict[int, dict]]:
    """runs[arm][seed] = result dict, eval seeds only (the tuning seed is under ``tune``)."""
    runs: dict[str, dict[int, dict]] = defaultdict(dict)
    files = sorted((HERE / "results" / tag).glob("*__s*.json"))
    if not files:
        raise SystemExit(f"no results in {HERE / 'results' / tag}; run run.py --scale {tag} first")
    for f in files:
        r = json.loads(f.read_text())
        key = "tune:" + r["arm"] if r["seed"] == TUNE_SEED else r["arm"]
        runs[key][r["seed"]] = r
    return dict(runs)


def seeds_of(runs: dict) -> list[int]:
    return sorted(runs["fedavg"]) if "fedavg" in runs else []


def curve(runs: dict, arm: str, y: str = "acc_mean", x: str = "round"):
    """(x, values[seed, point]) for an arm; x taken from the first seed (identical across seeds)."""
    rs = [runs[arm][s] for s in sorted(runs[arm])]
    xs = np.array([row[x] for row in rs[0]["rows"]], dtype=float)
    vals = np.array([[row[y] for row in r["rows"]] for r in rs], dtype=float)
    return xs, vals


def final(runs: dict, arm: str, y: str = "acc_mean") -> dict[int, float]:
    return {s: r["rows"][-1][y] for s, r in sorted(runs.get(arm, {}).items())}


def finite(runs: dict, arm: str) -> dict[int, bool]:
    return {s: bool(r["rows"][-1]["finite"]) for s, r in sorted(runs.get(arm, {}).items())}


def outer_eval(runs: dict) -> dict[tuple[str, int], dict]:
    """(family, K) -> {"lr": chosen lr, "acc": {seed: final acc}} from the panel-4 eval runs."""
    out: dict[tuple[str, int], dict] = {}
    for arm, by_seed in runs.items():
        if not arm.startswith("outer_"):
            continue
        for s, r in by_seed.items():
            m = r["meta"]
            e = out.setdefault((m["family"], m["K"]), {"lr": m["lr"], "acc": {}})
            if e["lr"] != m["lr"]:
                raise ValueError(f"two eval lrs for {m['family']} K={m['K']}: {e['lr']} and {m['lr']}")
            e["acc"][s] = r["rows"][-1]["acc_mean"]
    return out


def outer_tuning(runs: dict) -> dict[tuple[str, int], dict[float, float]]:
    """(family, K) -> {lr: final acc on the tuning seed}."""
    out: dict[tuple[str, int], dict[float, float]] = defaultdict(dict)
    for arm, by_seed in runs.items():
        if arm.startswith("tune:outer_"):
            r = by_seed[TUNE_SEED]
            out[(r["meta"]["family"], r["meta"]["K"])][r["meta"]["lr"]] = r["rows"][-1]["acc_mean"]
    return dict(out)


def med_range(v) -> tuple[float, float, float]:
    v = np.asarray(list(v.values()) if isinstance(v, dict) else v, dtype=float)
    return float(np.median(v)), float(v.min()), float(v.max())


def fmt(v, digits: int = 3) -> str:
    if v is None or (isinstance(v, dict) and not v):
        return "-"
    m, lo, hi = med_range(v)
    return f"{m:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def paired(a: dict[int, float], b: dict[int, float]) -> dict[int, float]:
    """a - b per shared seed."""
    return {s: a[s] - b[s] for s in sorted(set(a) & set(b))}


TIE = 0.01
"""A paired difference with |d| < TIE (1 accuracy point) counts as a tie for that seed."""


def verdict(d: dict[int, float]) -> str:
    """wins/ties/losses over seeds and a one-word reading: better / worse / tie only if every seed
    agrees, else mixed."""
    v = np.array(list(d.values()))
    w, l = int((v >= TIE).sum()), int((v <= -TIE).sum())
    t = len(v) - w - l
    word = "better" if w == len(v) else "worse" if l == len(v) else "tie" if t == len(v) else "mixed"
    return f"{w}/{t}/{l} ({word})"
