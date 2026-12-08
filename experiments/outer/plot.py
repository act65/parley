"""Figure and summary table from results/eval_*.json (and async-*.json if present).

    python experiments/outer/plot.py      (needs matplotlib: uv run --with matplotlib ...)

Writes results/outer_femnist.png and results/SUMMARY.md: final pooled accuracy, median and
[min, max] over seeds, and per-seed paired differences against FedAvg at the same K.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ARMS = ("fedavg", "diloco", "fedadam")
LABEL = {"fedavg": "FedAvg (outer SGD)", "diloco": "DiLoCo (outer Nesterov)", "fedadam": "FedAdam"}
COLOR = {"fedavg": "#257de0", "diloco": "#f47230", "fedadam": "#00b894"}  # dataviz categorical 1-3


def load(prefix: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(RESULTS.glob(f"{prefix}_*.json"))]


def tuning_table() -> str:
    tune = load("tune")
    by = defaultdict(dict)
    for r in tune:
        by[(r["arm"], r["K"])][r["lr"]] = r["rows"][-1]["accuracy"]
    lines = ["", "## Tuning (seed 100): final pooled accuracy per outer lr", "",
             "| arm | K | lr: accuracy |", "|---|---|---|"]
    for (arm, K), d in sorted(by.items()):
        lines.append(f"| {arm} | {K} | " + ", ".join(f"{lr:g}: {a:.3f}" for lr, a in sorted(d.items())) + " |")
    return "\n".join(lines)


def summary(runs: list[dict]) -> str:
    by = defaultdict(dict)
    for r in runs:
        by[(r["arm"], r["K"])][r["seed"]] = r
    Ks = sorted({k for _, k in by})
    lines = ["# Outer optimisers on FEMNIST: final pooled held-out accuracy", "",
             f"Total local steps per client: {runs[0]['total_steps']}. Seeds: "
             f"{sorted({r['seed'] for r in runs})} (same for every arm). Median [min, max] over seeds.", "",
             "| K (local steps / round) | rounds | arm | tuned outer lr | accuracy | paired diff vs FedAvg per seed | wins / ties / losses |",
             "|---|---|---|---|---|---|---|"]
    for K in Ks:
        base = by.get(("fedavg", K), {})
        for arm in ARMS:
            cell = by.get((arm, K))
            if not cell:
                continue
            seeds = sorted(cell)
            acc = np.array([cell[s]["rows"][-1]["accuracy"] for s in seeds])
            rounds = cell[seeds[0]]["config"]["n_rounds"]
            row = f"| {K} | {rounds} | {arm} | {cell[seeds[0]]['lr']:g} | {np.median(acc):.3f} [{acc.min():.3f}, {acc.max():.3f}] |"
            if arm == "fedavg" or not base:
                row += " - | - |"
            else:
                d = np.array([cell[s]["rows"][-1]["accuracy"] - base[s]["rows"][-1]["accuracy"] for s in seeds])
                w, t = int((d > 0.005).sum()), int((np.abs(d) <= 0.005).sum())
                row += f" {', '.join(f'{x:+.3f}' for x in d)} | {w} / {t} / {len(d) - w - t} |"
            lines.append(row)
    lines += ["", "A difference within +-0.005 counts as a tie."]
    return "\n".join(lines)


def async_summary(runs: list[dict]) -> str:
    if not runs:
        return ""
    by = defaultdict(dict)
    for r in runs:
        by[r["staleness"]][r["seed"]] = r["rows"][-1]["accuracy"]
    seeds = sorted(by["constant"])
    lines = ["", "## Asynchronous delivery (K = 10, max_delay 3, FedAvg)", "",
             "| staleness weighting | accuracy, median [min, max] | per seed |", "|---|---|---|"]
    for st in ("constant", "polynomial"):
        a = np.array([by[st][s] for s in seeds])
        lines.append(f"| {st} | {np.median(a):.3f} [{a.min():.3f}, {a.max():.3f}] | {', '.join(f'{x:.3f}' for x in a)} |")
    d = [by["polynomial"][s] - by["constant"][s] for s in seeds]
    lines.append(f"\nPaired difference polynomial - constant per seed: {', '.join(f'{x:+.3f}' for x in d)}")
    return "\n".join(lines)


def figure(runs: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Ks = sorted({r["K"] for r in runs})
    fig, axes = plt.subplots(2, len(Ks), figsize=(4.2 * len(Ks), 7), sharey=True, squeeze=False)
    for j, K in enumerate(Ks):
        for arm in ARMS:
            rs = [r for r in runs if r["arm"] == arm and r["K"] == K]
            if not rs:
                continue
            x_round = np.array([row["round"] + 1 for row in rs[0]["rows"]])
            acc = np.array([[row["accuracy"] for row in r["rows"]] for r in rs])
            med = np.median(acc, axis=0)
            for i, x in enumerate((x_round, x_round * K)):
                ax = axes[i, j]
                ax.fill_between(x, acc.min(0), acc.max(0), color=COLOR[arm], alpha=0.15, linewidth=0)
                ax.plot(x, med, color=COLOR[arm], lw=2, marker="o", ms=4,
                        label=f"{LABEL[arm]} (lr {rs[0]['lr']:g})")
        axes[0, j].set_title(f"K = {K} local steps per round")
        axes[0, j].set_xlabel("communication rounds")
        axes[1, j].set_xlabel("total local steps per client")
        axes[0, j].legend(fontsize=8, frameon=False, loc="upper left")
    for i in range(2):
        axes[i, 0].set_ylabel("pooled held-out accuracy")
        for ax in axes[i]:
            ax.grid(alpha=0.25, lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
    n = len({r["seed"] for r in runs})
    fig.suptitle(f"FEMNIST, 3 clients, star. Median over {n} seeds; band = min-max", fontsize=11)
    fig.tight_layout()
    fig.savefig(RESULTS / "outer_femnist.png", dpi=130)


def main() -> None:
    import sys

    sys.path.insert(0, str(HERE))
    from run import best_lrs

    best = best_lrs()
    runs = [r for r in load("eval") if r["lr"] == best[(r["arm"], r["K"])]]
    if not runs:
        raise SystemExit("no results/eval_*.json; run run.py first")
    text = summary(runs) + async_summary(load("async-constant") + load("async-polynomial")) + "\n" + tuning_table()
    (RESULTS / "SUMMARY.md").write_text(text + "\n")
    print(text)
    figure(runs)


if __name__ == "__main__":
    main()
