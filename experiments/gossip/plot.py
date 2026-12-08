"""Figure and summary table for ``run.py`` results.

    python experiments/gossip/plot.py [--tag small]
        -> results/<tag>/gossip_femnist.png, results/<tag>/SUMMARY.md

Panels: pooled held-out accuracy (mean over nodes) vs round; consensus distance vs round (log);
bytes sent per round. Lines are the median over seeds, bands the min-max over seeds. The table
gives final-round numbers as median [min, max] over seeds, plus the per-seed paired difference
to star FedAvg. Needs matplotlib (``uv run --with matplotlib python experiments/gossip/plot.py``).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ORDER = ["star", "complete", "rr", "ring", "none"]
LABEL = {"star": "star FedAvg", "complete": "gossip: complete", "rr": "gossip: random-regular",
         "ring": "gossip: ring", "none": "no communication"}
COLOR = {"star": "#257de0", "complete": "#f47230", "rr": "#00b894", "ring": "#f2a600", "none": "#666666"}


def load(tag: str) -> dict[str, list[dict]]:
    runs: dict[str, list[dict]] = defaultdict(list)
    for f in sorted((HERE / "results" / tag).glob("*_seed*.json")):
        r = json.loads(f.read_text())
        runs[r["arm"]].append(r)
    return {a: sorted(runs[a], key=lambda r: r["seed"]) for a in ORDER if a in runs}


def series(runs: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    rounds = np.array([row["round"] for row in runs[0]["rows"]])
    vals = np.array([[row[key] for row in r["rows"]] for r in runs])
    return rounds, vals


def fmt(v: np.ndarray, f: str = "{:.3f}") -> str:
    return f"{f.format(np.median(v))} [{f.format(v.min())}, {f.format(v.max())}]"


def summary(runs: dict[str, list[dict]], tag: str) -> str:
    any_run = next(iter(runs.values()))[0]
    a = any_run["args"]
    star = {r["seed"]: r["rows"][-1]["acc_mean"] for r in runs.get("star", [])}
    lines = [
        f"# Gossip vs star FedAvg on FEMNIST ({tag})",
        "",
        f"n = {a['n_nodes']} data nodes, {a['writers']} writers, {a['rounds']} rounds x {a['local_steps']} local "
        f"SGD steps (lr {a['lr']}, batch {a['batch_size']}), CNN width {a['width']}, random-regular degree "
        f"{a['degree']}; seeds {sorted({r['seed'] for rs in runs.values() for r in rs})}. "
        f"Pooled held-out set: {any_run['n_pooled_test']} images. Message: {any_run['message_bytes']} bytes.",
        "",
        "Final round; median [min, max] over seeds. Accuracy = mean over nodes of each node's accuracy on the "
        "pooled held-out set; 'worst node' = min over nodes. Delta vs star is paired by seed.",
        "",
        "| arm | pooled acc | worst node acc | acc - star (paired) | consensus distance | msgs/round | MB/round | wall s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for arm, rs in runs.items():
        last = [r["rows"][-1] for r in rs]
        acc = np.array([x["acc_mean"] for x in last])
        worst = np.array([x["acc_min"] for x in last])
        cons = np.array([x["consensus"] for x in last])
        delta = np.array([r["rows"][-1]["acc_mean"] - star[r["seed"]] for r in rs if r["seed"] in star])
        msgs = f"{last[0]['messages_sent']} sent / {last[0]['messages_delivered']} delivered"
        mb = last[0]["bytes_sent"] / 1e6
        wall = np.array([r["wall_s"] for r in rs])
        lines.append(f"| {LABEL[arm]} | {fmt(acc)} | {fmt(worst)} | {fmt(delta, '{:+.3f}') if len(delta) else '-'} "
                     f"| {fmt(cons, '{:.3g}')} | {msgs} | {mb:.2f} | {np.median(wall):.0f} |")
    prov = any_run["provenance"]
    lines += ["", f"Provenance: commit {prov.get('commit')} ({prov.get('commit_source', 'git')}), dirty={prov.get('dirty')}, host {prov.get('host')}, "
              f"{prov.get('utc')}."]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="small")
    args = p.parse_args()
    runs = load(args.tag)
    if not runs:
        raise SystemExit(f"no results in {HERE / 'results' / args.tag}")
    out = HERE / "results" / args.tag
    (out / "SUMMARY.md").write_text(summary(runs, args.tag))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), constrained_layout=True)
    for arm, rs in runs.items():
        kw = {"color": COLOR[arm], "lw": 2, "label": LABEL[arm], "ls": "--" if arm == "none" else "-"}
        x, acc = series(rs, "acc_mean")
        axes[0].plot(x, np.median(acc, 0), **kw)
        axes[0].fill_between(x, acc.min(0), acc.max(0), color=COLOR[arm], alpha=0.15, lw=0)
        x, cons = series(rs, "consensus")
        if arm != "star":  # star clients adopt the server model: consensus distance is 0 after each round
            axes[1].plot(x, np.median(cons, 0), **kw)
            axes[1].fill_between(x, cons.min(0), cons.max(0), color=COLOR[arm], alpha=0.15, lw=0)
    names = list(runs)
    sent = [runs[a][0]["rows"][-1]["bytes_sent"] / 1e6 for a in names]
    deliv = [runs[a][0]["rows"][-1]["bytes_delivered"] / 1e6 for a in names]
    y = np.arange(len(names))
    axes[2].barh(y, sent, color=[COLOR[a] for a in names], height=0.6, edgecolor="white", linewidth=2)
    for yi, s, d in zip(y, sent, deliv):
        axes[2].text(s, yi, f" {s:.1f} MB" + ("" if d == s else f" ({d:.1f} delivered)"), va="center", fontsize=9)
    axes[2].set_yticks(y, [LABEL[a] for a in names])
    axes[2].invert_yaxis()
    axes[2].set_xlabel("MB sent per round")
    axes[2].set_xlim(0, max(sent) * 1.45)
    axes[0].set(xlabel="round", ylabel="pooled held-out accuracy (mean over nodes)")
    axes[1].set(xlabel="round", ylabel="consensus distance (1/n) sum ||x_i - xbar||^2", yscale="log")
    axes[0].legend(frameon=False, fontsize=9)
    from matplotlib.ticker import MaxNLocator

    for ax in axes[:2]:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    n_seeds = len(next(iter(runs.values())))
    fig.suptitle(f"FEMNIST, {runs[names[0]][0]['args']['n_nodes']} nodes: median and min-max over {n_seeds} seeds",
                 fontsize=11)
    fig.savefig(out / "gossip_femnist.png", dpi=130)
    print((out / "SUMMARY.md").read_text())


if __name__ == "__main__":
    main()
