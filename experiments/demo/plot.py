"""Regenerate the headline figure from the result files alone.

    uv run python experiments/demo/plot.py [--tag full]
        -> results/<tag>/headline.png and headline.svg

Four panels (see README.md for what each claims): (1) accuracy vs round: FedAvg, local-only,
centralised; (2) accuracy vs cumulative bytes sent: FedAvg vs gossip on three graphs;
(3) final accuracy vs number of Byzantine nodes; (4) final accuracy vs local steps per round K
at a fixed compute budget. Lines are medians over seeds, bands the min-max over seeds.

Colour encodes the system, line style the variant: FedAvg (server) is blue in every panel;
gossip (no server) is one aqua hue, darker for denser graphs; in panel 3 a dashed line is the
robust variant of the solid line of the same colour. Needs matplotlib (``uv sync --extra dev``).
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import (BYZ_FAMILIES, HERE, byz_arm, curve, final, load, outer_eval, seeds_of)

BLUE, ORANGE, RED, GREEN = "#257de0", "#f47230", "#ec4647", "#008a17"
AQUA = {"gossip_ring": "#3fbf9f", "gossip_rr": "#00987a", "gossip_complete": "#00705a"}  # ordinal: sparse -> dense
GRAY, TEXT, TEXT2, GRID = "#666666", "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8, "svg.fonttype": "none", "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "lines.dash_capstyle": "round",
})


def band(ax, x, vals, color, label, ls="-", marker=None, end_label=None, zorder=2):
    med = np.median(vals, axis=0)
    ax.fill_between(x, vals.min(axis=0), vals.max(axis=0), color=color, alpha=0.15, lw=0, zorder=zorder - 1)
    ax.plot(x, med, color=color, ls=ls, label=label, zorder=zorder, marker=marker, ms=5,
            markeredgecolor="white", markeredgewidth=1.2)
    if end_label:
        ax.annotate(end_label, (x[-1], med[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=TEXT)
    return med


def panel_federate(ax, runs):
    x, v = curve(runs, "fedavg")
    xc, vc = curve(runs, "central")
    xl, vl = curve(runs, "local")
    _, vw = curve(runs, "local", "acc_min")
    band(ax, xc, vc, GRAY, "centralised (all data pooled)", ls="--")
    band(ax, x, v, BLUE, "FedAvg (star)")
    band(ax, xl, vl, ORANGE, "local only, mean client")
    band(ax, xl, vw, ORANGE, "local only, worst client", ls=":")
    K = runs["fedavg"][seeds_of(runs)[0]]["config"]["local_steps"]
    ax.set(xlabel=f"round ({K} local steps per client; centralised: same total steps)",
           ylabel="pooled held-out accuracy", title="1  Why federate", ylim=(0, None))
    ax.legend(loc="lower right")


def panel_no_server(ax, runs):
    band(ax, *curve(runs, "fedavg", x="bytes_sent_cum"), BLUE, "FedAvg (star, server)")
    names = {"gossip_complete": "gossip: complete", "gossip_rr": "gossip: random 4-regular", "gossip_ring": "gossip: ring"}
    for arm in ("gossip_complete", "gossip_rr", "gossip_ring"):
        if arm in runs:
            x, v = curve(runs, arm, x="bytes_sent_cum")
            band(ax, x, v, AQUA[arm], names[arm])
    ax.set_xscale("log")
    ax.set(xlabel="total bytes sent by all nodes (msgpack payload)", ylabel="pooled held-out accuracy",
           title="2  No server: gossip", ylim=(0, None))
    ax.legend(loc="upper left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_bytes))


def _bytes(v, _):
    for unit, s in ((1e9, "GB"), (1e6, "MB"), (1e3, "kB")):
        if v >= unit:
            return f"{v / unit:g} {s}"
    return f"{v:g} B"


def panel_robust(ax, runs):
    fs = sorted({int(k.rsplit("_f", 1)[1]) for k in runs if k.startswith("byz_")} | {0})
    style = {"mean": (BLUE, "-", "o", "FedAvg, mean"), "trimmed": (BLUE, "--", "s", "FedAvg, trimmed mean"),
             "gossip": (AQUA["gossip_complete"], "-", "o", "gossip (complete graph)"),
             "clipped": (AQUA["gossip_complete"], "--", "s", "ClippedGossip (complete graph)")}
    atk = None
    for fam in BYZ_FAMILIES:
        have = [f for f in fs if byz_arm(fam, f) in runs]
        if not have:
            continue
        seeds = sorted(set.intersection(*(set(runs[byz_arm(fam, f)]) for f in have)))
        vals = np.array([[final(runs, byz_arm(fam, f))[s] for f in have] for s in seeds])
        c, ls, m, lab = style[fam]
        band(ax, np.array(have, float), vals, c, lab, ls=ls, marker=m)
        for f in have:
            a = runs[byz_arm(fam, f)][seeds[0]]["config"]["attack"]
            if a["name"] != "none":
                atk = a
    n = runs["fedavg"][seeds_of(runs)[0]]["n_data_nodes"]
    what = "attack"
    if atk and atk["name"] == "sign_flip":
        what = f"sign flip x{atk['kwargs'].get('scale', 1):g} (sends -{atk['kwargs'].get('scale', 1):g} x update)"
    elif atk:
        what = f"{atk['name']} {atk['kwargs']}"
    ax.set(xlabel=f"Byzantine nodes (of {n}), attack: {what}", ylabel="final accuracy (honest nodes)",
           title="3  Robustness", ylim=(0, None), xticks=fs)
    if "byz_clipped_f0" not in runs:
        ax.text(0.98, 0.3, "ClippedGossip: not yet run", transform=ax.transAxes, ha="right", fontsize=8, color=TEXT2)
    ax.legend(loc="center right")


def panel_outer(ax, runs):
    ev = outer_eval(runs)
    style = {"fedavg": (BLUE, "o", "FedAvg"), "diloco": (RED, "s", "DiLoCo (outer Nesterov)"),
             "fedadam": (GREEN, "^", "FedAdam")}
    T, lo, hi = None, 1.0, 0.0
    for arm, (c, m, lab) in style.items():
        ks = sorted(k for a, k in ev if a == arm)
        if not ks:
            continue
        seeds = sorted(set.intersection(*(set(ev[(arm, k)]["acc"]) for k in ks)))
        vals = np.array([[ev[(arm, k)]["acc"][s] for k in ks] for s in seeds])
        band(ax, np.array(ks, float), vals, c, lab, marker=m)
        T, lo, hi = ks, min(lo, vals.min()), max(hi, vals.max())
    cfg = runs["fedavg"][seeds_of(runs)[0]]["config"]
    budget = cfg["local_steps"] * cfg["n_rounds"]
    ax.set_xscale("log")
    if T:
        ax.set_xticks(T, [str(k) for k in T])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    # zoomed: the arms differ by 1-3 points; the y-axis does not start at 0 (stated in the label)
    ax.set(xlabel=f"local steps per round K (fixed budget: {budget} steps per client)",
           ylabel="final accuracy (axis zoomed)", title="4  Infrequent communication",
           ylim=(np.floor((lo - 0.02) * 50) / 50, np.ceil((hi + 0.01) * 50) / 50) if hi > lo else (0, None))
    ax.legend(loc="lower left")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", default="full")
    args = p.parse_args()
    runs = load(args.tag)
    seeds = seeds_of(runs)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    panel_federate(axes[0, 0], runs)
    panel_no_server(axes[0, 1], runs)
    panel_robust(axes[1, 0], runs)
    panel_outer(axes[1, 1], runs)
    cfg = runs["fedavg"][seeds[0]]["config"]
    r0 = runs["fedavg"][seeds[0]]
    fig.suptitle(f"parley on FEMNIST: {r0['n_data_nodes']} nodes, {cfg['data']['max_writers']} writers, "
                 f"CNN, in-process simulator", fontsize=11, color=TEXT)
    fig.text(0.5, -0.01, f"Lines: median over {len(seeds)} seeds; bands: min-max over seeds. "
             "Accuracy on the pooled held-out split of all writers. Numbers: SUMMARY.md.",
             ha="center", fontsize=8, color=TEXT2)
    out = HERE / "results" / args.tag
    for ext in ("png", "svg"):
        fig.savefig(out / f"headline.{ext}", dpi=200, bbox_inches="tight")
    print(f"wrote {out / 'headline.png'} and .svg")


if __name__ == "__main__":
    main()
