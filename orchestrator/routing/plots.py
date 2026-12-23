"""Generate publication figures directly from the exported analysis tables."""

import csv
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "si252-mpl"))
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
import numpy as np


ACTIONS = ("STOP0", "DL", "DH", "A", "B", "V")
ACTION_COLORS = ("#d8d9dd", "#4b97cb", "#694ca1", "#278a76", "#d9944c", "#ba5067")
PALETTE = ("#237e70", "#2967a2", "#946530", "#aa4663", "#7350a2", "#576474")
ACTION_LABELS = ("Stop", "Basic D", "Reliable D", "Expert A", "Expert B", "Verify")
POINTS = ("default", "h010", "M2", "g1", "p08", "price010")
POINT_LABELS = ("Default", "h = 0.10", "M = 2", "g = 1", "p = 0.8", "Comm. price = 0.10")


def read(root, name):
    path = root / "tables" / f"{name}.csv"
    if not path.exists():
        return []
    with path.open() as source:
        return list(csv.DictReader(source))


def grid(ax, rows, x, y, value, **style):
    xs = sorted({float(row[x]) for row in rows})
    ys = sorted({float(row[y]) for row in rows})
    lookup = {(float(row[x]), float(row[y])): value(row) for row in rows}
    z = np.array([[lookup[a, b] for a in xs] for b in ys], dtype=float)
    return ax.pcolormesh(xs, ys, np.ma.masked_invalid(z), shading="nearest", **style)


def num(row, field):
    return float(row[field]) if row.get(field) else np.nan


def feasibility(fig, rows):
    total = len(rows)
    feasible = sum(row["large_feasible"] == "True" for row in rows)
    ties = sum(row["outcome"] == "tie" for row in rows)
    fig.text(.5, .015, f"Large model feasible at {feasible:,}/{total:,} cells shown  •  "
            f"{ties:,} exact DP accuracy ties at the displayed large-model strength",
            ha="center", fontsize=8, color="#48546a")


def finish(root, name, fig, rows):
    fig.get_layout_engine().set(rect=(0, .055, 1, .94))
    feasibility(fig, rows)
    target = root / "figures"
    target.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        metadata = {"CreationDate": None} if fmt == "pdf" else None
        fig.savefig(target / f"{name}.{fmt}", dpi=200, bbox_inches="tight", pad_inches=.15, metadata=metadata)
    plt.close(fig)


def actions(ax, rows, x, y):
    grid(ax, rows, x, y, lambda row: ACTIONS.index(row["dp_first"]),
         cmap=ListedColormap(ACTION_COLORS), vmin=-.5, vmax=len(ACTIONS)-.5)


def action_legend(fig, rows):
    present = {row["dp_first"] for row in rows}
    handles = [
        Line2D([], [], marker="s", color=color, linestyle="none", markersize=8, label=label)
        for action, color, label in zip(ACTIONS, ACTION_COLORS, ACTION_LABELS) if action in present
    ]
    return handles


def e0(root, rows):
    fig, ax = plt.subplots(figsize=(7.8, 4.7), layout="constrained")
    actions(ax, rows, "eta", "kappa")
    eta = np.linspace(0, .5, 201)
    boundary, = ax.plot(eta, .20-.40*eta, color="#172138", lw=1.8, label="Routing payoff tie")
    reference = ax.axvline(.125, color="#172138", lw=1.4, ls="--", label="Routing accuracy = 90%")
    ax.set(xlim=(0, .5), ylim=(0, .22), xlabel="Diagnostic channel flip rate η",
           ylabel="Communication price κ", title="E0  Optimal first action in the two-call model")
    ax.legend(handles=action_legend(fig, rows)+[boundary, reference], loc="upper right", fontsize=8)
    finish(root, "E0_decision_boundary", fig, rows)


def e1(root, rows):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.3), sharex=True, sharey=True, layout="constrained")
    for ax, variant, title in zip(axes, ("two", "four", "verify"),
                                   ("Two calls", "Four calls", "Four calls with verification")):
        for color, prior in zip(PALETTE, sorted({num(row, "p") for row in rows})):
            subset = sorted((row for row in rows if row["variant"] == variant and num(row, "p") == prior),
                            key=lambda row: num(row, "q"))
            ax.plot([num(row, "q") for row in subset],
                    [100*(num(row, "dp_accuracy")-num(row, "fixed_early_accuracy")) for row in subset],
                    color=color, lw=2, label=f"p = {prior:g}")
        ax.axhline(0, color="#b0b6c2", lw=1)
        ax.set(xlabel="Received diagnostic accuracy q", title=title)
    axes[0].set_ylabel("DP minus fixed order (pp)")
    axes[-1].legend(loc="upper left", fontsize=8)
    fig.suptitle("E1  Adaptation gains under prior imbalance")
    finish(root, "E1_prior_and_verification", fig, rows)


def budget_ticks(ax):
    ax.set(xticks=range(2, 7), yticks=range(1, 7), xlabel="Compute cap C", ylabel="Communication cap M")


def outcome_grid(ax, rows):
    status = ("large_infeasible", "large_win", "tie", "network_win")
    palette = ("#d1d5dc", "#c77a61", "#f0d37c", "#60a590")
    grid(ax, rows, "C", "M", lambda row: status.index(row["outcome"]),
         cmap=ListedColormap(palette), vmin=-.5, vmax=3.5)
    budget_ticks(ax)
    return [
        Line2D([], [], marker="s", color=color, linestyle="none", markersize=8, label=label)
        for color, label in zip(palette, ("L infeasible", "L wins", "Tie", "Network wins"))
    ]


def e2(root, rows):
    default = [row for row in rows if num(row, "A_L") == .9]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    for ax, field, name in zip(axes.flat[:3], ("dp_accuracy", "dp_compute", "dp_communication"),
                               ("Achievable accuracy", "Mean compute", "Mean communication")):
        image = grid(ax, default, "C", "M", lambda row: num(row, field), cmap="viridis")
        fig.colorbar(image, ax=ax, shrink=.86)
        budget_ticks(ax)
        for row in default:
            value = num(row, field)
            label = f"{value:.1%}" if field == "dp_accuracy" else f"{value:.2f}"
            ax.text(num(row, "C"), num(row, "M"), label, ha="center", va="center", fontsize=7,
                    color="white" if image.norm(value) < .62 else "#18212d")
        ax.set_title(name)
    handles = outcome_grid(axes[1, 1], default)
    axes[1, 1].set_title("Accuracy outcome at Aₗ = 0.90")
    axes[1, 1].legend(handles=handles, loc="lower left", ncols=2, fontsize=7)
    fig.suptitle("E2  Comparison under common hard budgets")
    finish(root, "E2_budget_resources", fig, default)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    palette = ("#d1d5dc", "#c77a61", "#f0d37c", "#60a590")
    status = ("large_infeasible", "large_win", "tie", "network_win")
    add_order = sorted({(num(row, "C"), num(row, "M")) for row in rows})
    sweep = [dict(row, budget=add_order.index((num(row, "C"), num(row, "M")))) for row in rows]
    grid(ax, sweep, "budget", "A_L", lambda row: status.index(row["outcome"]),
         cmap=ListedColormap(palette), vmin=-.5, vmax=3.5)
    ax.set(xticks=range(len(add_order)),
           xticklabels=[f"{c:g},{m:g}" for c, m in add_order],
           xlabel="Compute and communication caps (C,M)", ylabel="Large model accuracy",
           title="E2  Large-model sweep and network break-even accuracy")
    ax.tick_params(axis="x", labelrotation=70)
    ax.legend(handles=handles, loc="upper left", ncols=4, fontsize=8)
    finish(root, "E2_large_model_sweep", fig, rows)


def e3(root, rows, corr):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.4), layout="constrained")
    field_specs = (
        ([row for row in rows if row["M"] == "3"], "dp_accuracy", "Network minus L at M = 3"),
        ([row for row in rows if row["M"] == "5"], "dp_accuracy", "Network minus L at M = 5"),
        ([row for row in rows if row["M"] == "5"], "upper", "Information upper bound minus L"),
    )
    for ax, (subset, field, title) in zip(axes.flat, field_specs):
        image = grid(ax, subset, "h", "g", lambda row: 100*(num(row, field)-.9),
                     cmap="RdBu", norm=TwoSlopeNorm(vmin=-15, vcenter=0, vmax=6))
        fig.colorbar(image, ax=ax, label="pp", shrink=.85)
        for row in subset:
            if abs(num(row, field)-.9) <= 1e-12:
                ax.scatter(num(row, "h"), num(row, "g"), marker="x", s=24, color="black")
        ax.set_title(title)
    image = grid(axes[1, 1], corr, "h", "g", lambda row: num(row, "empirical_pooled"),
                 cmap="PuOr", norm=TwoSlopeNorm(vmin=-.5, vcenter=0, vmax=1))
    fig.colorbar(image, ax=axes[1, 1], shrink=.85)
    axes[1, 1].set_title("Pooled empirical error correlation")
    for ax in axes.flat:
        ax.set(xlabel="Expert specialization h", ylabel="Shared-error strength g")
    fig.suptitle("E3  Complementarity, information ceiling, and shared errors")
    finish(root, "E3_complementarity", fig, rows)


def e4(root, rows):
    complete = [row for row in rows if row["variant"] == "full"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    for axrow, m in zip(axes, ("3", "5")):
        subset = [row for row in complete if row["M"] == m]
        actions(axrow[0], subset, "price", "eta")
        axrow[0].set_title(f"First action | M = {m}")
        axrow[0].legend(handles=action_legend(fig, subset), loc="upper right", fontsize=7)
        for ax, field, label in zip(axrow[1:], ("stop_after_expert", "verify_after_expert"),
                                    ("Stop after expert", "Verify after expert")):
            image = grid(ax, subset, "price", "eta", lambda row: num(row, field),
                         cmap="magma", vmin=0, vmax=1)
            fig.colorbar(image, ax=ax, shrink=.8)
            ax.set_title(f"{label} | M = {m}")
        for ax in axrow:
            ax.set(xlabel="Communication price", ylabel="Basic channel flip rate")
    fig.suptitle("E4  Communication pricing and decisions after expert responses")
    finish(root, "E4_first_action_and_continuation", fig, complete)

    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), layout="constrained")
    base = {(r["M"], r["eta"], r["price"]): num(r, "dp_utility") for r in complete}
    for axrow, m in zip(axes, ("3", "5")):
        for ax, variant, label in zip(axrow, ("no_high", "no_d", "no_v"),
                                       ("Remove reliable D", "Remove all D", "Remove V")):
            subset = [r for r in rows if r["M"] == m and r["variant"] == variant]
            image = grid(ax, subset, "price", "eta",
                         lambda r: 100*(base[r["M"], r["eta"], r["price"]]-num(r, "dp_utility")),
                         cmap="YlGnBu", vmin=0, vmax=16)
            fig.colorbar(image, ax=ax, shrink=.8)
            ax.set(xlabel="Communication price", ylabel="Basic channel flip rate", title=f"{label} | M = {m}")
    fig.suptitle("E4  Optimal utility reduction after re-solving each ablation (×100)")
    finish(root, "E4_ablation", fig, rows)


def e5(root, rows, training, summaries):
    fig, axes = plt.subplots(2, 1, figsize=(9, 7.4), layout="constrained")
    for ax, objective in zip(axes, ("accuracy", "utility")):
        for point, label, color in zip(POINTS, POINT_LABELS, PALETTE):
            subset = [row for row in training if row["point"] == point and row["objective"] == objective]
            if not subset:
                continue
            by_seed = [[r for r in subset if r["seed"] == seed] for seed in sorted({r["seed"] for r in subset})]
            scores = [[100*num(r, objective) for r in seed] for seed in by_seed]
            steps = [num(r, "episodes")/1000 for r in by_seed[0]]
            ax.plot(steps, np.array(scores).T, color=color, lw=.6, alpha=.26)
            ax.plot(steps, np.mean(scores, axis=0), color=color, lw=1.8, label=label)
        ax.set(ylabel=f"Validation {objective} (×100)", xlabel="Training episodes (thousands)")
        ax.legend(ncols=3, fontsize=8, loc="best")
    fig.suptitle("E5  Learning curves across five independent training seeds")
    finish(root, "E5_learning_curves", fig, rows)

    lookup = {(r["point"], r["objective"], r["metric"]): r for r in summaries}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.5), sharey=True, layout="constrained")
    for ax, objective in zip(axes, ("accuracy", "utility")):
        keys = (f"{objective}_vs_L", "terminal_loss", "remaining_decision_loss", f"{objective}_dp_gap")
        titles = ("Q minus L", "Terminal prediction loss", "Remaining decision loss", "Total DP gap")
        for j, key in enumerate(keys):
            for i, point in enumerate(POINTS):
                record = lookup.get((point, objective, key))
                if not record:
                    continue
                mean = 100*num(record, "mean")
                low, high = [100*v for v in json.loads(record["ci"])]
                pos = i + .15*(j-1.5)
                ax.plot([low, high], [pos, pos], color=PALETTE[j], lw=1.25)
                ax.scatter(mean, pos, s=16, color=PALETTE[j], label=titles[j] if i == 0 else None)
        ax.axvline(0, color="#48546a", lw=1, ls="--")
        ax.set(xlabel=f"{objective.capitalize()} difference (×100)",
               yticks=range(len(POINTS)), yticklabels=POINT_LABELS, title=f"{objective.capitalize()} objective")
        ax.legend(fontsize=8, loc="best")
    axes[0].invert_yaxis()
    fig.suptitle("E5  Frozen-policy differences and paired bootstrap intervals")
    finish(root, "E5_frozen_policy_gaps", fig, rows)


def mismatch(root, rows):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), layout="constrained")
    for i, objective in enumerate(("accuracy", "utility")):
        subset = sorted([r for r in rows if r["objective"] == objective], key=lambda r: num(r, "assumed_r"))
        x = [num(r, "assumed_r") for r in subset]
        for ax, field, scale in zip(axes, ("regret", "routing_wrong", "assumed_calls"), (100, 100, 1)):
            ax.plot(x, [scale*num(row, field) for row in subset], marker="o", color=PALETTE[i], label=objective.capitalize())
            ax.axvline(.85, color="#7a8496", ls="--", lw=.8)
            ax.set_xlabel("Assumed diagnostic accuracy")
    for ax, label in zip(axes, ("True DP regret (×100)", "Wrong expert after D (%)", "Expected calls")):
        ax.set_ylabel(label)
    axes[0].legend(fontsize=8)
    fig.suptitle("Diagnostic mismatch with true diagnostic accuracy fixed at 0.85")
    finish(root, "extension_diagnostic_mismatch", fig, rows)


def robust(root, rows):
    subset = [r for r in rows if num(r, "A_L") == .9]
    fig, axes = plt.subplots(3, 3, figsize=(11.3, 9.3), layout="constrained")
    for axrow, overhead in zip(axes, (0., .1, .25)):
        for ax, k in zip(axrow, (3, 4, 6)):
            selection = [r for r in subset if num(r, "overhead") == overhead and num(r, "K_L") == k]
            handles = outcome_grid(ax, selection)
            ax.set_title(f"Overhead {overhead:g} | L cost {k}")
    axes[-1, -1].legend(handles=handles, loc="lower left", fontsize=7)
    fig.suptitle("Scheduling overhead and large-model compute cost at Aₗ = 0.90")
    finish(root, "extension_scheduling_robustness", fig, subset)


def plot(root, suites):
    mpl.rcParams.update({
        "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
        "axes.labelcolor": "#28364c", "text.color": "#1e293d", "figure.facecolor": "white",
        "font.family": "DejaVu Sans", "font.size": 10,
    })
    from . import figures
    cells = read(root, "cells")
    for suite in suites:
        rows = [r for r in cells if r["experiment"] == suite]
        if not rows:
            raise ValueError(f"No completed output for {suite}")
        if suite == "E6":
            figures.horizons(root)
            continue
        if suite == "E7":
            figures.learning(root, suite)
            continue
        if suite == "E8":
            figures.asymmetry(root)
            continue
        if suite == "E2" and read(root,"adaptation"):
            figures.adaptation(root)
        if suite == "E4":
            figures.prices(root)
        if suite == "E5" and read(root,"E5_common"):
            figures.learning(root,suite)
        if suite == "E3":
            e3(root, rows, read(root, "error_correlation"))
        elif suite == "E5":
            e5(root, rows, read(root, "training_curves"), read(root, "learning_summary"))
        else:
            plotter = {"E0": e0, "E1": e1, "E2": e2, "E4": e4, "mismatch": mismatch, "robust": robust}
            plotter[suite](root, rows)
