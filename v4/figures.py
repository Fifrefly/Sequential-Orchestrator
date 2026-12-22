"""Render the four V4 numerical figures from the recorded tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import numpy as np

from . import OUTPUT
from .verify import read
from .theory import PARTS

INK, TEAL, RED = "#213C57", "#007A75", "#BA4629"


def save(fig, out, name):
    for ext in ("pdf", "png"):
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(
            out / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.08, dpi=300, metadata=meta
        )
    plt.close(fig)


def conditional(data, out):
    r = [
        x
        for x in data
        if x["case"] == "high"
        and x["pc"] == "0.0"
        and x["z"] == "0"
        and x["message"] in ("0", "2", "4")
    ]
    fig, ax = plt.subplots(figsize=(6.9, 2.75))
    y = np.arange(len(r))
    fix = np.array([float(t["correction"]) * 100 for t in r])
    harm = np.array([float(t["harm"]) * 100 for t in r])
    ax.barh(y, fix, color=TEAL, height=0.62, label="Corrections")
    ax.barh(y, -harm, color=RED, height=0.62, label="Induced errors")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(
        y,
        [
            f"{s}    {t['expert']}"
            for s, t in zip(("Easy", "Easy", "Match", "Match", "Mismatch", "Mismatch"), r)
        ],
    )
    for j, t in enumerate(r):
        ax.text(fix[j] + 0.7, j, f"{100*float(t['net']):+.2f}", va="center", fontsize=9)
    ax.set_xlim(-8, 46)
    ax.invert_yaxis()
    ax.set_xlabel("Conditional probability (%)       Labels give net gain (pp)")
    ax.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
    ax.set_title("D points to B", loc="left")
    save(fig, out, "conditional")


def frontier(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.1), sharey=True)
    for ax, (var, fixed, start, label) in zip(
        axes,
        (
            ("mean_c", "mean_m", 2.0, "Mean compute cap"),
            ("mean_m", "mean_c", 1.0, "Mean communication cap"),
        ),
    ):
        for level, color, marker, desc in [
            ("2", INK, "s", "S2 locked"),
            ("3", TEAL, "o", "S3 adaptive"),
        ]:
            pairs = sorted(
                (float(r[var]), 100 * float(r["accuracy"]))
                for r in rows
                if r["case"] == "high"
                and r["level"] == level
                and r["cap"] == "grid"
                and float(r[fixed]) == 4
                and float(r[var]) >= start
            )
            ax.plot(*zip(*pairs), marker=marker, ms=4, color=color, label=desc, lw=1.6)
        feasible = (4, 5) if var == "mean_c" else (1, 4)
        ax.plot(feasible, [90, 90], color=RED, ls="--", lw=1.2, label="Large model (feasible)")
        ax.set_ylim(65, 96)
        ax.set_xlabel(label)
        ax.grid(axis="y", lw=0.5, color="#CDD7DE")
        ax.set_title("Mean communication ≤ 4" if var == "mean_c" else "Mean compute ≤ 4")
    axes[0].set_ylabel("Optimal accuracy (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.14),
        ncols=3,
    )
    save(fig, out, "frontier")


def losses(rows, out):
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    colors = [INK, "#678EC6", "#DB9228", TEAL, RED]
    y = np.arange(len(rows)) + np.repeat(np.arange(3) * 0.5, 4)
    x = np.zeros(len(rows))
    for field, color in zip(PARTS, colors):
        size = np.array([float(r[field]) * 100 for r in rows])
        ax.barh(y, size, left=x, color=color, height=0.72)
        x += size
    for j, total in enumerate(x):
        ax.text(total + 0.14, y[j], f"{total:.2f}", va="center", fontsize=8)
    ax.set_yticks(
        y,
        [
            f"{r['case'].capitalize()}   {int(r['logged'])/1000:.0f}k   "
            + ("DDQN" if r["method"] == "DDQN" else "Table")
            for r in rows
        ],
        fontsize=8.5,
    )
    ax.set_xlim(0, max(x) + 1.6)
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy shortfall from optimal policy (pp)")
    ax.grid(axis="x", lw=0.5, color="#D6DDE0")
    fig.legend(
        handles=[
            Patch(color=c, label=t)
            for c, t in zip(
                colors, ("Diagnosis", "First expert", "Stopping", "Next expert", "Final answer")
            )
        ],
        loc="upper center",
        ncols=5,
        bbox_to_anchor=(0.46, 1.01),
        columnspacing=1.2,
    )
    save(fig, out, "losses")


def feedback(rows, out):
    fig, ax = plt.subplots(figsize=(6.6, 4.95))
    rows = [r for r in rows if r["features"] == ("2" if r["source"] == "reviews" else "3")]
    y = np.arange(len(rows)) + np.repeat(np.arange(5) * 0.5, 3)
    ax.axvline(0, color=INK, lw=0.8)
    for j, r in enumerate(rows):
        obs, lo, hi, pred = [
            100 * float(r[k]) for k in ("delta", "low", "high", "predicted_delta")
        ]
        if int(r["switches"]):
            ax.plot([lo, hi], [y[j]] * 2, lw=1.6, color=TEAL, solid_capstyle="round")
            ax.plot(pred, y[j] + 0.06, "x", color=RED, ms=6)
            ax.plot(obs, y[j] - 0.04, "o", color=TEAL, ms=5)
        else:
            ax.plot(0, y[j], "o", mec=INK, mfc="white", ms=4)
        ax.text(2.05, y[j], r["switches"], ha="right", va="center", fontsize=8.5)
    ax.text(2.05, -0.96, "Swaps", ha="right", fontsize=8.5, color=INK)
    ax.set_yticks(y, [f"{r['task']}   {r['first']}" for r in rows], fontsize=8.5)
    ax.set_xlim(-3.8, 2.14)
    ax.set_xticks([-3, -2, -1, 0, 1])
    ax.set_ylim(y[-1] + 0.65, -1.4)
    ax.set_xlabel("Accuracy change vs. diagnosis-only choice (pp)")
    ax.grid(axis="x", lw=0.4, color="#D6DDE0")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="-", color=TEAL, label="Observed (95% interval)"),
            Line2D([], [], marker="x", ls="", color=RED, label="Predicted"),
            Line2D([], [], marker="o", mfc="white", ls="", color=INK, label="No swaps"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.46, 1.01),
        ncols=3,
        columnspacing=1.2,
    )
    save(fig, out, "feedback")


def render(root):
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with plt.rc_context(
        {
            "pdf.fonttype": 42,
            "font.size": 9.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 10,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.edgecolor": INK,
        }
    ):
        for draw in (conditional, frontier, losses, feedback):
            draw(read(root / (draw.__name__ + ".csv")), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    render(parser.parse_args().output)
