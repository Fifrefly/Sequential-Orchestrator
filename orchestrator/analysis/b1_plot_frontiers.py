"""Plot the certified B1 compute envelope without interpolating between encoders."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

TARGETS = {
    "1727/2000": ("86.35%", "#556175"),
    "9/10": ("90%", "#007c78"),
    "23/25": ("92%", "#8466a1"),
    "47/50": ("94%", "#bd6436"),
}
PROTOCOLS = {"all_fixed": "-", "lossless": "--", "decision": ":"}


def plot(source, out):
    envelopes = json.loads(source.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for level, ax in zip(("S2", "S3"), axes, strict=True):
        for target, (_, color) in TARGETS.items():
            for family, style in PROTOCOLS.items():
                envelope = envelopes[f"{level}/{target}/{family}"]["compute"]
                for segment in envelope["open_segments"]:
                    xs = [Fraction(segment[k]) for k in ("open_lo", "open_hi")]
                    slope, intercept = (
                        Fraction(segment[k]) for k in ("slope", "intercept")
                    )
                    ax.plot(
                        xs,
                        [slope * x + intercept for x in xs],
                        style,
                        color=color,
                        linewidth=1.55 if family == "all_fixed" else 1.2,
                    )
                finite = [
                    point
                    for point in envelope["knot_values"]
                    if point["minimum"] is not None
                ]
                if family == "all_fixed":
                    ax.scatter(
                        [Fraction(p["cap"]) for p in finite],
                        [Fraction(p["minimum"]) for p in finite],
                        color=color,
                        s=6,
                    )
        ax.axvline(4, color="#797f89", linestyle=(0, (2, 4)), linewidth=0.8, zorder=0)
        ax.grid(axis="y", alpha=0.18)
        ax.set(xlim=(2.8, 5.02), ylim=(3.46, 4.42), title=level)
        ax.set_xlabel("Mean communication cap (bits)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Minimum mean compute")
    axes[0].text(2.9, 4.25, "Targets 90–94% infeasible", color="#556175", fontsize=9)
    axes[1].text(4.03, 4.23, "4-bit mean cap", color="#556175", fontsize=8)
    fig.legend(
        [Line2D([], [], color=color) for _, color in TARGETS.values()],
        [label for label, _ in TARGETS.values()],
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.07),
        frameon=False,
        fontsize=9,
    )
    fig.legend(
        [
            Line2D([], [], color="#434957", linestyle=style)
            for style in PROTOCOLS.values()
        ],
        ["All fixed encoders", "Lossless", "Decision-first"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        frameon=False,
        fontsize=9,
    )
    fig.suptitle(
        "Exact inverse frontiers under common per-item caps (5 compute, 5 bits, 3 calls)",
        fontsize=12,
        x=0.51,
    )
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.25, top=0.86, wspace=0.1)
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("envelopes", type=Path)
    cli.add_argument("figure", type=Path)
    args = cli.parse_args()
    plot(args.envelopes, args.figure)
