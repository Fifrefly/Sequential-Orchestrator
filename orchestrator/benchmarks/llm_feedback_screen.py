"""Compare development expert pairs under the same nested A-first protocol."""

import argparse
import json
from dataclasses import replace
from itertools import combinations
from pathlib import Path

from .llm_feedback_judge import cross_fit, load, paired, raw_coverage

ANCHOR = "BC"
RULE = (
    "At least 95% parsed for both recipients, at least two net new oracle-covered "
    "development items, and no drop in nested pair-judge S2 versus BC. Rank by S2, "
    "then coverage. Retain BC if no unique new winner."
)


def select(cells):
    eligible = [
        row
        for row in cells
        if row["pair"] != ANCHOR
        and row["minimum_parsed_fraction"] >= 0.95
        and row["raw_vs_anchor"]["net"] >= 2
        and row["s2_vs_anchor"]["net"] >= 0
    ]
    if not eligible:
        return ANCHOR, []
    score = max((row["s2_correct"], row["raw_coverage"]) for row in eligible)
    tied = sorted(
        row["pair"]
        for row in eligible
        if (row["s2_correct"], row["raw_coverage"]) == score
    )
    return (tied[0] if len(tied) == 1 else ANCHOR), tied


def compare(items, candidates):
    switch = {}
    for first, second in combinations(candidates, 2):
        roles = f"{first}{second}"
        cohort = [
            replace(
                item,
                visible=replace(
                    item.visible,
                    replies={
                        "A": item.visible.replies["A"],
                        "B": item.visible.replies[first],
                        "C": item.visible.replies[second],
                    },
                ),
            )
            for item in items
        ]
        rows = cross_fit(cohort, "ABC")
        s2 = [
            row["solo"][row["winner"]["pair"][row["routes"]["pair"]["S2"]]]
            for row in rows
        ]
        raw = raw_coverage(rows, "ABC")
        switch[roles] = rows, s2, raw
    anchor_rows, anchor_s2, anchor_raw = switch[ANCHOR]
    cells = []
    for name, (rows, s2, raw) in switch.items():
        if [(r["uid"], r["fold"]) for r in rows] != [
            (r["uid"], r["fold"]) for r in anchor_rows
        ]:
            raise ValueError("Expert comparisons lost their question or fold pairing")
        parsed = {
            role: sum(row["valid"][alias] for row in rows)
            for role, alias in zip(name, "BC", strict=True)
        }
        cells.append(
            {
                "pair": name,
                "n": len(rows),
                "parsed": parsed,
                "minimum_parsed_fraction": min(parsed.values()) / len(rows),
                "s2_correct": sum(s2),
                "raw_coverage": sum(raw),
                "s2_vs_anchor": paired(anchor_s2, s2),
                "raw_vs_anchor": paired(anchor_raw, raw),
            }
        )
    selected, best = select(cells)
    return {
        "scope": "development-only",
        "rule": RULE,
        "cells": cells,
        "best_eligible": best,
        "selected": selected,
        "status": "specialist_not_present"
        if "M" not in candidates
        else "screen_complete",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--include-math", action="store_true")
    args = parser.parse_args()
    candidates = "BCM" if args.include_math else "BC"
    rows = load(args.root, "A" + candidates)
    result = compare(rows, candidates)
    with args.out.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(f"{len(rows)} dev questions: {result['status']}, chosen {result['selected']}")


if __name__ == "__main__":
    main()
