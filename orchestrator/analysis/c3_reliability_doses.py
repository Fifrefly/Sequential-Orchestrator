"""Replay the frozen five-expert policies under signed reliability shifts."""

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from . import c3_five_expert as c3
from . import c3_reliability_shift as shift

DOSES = (-10, -5, 0, 5, 10)
BUDGET = shift.PRIMARY


def profile(dose):
    return tuple((*row[:3], row[3] + dose, row[4] - dose) for row in c3.ACCURACY)


def anchors(root):
    with (root / "metrics.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["budget"]) == BUDGET]
    indexed = {(int(r["seed"]), r["behavior"], r["method"]): r for r in rows}
    expected = set(product(shift.SEEDS, c3.BEHAVIORS, shift.METHODS))
    if len(rows) != len(expected) or indexed.keys() != expected:
        raise ValueError("Expected exactly the 144 archived transfer policy endpoints")
    return indexed


def run(source, archived, out):
    _, source_ledger = shift.load_baseline(source)
    old = anchors(archived)
    layout = c3.layout((BUDGET,))
    weights = {dose: shift.worlds(profile(dose)) for dose in DOSES}
    if profile(0) != c3.ACCURACY or profile(10) != shift.TARGET:
        raise ValueError("Registered dose endpoints have changed")
    refs = {}
    _, source_oracle = shift.exact(BUDGET, profile(0))
    for dose, mass in weights.items():
        optimum, policy = shift.exact(BUDGET, profile(dose))
        fixed = shift.best_open_loop(BUDGET, mass)
        if optimum != shift.replay(BUDGET, policy, mass)[0]["wins"] or optimum < fixed:
            raise ValueError(f"Target oracle failed independent replay at {dose=}")
        refs[dose] = {
            "dose_pp": dose,
            "optimum_num": optimum,
            "fixed_num": fixed,
            "frozen_source_oracle_num": shift.replay(BUDGET, source_oracle, mass)[0][
                "wins"
            ],
            "common_mass_num": shift.overlap(weights[0], mass)["overlap_num"],
        }

    rows = []
    wins = {}
    for seed, behavior in product(shift.SEEDS, c3.BEHAVIORS):
        with np.load(
            source / f"{seed}-{behavior}-budget-{BUDGET}-policies.npz",
            allow_pickle=False,
        ) as data:
            actions = {method: data[method] for method in shift.METHODS}
        for method, arr in actions.items():
            key = seed, behavior, method
            if (
                c3.digest(arr) != old[key]["policy_digest"]
                or arr.shape != (len(layout.keys),)
                or not np.issubdtype(arr.dtype, np.integer)
                or (arr < 0).any()
                or (arr >= layout.legal.shape[1]).any()
                or not layout.legal[np.arange(len(arr)), arr].all()
            ):
                raise ValueError(f"Policy is not the original legal array: {key}")
            frozen = {h: int(a) for (_, h), a in zip(layout.keys, arr, strict=True)}
            for dose, mass in weights.items():
                win = shift.replay(BUDGET, frozen.__getitem__, mass)[0]["wins"]
                gap = refs[dose]["optimum_num"] - win
                if gap < 0:
                    raise ValueError(
                        f"Frozen policy exceeded target oracle: {key}, {dose}"
                    )
                if dose in (0, 10):
                    tag = "source" if dose == 0 else "target"
                    if win != int(old[key][f"{tag}_wins"]) or gap != int(
                        old[key][f"{tag}_gap_num"]
                    ):
                        raise ValueError(
                            f"Original transfer score disagrees: {key}, {dose}"
                        )
                if dose == 0:
                    orig = source_ledger[seed, behavior, BUDGET, method]
                    if (win, gap) != (int(orig["wins"]), int(orig["gap_num"])):
                        raise ValueError(f"Original source score disagrees: {key}")
                wins[dose, *key] = win
                rows.append(
                    {
                        "dose_pp": dose,
                        "seed": seed,
                        "behavior": behavior,
                        "method": method,
                        "wins_num": win,
                        "gap_num": gap,
                    }
                )

    def pp(nums):
        return float(mean(nums) * 100 / c3.DENOMINATOR)

    summary = []
    for dose, behavior in product(DOSES, c3.BEHAVIORS):
        ddqn = [wins[dose, s, behavior, "ddqn"] for s in shift.SEEDS]
        terminal = [wins[dose, s, behavior, "empirical-terminal"] for s in shift.SEEDS]
        source_d = [wins[0, s, behavior, "ddqn"] for s in shift.SEEDS]
        source_t = [wins[0, s, behavior, "empirical-terminal"] for s in shift.SEEDS]
        excess = [d - t for d, t in zip(ddqn, terminal, strict=True)]
        summary.append(
            {
                "dose_pp": dose,
                "behavior": behavior,
                "n_seeds": len(shift.SEEDS),
                "ddqn_accuracy_pp": pp(ddqn),
                "terminal_accuracy_pp": pp(terminal),
                "ddqn_accuracy_change_from_zero_pp": pp(
                    d - s for d, s in zip(ddqn, source_d, strict=True)
                ),
                "terminal_accuracy_change_from_zero_pp": pp(
                    t - s for t, s in zip(terminal, source_t, strict=True)
                ),
                "terminal_excess_target_gap_pp": pp(excess),
                "change_from_zero_in_terminal_excess_gap_pp": pp(
                    x - d + t
                    for x, d, t in zip(excess, source_d, source_t, strict=True)
                ),
                "terminal_beats_ddqn_seeds": sum(x < 0 for x in excess),
                "tied_seeds": sum(x == 0 for x in excess),
            }
        )
    out.mkdir(parents=True)
    for name, records in (
        ("exact", list(refs.values())),
        ("metrics", rows),
        ("summary", summary),
    ):
        c3.write_csv(out / f"{name}.csv", records)
    (out / "config.json").write_text(
        json.dumps(
            {
                "scope": "Descriptive sensitivity on frozen policies in one synthetic model",
                "budget": BUDGET,
                "denominator": c3.DENOMINATOR,
                "seeds": shift.SEEDS,
                "profiles": {dose: profile(dose) for dose in DOSES},
                "anchor_policy_rows_checked": 2 * len(old),
                "frozen_source": str(source),
                "archived_transfer": str(archived),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"{len(rows)} exact frozen policy endpoints; {2 * len(old)} archived anchors matched."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--archived", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.source, args.archived, args.out)


if __name__ == "__main__":
    main()
