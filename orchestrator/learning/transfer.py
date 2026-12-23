"""Post-hoc check against larger-budget neighbours, without fitting on held budgets."""

import argparse
import csv
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Budget, world, write
from orchestrator.learning.ddqn import HELD, SEEN, evaluate, train


def feasible(budget, seq=()):
    yield seq
    for act in budget.legal(seq):
        yield from feasible(budget, seq + (act,))


def run(folder):
    with (folder / "learning.csv").open() as f:
        ref = {
            (int(r["seed"]), int(r["C"]), int(r["M"])): float(r["accuracy"])
            for r in csv.DictReader(f)
            if r["domain"] == "iid"
            and r["method"] == "independent"
            and r["pool"] == "4000"
            and float(r["price_c"]) == float(r["price_m"]) == 0
        }
    source = world(0.95, 0.65)
    shift = world(0.65, 0.85, offset=0.03, shared=0.4)
    valid = source.sample(1000, np.random.default_rng(401))
    rows = []
    for held in HELD:
        tree = set(feasible(Budget(*held)))

        # Select by legal sequence overlap only. No test scores enter this ranking.
        def distance(b, tree=tree, held=held):
            return (
                len(tree.symmetric_difference(feasible(Budget(*b)))),
                sum(abs(x - y) for x, y in zip(b, held, strict=True)),
                b,
            )

        donor = min(SEEN, key=distance)
        print(held, donor, distance(donor))
        for seed in range(5):
            pool = source.sample(4000, np.random.default_rng(seed + 1000))
            w, _, _ = train(pool, valid, [donor], seed + 73, 768)
            assert abs(evaluate(w, source, donor)[0] - ref[seed, *donor]) < 1e-10
            for name, bank in [("iid", source), ("shift", shift)]:
                a, c, m = evaluate(w, bank, held)
                rows.append(
                    {
                        "domain": name,
                        "C": held[0],
                        "M": held[1],
                        "seed": seed,
                        "donor_c": donor[0],
                        "donor_m": donor[1],
                        "distance": distance(donor)[0],
                        "accuracy": a,
                        "compute": c,
                        "communication": m,
                    }
                )
    write(folder / "transfer.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    run(p.parse_args().results)
