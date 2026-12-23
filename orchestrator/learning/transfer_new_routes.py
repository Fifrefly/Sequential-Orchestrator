"""Budget extrapolation when the target optimum requires a new call route."""

import argparse
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Budget, fit, world, write
from orchestrator.learning.ddqn import SEEN, evaluate, train
from .transfer import feasible


def run(output):
    held = (6, 4)
    target_paths = set(feasible(Budget(*held)))
    source_paths = {b: set(feasible(Budget(*b))) for b in SEEN}
    newly_legal = target_paths.difference(*source_paths.values())
    donor = min(SEEN, key=lambda b: (len(target_paths ^ source_paths[b]), b))
    source = world(0.5, 0.5)
    seen_best = max(fit(source, Budget(*budget)).stats[0] for budget in SEEN)
    target_best = fit(source, Budget(*held)).stats[0]
    if not newly_legal or target_best <= seen_best + 1e-10:
        raise ValueError("The target no longer demands a different optimal route")
    domains = {
        "iid": source,
        "signal_quality": world(0.8, 0.5),
        "initial_diagnosis": world(0.5, 0.85),
        "expert_asymmetry": world(0.5, 0.5, offset=0.03),
        "shared_errors": world(0.5, 0.5, shared=0.4),
        "joint": world(0.8, 0.85, offset=0.03, shared=0.4),
    }
    optima = {name: fit(bank, Budget(*held)).stats[0] for name, bank in domains.items()}
    valid = source.sample(1000, np.random.default_rng(401))
    rows = []
    for seed in range(5):
        pool = source.sample(4000, np.random.default_rng(seed + 1000))
        for method, budgets in (
            ("shared", SEEN),
            ("transferred", [donor]),
            ("target_retrained", [held]),
        ):
            rounds = 768 * len(budgets)
            weight, checkpoint, visited = train(pool, valid, budgets, seed + 73, rounds)
            for domain, bank in domains.items():
                acc, c, m = evaluate(weight, bank, held)
                rows.append(
                    {
                        "seed": seed,
                        "domain": domain,
                        "method": method,
                        "target_c": held[0],
                        "target_m": held[1],
                        "donor_c": donor[0],
                        "donor_m": donor[1],
                        "new_paths": len(newly_legal),
                        "seen_iid_dp_max": seen_best,
                        "target_dp": optima[domain],
                        "accuracy": acc,
                        "compute": c,
                        "communication": m,
                        "loss": optima[domain] - acc,
                        "transitions": 64 * rounds,
                        "checkpoint": checkpoint,
                        "visited": visited,
                    }
                )
        print(f"seed {seed} complete", flush=True)
    write(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    run(args.out)
