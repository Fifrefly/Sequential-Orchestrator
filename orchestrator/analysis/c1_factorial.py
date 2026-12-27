"""Report seed-paired C1 endpoint gains and factorial contrasts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("true-terminal", "empirical-terminal")


def contrasts(cells):
    ss, sl, ls, ll = cells
    return {
        "short_log_short_updates": ss,
        "short_log_long_updates": sl,
        "long_log_short_updates": ls,
        "long_log_long_updates": ll,
        "log_main": ((ls - ss) + (ll - sl)) / 2,
        "update_main": ((sl - ss) + (ll - ls)) / 2,
        "log_update_interaction": ll - ls - sl + ss,
    }


def run(root, out):
    meta = json.loads((root / "manifest.json").read_text())
    sizes, updates, seeds = (meta[k] for k in ("sizes", "update_budgets", "seeds"))
    if not (len(sizes) == len(updates) == 2 and len(seeds) >= 2):
        raise ValueError("Expected a paired 2×2 matrix")
    with (root / "seeds.csv").open() as f:
        values = {}
        for row in csv.DictReader(f):
            key = (
                row["case"],
                int(row["logged"]),
                int(row["update_budget"]),
                row["method"],
                int(row["seed"]),
            )
            if key in values:
                raise ValueError(f"Duplicate endpoint: {key}")
            values[key] = float(row["loss"])
    n = len(seeds)
    draws = np.random.default_rng(252).integers(n, size=(20_000, n))
    result = []
    for case in meta["cases"]:
        for method in METHODS:
            cells = np.array(
                [
                    [
                        values[case, size, budget, "ddqn48", seed]
                        - values[case, size, budget, method, seed]
                        for seed in seeds
                    ]
                    for size in sizes
                    for budget in updates
                ]
            )
            for contrast, stats in contrasts(cells).items():
                low, high = np.quantile(stats[draws].mean(axis=1), [0.025, 0.975])
                result.append(
                    {
                        "case": case,
                        "method": method,
                        "contrast": contrast,
                        "n": n,
                        "gain_pp": stats.mean() * 100,
                        "low_pp": low * 100,
                        "high_pp": high * 100,
                    }
                )
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.run, args.out)
