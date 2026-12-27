"""One-factor hard-cap sweeps on archived review classifier emissions."""

import argparse
import csv
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Bank, Budget, fit, interval, replay, write


def paths(budget, seq=()):
    for action in budget.legal(seq):
        child = (*seq, action)
        yield child
        yield from paths(budget, child)


def run(joint, out):
    with joint.open(newline="") as f:
        archive = list(csv.DictReader(f))
    split = np.array([r["split"] for r in archive])
    y = np.array([int(r["y"]) for r in archive])
    values = np.array([[int(r[k]) for k in ("D", "A", "B", "C")] for r in archive])
    grid = sorted({(5, m) for m in (2, 3, 4, 5, 6, 8)} | {(c, 4) for c in (3, 4, 5, 6, 7)})
    rows, pairs = [], []
    for mode, bits in (("answer", 1), ("structured", 2)):
        msg = values.copy()
        if bits == 1:
            msg[:, 1:] %= 2

        def bank(name):
            mask = split == name
            return Bank.empirical(msg[mask], y[mask])

        train, valid = bank("route"), bank("valid")
        for c, m in grid:
            costs = ((1, 2),) + ((2, bits),) * 3
            budget = Budget(c, m, 4, costs)
            legal = set(paths(budget))
            removed = set(paths(Budget(c, 8, 4, costs))) - legal
            preferred = []
            for level in range(4):
                options = []
                for pc, pm in ((0., 0.), (.01, 0.), (0., .01), (.01, .01)):
                    tree = fit(train, budget, level, (pc, pm))
                    a, k, d, _ = replay(tree, valid, budget).mean(0)
                    options.append(((a, -k, -d), pc, pm, tree))
                preferred.append(max(options, key=lambda opt: opt[0]))
            for name in ("test", "ood"):
                test = bank(name)
                evaluated = []
                key = dict(mode=mode, C=c, M=m, split=name, n=len(test.y))
                for level, (_, pc, pm, tree) in enumerate(preferred):
                    items = replay(tree, test, budget)
                    a, k, d, unseen = items.mean(0)
                    peaks = items[:, 1:3].max(0)
                    assert (peaks <= [c, m]).all()
                    evaluated.append(items[:, 0])
                    rows.append(dict(**key, method=f"S{level}", accuracy=a, mean_c=k, mean_m=d,
                                     peak_c=int(peaks[0]), peak_m=int(peaks[1]), unseen=unseen,
                                     train_pc=pc, train_pm=pm, legal_paths=len(legal),
                                     pruned_paths=len(removed),
                                     pruned_example=">".join("DABC"[j] for j in min(removed))
                                     if removed else ""))
                for hi, lo in [(1, 0), (2, 1), (3, 2)]:
                    delta = evaluated[hi] - evaluated[lo]
                    mean, lower, upper = interval(delta)
                    pairs.append(dict(**key, contrast=f"S{hi}-S{lo}", delta=mean, lo=lower, hi=upper,
                                      corrected=int((delta > 0).sum()), misled=int((delta < 0).sum())))

    main = [r for r in rows if (r["mode"], r["C"], r["split"], r["method"]) ==
            ("structured", 5, "test", "S2")]
    assert [round(100 * r["accuracy"], 2) for r in main if r["M"] in (2, 4, 6)] == [
        74.17, 80.88, 80.63]
    assert len(set(r["legal_paths"] for r in main)) > 1
    write(out / "reviews-hard-caps.csv", rows)
    write(out / "reviews-paired.csv", pairs)
    print(f"Replayed {len(rows)} separate review-policy settings with audited paths")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--joint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.joint, args.out)
