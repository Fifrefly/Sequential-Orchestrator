"""Additional exploratory tests after the initial comparisons. No model selection on test."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Bank, Budget, fit, replay, world, write
from orchestrator.learning.ddqn import evaluate, train


def routes(tree, bank):
    paths = []
    for row in bank.msg:
        node = tree
        path = ""
        while node and node.act >= 0:
            a = node.act
            path += "DABC"[a]
            node = node.children.get(int(row[a]))
        paths.append(path)
    return paths


def reviews(folder):
    with (folder / "joint.csv").open() as f:
        records = list(csv.DictReader(f))

    def bank(part):
        rows = [r for r in records if r["split"] == part]
        return Bank.empirical(
            [[int(r[a]) for a in "DABC"] for r in rows], [int(r["y"]) for r in rows]
        )

    pool, val = bank("route"), bank("valid")
    domains = {s: bank(s) for s in ("test", "ood")}
    costs = ((1, 2),) + ((2, 2),) * 3
    paths = []
    outcomes = {}
    b = Budget(5, 6, 4, costs)
    # Same four candidates and validation rule as orchestrator.benchmarks.reviews.
    for l in (2, 3):
        candidates = [
            fit(pool, b, l, p)
            for p in ((0.0, 0.0), (0.01, 0.0), (0.0, 0.01), (0.01, 0.01))
        ]
        chosen = max(
            candidates, key=lambda t: tuple(replay(t, val, b).mean(0)[:3] * [1, -1, -1])
        )
        for name, bank1 in domains.items():
            trace = routes(chosen, bank1)
            outcomes[l, name] = trace, replay(chosen, bank1, b)[:, 0]
            for path, count in Counter(trace).items():
                paths.append(
                    {
                        "level": l,
                        "split": name,
                        "path": path,
                        "count": count,
                        "train": chosen.stats[0],
                        "valid": replay(chosen, val, b)[:, 0].mean(),
                    }
                )
    write(folder / "paths.csv", paths)
    switches = []
    for name in domains:
        before, correct2 = outcomes[2, name]
        after, correct3 = outcomes[3, name]
        pairs = list(zip(before, after, strict=True))
        for old, new in sorted(set(pairs)):
            idx = [x == (old, new) for x in pairs]
            diff = correct3[idx] - correct2[idx]
            switches.append(
                {
                    "split": name,
                    "S2": old,
                    "S3": new,
                    "count": len(diff),
                    "wins": int((diff > 0).sum()),
                    "losses": int((diff < 0).sum()),
                }
            )
    write(folder / "switches.csv", switches)
    budgets = [(3, 4), (4, 4), (5, 6)]
    rows = []
    for seed in range(5):
        for group in [[b] for b in budgets] + [budgets]:
            n = 768 * len(group)
            w, t, u = train(pool, val, group, seed + 73, n, costs=costs)
            for c, m in group:
                for key, domain in domains.items():
                    a, k, d = evaluate(w, domain, (c, m), costs)
                    rows.append(
                        {
                            "split": key,
                            "seed": seed,
                            "C": c,
                            "M": m,
                            "shared": len(group) > 1,
                            "steps": 64 * n,
                            "checkpoint": t,
                            "visited": u,
                            "accuracy": a,
                            "compute": k,
                            "communication": d,
                        }
                    )
    write(folder / "learned.csv", rows)


def tabular(steps, seed):
    """Table with visible action/message history keys and epsilon-greedy updates."""
    src = world(0.95, 0.65)
    pool = src.sample(4000, np.random.default_rng(seed + 1000))
    rng = np.random.default_rng(73 + seed)
    budget = Budget()
    table = defaultdict(float)
    cnt = Counter()

    def acts(s):
        return budget.legal(tuple(a for a, _ in s)) + (4, 5)

    def greedy(s):
        return max(acts(s), key=lambda a: table[s, a])

    s = ()
    idx = 0
    for i in range(steps):
        if not s:
            idx = rng.integers(len(pool.y))
        a = (
            int(rng.choice(acts(s)))
            if rng.random() < max(0.05, 1 - i / (0.8 * steps))
            else greedy(s)
        )
        if a < 4:
            new = s + ((a, int(pool.msg[idx, a])),)
            y = table[new, greedy(new)]
        else:
            new = ()
            y = float(pool.y[idx] == a - 4)
        cnt[s, a] += 1
        table[s, a] += (y - table[s, a]) * cnt[s, a] ** -0.6
        s = new
    stats = np.zeros(3)
    for row, y, w in zip(src.msg, src.y, src.w):
        s = ()
        while (a := greedy(s)) < 4:
            s += ((a, int(row[a])),)
        stats += w * np.array([a - 4 == y, *budget.spent(tuple(x for x, _ in s))])
    return {
        "seed": seed,
        "steps": steps,
        "accuracy": stats[0],
        "compute": stats[1],
        "communication": stats[2],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    folder = ap.parse_args().results
    reviews(folder / "benchmarks/reviews")
    (folder / "learning").mkdir(exist_ok=True)
    write(
        folder / "learning/tabular.csv",
        [tabular(n, seed) for n in (49152, 344064) for seed in range(5)],
    )
