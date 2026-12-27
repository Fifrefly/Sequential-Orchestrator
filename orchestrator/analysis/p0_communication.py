"""Fixed-length local encoders and hard payload budgets for the three-expert example."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import lcm, prod
from pathlib import Path

from orchestrator.selection.core import Budget, fit, world, write

TARGET = F(9, 10)
FULL = tuple(range(6))
DECISION = (0, 1, 2, 2, 3, 3)
ANSWER = (0, 1, 0, 1, 0, 1)
SIGNAL = (0, 0, 1, 1, 2, 2)


def partitions(n, k, prefix=(0,)):
    """Canonical symbol names: the next new block gets the next unused name."""
    if len(prefix) == n:
        yield prefix
    else:
        for j in range(min(max(prefix) + 2, k)):
            yield from partitions(n, k, (*prefix, j))


def joint(encoder=FULL, *, p=F(13, 20), q=F(19, 20)):
    if not 0 <= p <= 1 or not 0 <= q <= 1:
        raise ValueError("invalid channel parameters")
    rows = Counter()
    for y, z, t in product(range(2), range(2), range(3)):
        prior = (F(1, 3) if t == 0 else F(2, 3) * (p if t - 1 == z else 1 - p)) / 4
        rates = (F("0.96" if t == 0 else "0.60"), F("0.95" if t == 1 else "0.55"),
                 F("0.95" if t == 2 else "0.55"))
        for a, b, c in product(range(2), repeat=3):
            mass = prior * prod(r if v == y else 1 - r for v, r in zip((a, b, c), rates))
            for flip, r in enumerate((q, 1 - q)):
                sign = 0 if not t else 1 + ((t - 1) ^ z ^ flip)
                if mass * r:
                    rows[(y, z, encoder[a + 2 * sign], b, c)] += mass * r
    assert sum(rows.values()) == 1
    return rows


class Exact:
    """Integer-mass Bellman recursion over every S3 tree, with rational prices."""

    def __init__(self, rows, budget):
        self.den = lcm(*(w.denominator for w in rows.values()))
        weighted = [(row, int(w * self.den)) for row, w in rows.items()]

        def preprocess(items, seq):
            mass = sum(w for _, w in items)
            ones = sum(w for row, w in items if row[0])
            moves = []
            for action in budget.legal(seq):
                groups = defaultdict(list)
                for row, w in items:
                    groups[row[1 + action]].append((row, w))
                moves.append((mass * budget.costs[action][0], mass * budget.costs[action][1],
                              tuple(preprocess(g, (*seq, action)) for g in groups.values())))
            return max(ones, mass - ones), moves

        self.root = preprocess(weighted, ())

    def solve(self, reward=1, pc=0, pm=0):
        prices = tuple(F(x) for x in (reward, pc, pm))
        scale = lcm(*(x.denominator for x in prices))
        ra, rc, rm = (int(x * scale) for x in prices)

        def key(stats):
            a, c, m = stats
            return ra * a - rc * c - rm * m, -c, -m

        def visit(node):
            stop, moves = node
            best = stop, 0, 0
            for dc, dm, branches in moves:
                a, c, m = map(sum, zip(*(visit(child) for child in branches)))
                candidate = a, c + dc, m + dm
                if key(candidate) > key(best):
                    best = candidate
            return best

        return tuple(F(v, self.den) for v in visit(self.root))


def sweep(out):
    families = {
        "answer": (1, (ANSWER,)),
        "signal": (2, (SIGNAL,)),
        "decision": (2, (DECISION,)),
        "full": (3, (FULL,)),
        "best1": (1, tuple(partitions(6, 2))),
        "best2": (2, tuple(partitions(6, 4))),
    }
    assert (len(families["best1"][1]), len(families["best2"][1])) == (32, 187)
    assert len(set(families["best2"][1])) == 187
    tables = {enc: joint(enc) for _, encs in families.values() for enc in encs}
    caps = sorted({(5, m) for m in range(7)} | {(c, 4) for c in range(8)})
    rows = []
    for c, m in caps:
        for name, (bits, encs) in families.items():
            budget = Budget(c, m, 3, ((1, 1), (2, bits), (2, 1), (2, 1)))
            stats, enc = max(
                ((Exact(tables[e], budget).solve(), e) for e in encs),
                key=lambda entry: (entry[0][0], -entry[0][1], -entry[0][2]),
            )
            a, k, d = stats
            bank = world(q=.95, bias=.65)
            bank.msg[:, 1] = [enc[v] for v in bank.msg[:, 1]]
            other = fit(bank, budget, level=3).stats
            assert all(abs(float(x) - y) < 1e-11 for x, y in zip(stats, other))
            rows.append(dict(C=c, M=m, H=3, protocol=name, A_bits=bits,
                             encoder="".join(map(str, enc)), encoders=len(encs),
                             accuracy=float(a), exact=a, mean_c=float(k), mean_m=float(d),
                             beats_large=a > TARGET, large_feasible=c >= 4 and m >= 1))
    main = {x["protocol"]: x["exact"] for x in rows if (x["C"], x["M"]) == (5, 4)}
    assert (main["best1"], main["best2"], main["decision"], main["full"]) == (
        F(241, 300), F(47, 50), F(47, 50), F(41, 50))
    assert min(r["M"] for r in rows if r["C"] == 5 and r["beats_large"]) == 4
    assert min(r["M"] for r in rows if r["C"] == 5 and r["protocol"] == "full"
               and r["beats_large"]) == 5
    assert min(r["C"] for r in rows if r["M"] == 4 and r["beats_large"]) == 5
    assert max(r["exact"] for r in rows if (r["C"], r["M"]) == (4, 4)) == F(41, 50)
    write(out / "hard-caps.csv", rows)
    print(f"Verified {len(rows)} hard-cap optima; exact minima cross-checked by floating DP")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    sweep(p.parse_args().out)
