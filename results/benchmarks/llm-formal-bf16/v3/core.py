"""Finite public-message decision trees. Hidden rows are available to the evaluator only."""

import csv
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class Budget:
    c: int = 5
    m: int = 4
    h: int = 3
    # Action 0 is an optional initial diagnosis. Others are one-use experts.
    costs: tuple = ((1, 1), (2, 2), (2, 1), (2, 1))

    def __post_init__(self):
        if any(type(x) is not int or x < 0 for x in (self.c, self.m, self.h)):
            raise ValueError("invalid budget")
        if not self.costs or any(
            len(pair) != 2 or any(type(x) is not int or x < 0 for x in pair)
            for pair in self.costs
        ):
            raise ValueError("invalid action costs")

    def spent(self, seq):
        return tuple(sum(self.costs[a][j] for a in seq) for j in range(2))

    def legal(self, seq):
        c, m = self.spent(seq)
        return tuple(
            a
            for a, (k, d) in enumerate(self.costs)
            if len(seq) < self.h
            and (not seq or a != 0)
            and a not in seq
            and c + k <= self.c
            and m + d <= self.m
        )


@dataclass
class Bank:
    msg: np.ndarray
    y: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        n = len(self.y)
        if (
            not n
            or self.msg.ndim != 2
            or self.msg.shape[0] != n
            or self.w.shape != (n,)
            or not np.isfinite(self.w).all()
            or self.w.min() < 0
            or not np.isclose(self.w.sum(), 1)
            or not np.isin(self.y, [0, 1]).all()
            or self.msg.min() < 0
            or self.msg.dtype.kind not in "iu"
        ):
            raise ValueError("invalid bank")

    @classmethod
    def empirical(cls, msg, y):
        return cls(np.asarray(msg), np.asarray(y), np.full(len(y), 1.0 / len(y)))

    def sample(self, n, rng):
        ids = rng.choice(len(self.w), n, p=self.w)
        return Bank.empirical(self.msg[ids], self.y[ids])


def world(q=1.0, bias=0.5, safe=1 / 3, offset=0.0, shared=0.0, answers=False):
    """Z is the problem frame. A's subtype signal must be interpreted in this frame."""
    if not all(0 <= x <= 1 for x in (q, bias, safe, shared)) or abs(offset) > 0.05:
        raise ValueError("invalid parameter")
    rows = []
    for y, z, t in product(range(2), range(2), range(3)):
        # t=0 safe, 1/2 identifies the expert best positioned to correct.
        p = np.array(
            [
                0.96 if t == 0 else 0.60,
                0.95 + offset if t == 1 else 0.55 + offset,
                0.95 - offset if t == 2 else 0.55 - offset,
            ]
        )
        prior = 0.25 * (
            safe if not t else (1 - safe) * (bias if (t - 1) == z else 1 - bias)
        )
        for correct in product(range(2), repeat=3):
            independent = np.prod(np.where(correct, p, 1 - p))
            common = max(
                0.0, min(np.where(correct, p, 1.0)) - max(np.where(correct, 0.0, p))
            )
            prob = prior * ((1 - shared) * independent + shared * common)
            a, b, c = [y if ok else 1 - y for ok in correct]
            for flip, ch in enumerate((q, 1 - q)):
                s = 0 if not t or answers else 1 + ((t - 1) ^ z ^ flip)
                if prob * ch > 0:
                    rows.append((y, z, a + 2 * s, b, c, prob * ch))
    x = np.array(rows)
    return Bank(x[:, 1:5].astype(int), x[:, 0].astype(int), x[:, 5] / x[:, 5].sum())


@dataclass
class Node:
    # Negative actions -1, -2 predict 0, 1. Fallback for a new message uses
    # only the visible last answer or the training prior at the root.
    act: int
    stats: tuple
    children: dict
    guess: int


def fit(bank, budget, level=3, price=(0.0, 0.0)):
    """Maximize probability mass minus expected costs on a finite distribution.
    S2 chooses a fixed suffix *after diagnosis and before seeing the first answer*.
    """
    if bank.msg.shape[1] != len(budget.costs) or level not in range(4):
        raise ValueError("incompatible protocol")

    def plans(seq):
        yield ()
        for a in budget.legal(seq):
            for tail in plans(seq + (a,)):
                yield (a,) + tail

    def key(node):
        a, c, m = node.stats
        return round(a - price[0] * c - price[1] * m, 13), -round(c, 13), -round(m, 13)

    def rec(ids, seq, lock=None):
        w = bank.w[ids]
        mass = w.sum()
        one = w @ bank.y[ids]
        pred = int(one > mass / 2)
        stop = Node(-1 - pred, (max(one, mass - one), 0.0, 0.0), {}, pred)
        if lock is None and level < 3 and (level < 2 or seq):
            return max((rec(ids, seq, p) for p in plans(seq)), key=key)
        moves = budget.legal(seq) if lock is None else lock[:1]
        best = stop
        for a in moves:
            if level == 2 and not seq and lock is None and a != 0:
                cand = max(
                    (rec(ids, seq, p) for p in plans(seq) if p and p[0] == a), key=key
                )
            else:
                values = bank.msg[ids, a]
                kids = {
                    int(v): rec(
                        ids[values == v], seq + (a,), None if lock is None else lock[1:]
                    )
                    for v in np.unique(values)
                }
                acc, c, m = map(sum, zip(*(child.stats for child in kids.values())))
                k, d = budget.costs[a]
                cand = Node(a, (acc, c + mass * k, m + mass * d), kids, pred)
            if level == 0 or key(cand) > key(best):
                best = cand
        return best

    return rec(np.flatnonzero(bank.w > 0), ())


def replay(tree, bank, budget):
    """Audit every visited path. Return correct, compute, communication and fallback."""
    out = np.empty((len(bank.y), 4))

    def visit(node, ids, seq):
        if node.act < 0:
            out[ids, 0] = bank.y[ids] == -1 - node.act
            out[ids, 1:3] = budget.spent(seq)
            out[ids, 3] = 0
            return
        a = node.act
        if a not in budget.legal(seq):
            raise ValueError("illegal replay")
        values = bank.msg[ids, a]
        for v in np.unique(values):
            sub = ids[values == v]
            if v in node.children:
                visit(node.children[v], sub, seq + (a,))
            else:
                out[sub, 0] = bank.y[sub] == (v % 2 if a else node.guess)
                out[sub, 1:3] = budget.spent(seq + (a,))
                out[sub, 3] = 1

    visit(tree, np.arange(len(bank.y)), ())
    return out


def frontier(points):
    """Indices maximizing accuracy and minimizing both costs. Retain ties."""
    x = np.array(points, float).reshape(-1, 3) * [-1, 1, 1]
    if not np.isfinite(x).all():
        raise ValueError("nonfinite objective")
    return [
        i
        for i, p in enumerate(x)
        if not np.any((x <= p + 1e-10).all(1) & (x < p - 1e-10).any(1))
    ]


def interval(delta):
    rng = np.random.default_rng(252)
    boot = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(np.mean(delta)), lo, hi


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
