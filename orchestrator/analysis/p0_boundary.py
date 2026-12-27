"""Minimum mean resource with separate per-path caps and global DP dual bounds."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from orchestrator.selection.core import Budget, fit, world, write
from .frontier import Frontier
from .p0_communication import Exact, TARGET, joint

TOL = 1e-9


def payoff(stats, axis, alpha, beta):
    return alpha * stats[0] - beta * stats[3 - axis] - stats[axis]


def price(exact, axis, alpha, beta):
    return exact.solve(alpha, *(1 if j == axis else beta for j in (1, 2)))


def seed(frontier, prices, rows):
    budget = frontier.budget
    root = fit(frontier.bank, budget, frontier.level, prices)
    a = c = m = F(0)
    for (y, *msg), w in rows.items():
        node, seq = root, ()
        while node.act >= 0:
            assert node.act in budget.legal(seq)
            seq = (*seq, node.act)
            node = node.children[msg[node.act]]
        dc, dm = budget.spent(seq)
        a += w * (y == -1 - node.act)
        c += w * dc
        m += w * dm
    return a, c, m


def inverse(frontier, exact, seeds, axis, target, cap):
    other = 3 - axis
    limits = (5, cap) if axis == 1 else (cap, 4)
    maximum, mixture = frontier.solve(*limits)
    pc, pm = (F(str(maximum[k])) for k in ("pc", "pm"))
    a, c, m = exact.solve(1, pc, pm)
    ceiling = float(a + pc * (limits[0] - c) + pm * (limits[1] - m))
    assert -TOL <= ceiling - maximum["accuracy"] <= TOL
    result = dict(accuracy_ceiling=ceiling)
    if ceiling < float(target) - TOL:
        return dict(status="infeasible", **result), []
    columns = list(dict.fromkeys(seeds((pc, pm)) for _, pc, pm, *_ in mixture))
    while True:
        x = np.array(columns, dtype=float)
        lp = linprog(
            x[:, axis], A_ub=[-x[:, 0], x[:, other]], b_ub=[-float(target), float(cap)],
            A_eq=np.ones((1, len(x))), b_eq=[1], method="highs",
            options={"primal_feasibility_tolerance": 1e-10,
                     "dual_feasibility_tolerance": 1e-10},
        )
        if not lp.success:
            raise ArithmeticError(lp.message)
        alpha, beta = (F(str(max(0., -v))) for v in lp.ineqlin.marginals)
        tree = price(exact, axis, alpha, beta)
        lower = float(alpha * target - beta * cap - payoff(tree, axis, alpha, beta))
        achieved = lp.x @ x
        gap = achieved[axis] - lower
        if gap <= TOL:
            assert (gap >= -TOL and achieved[0] >= float(target) - TOL
                    and achieved[other] <= float(cap) + TOL)
            # Cross-check the reversed objective with the existing forward LP.
            costs = [float(cap), float(cap)]
            costs[axis - 1] = achieved[axis]
            assert frontier.solve(*costs)[0]["accuracy"] >= float(target) - TOL
            return dict(status="optimal", **result, minimum=achieved[axis],
                        accuracy=achieved[0], mean_c=achieved[1], mean_m=achieved[2],
                        alpha=float(alpha), beta=float(beta), dual_lower=lower, gap=gap), [
                            (w, col) for w, col in zip(lp.x, columns) if w > 0]
        if tree in columns:
            raise ArithmeticError("pricing stalled")
        columns.append(tree)


def certificate(axis, target, cap, result, mixture, exact):
    alpha, beta = (F(result[k]).limit_denominator(100_000) for k in ("alpha", "beta"))
    terms = [(F(w).limit_denominator(100_000), col) for w, col in mixture]
    stats = tuple(sum(w * col[j] for w, col in terms) for j in range(3))
    score = payoff(price(exact, axis, alpha, beta), axis, alpha, beta)
    assert sum(w for w, _ in terms) == 1 and all(w > 0 for w, _ in terms)
    assert stats[0] == target and stats[3 - axis] <= cap
    assert all(payoff(col, axis, alpha, beta) == score for _, col in terms)
    assert stats[axis] == alpha * target - beta * cap - score
    return dict(target=str(target), other_cap=str(cap), accuracy=str(stats[0]),
                compute=str(stats[1]), communication=str(stats[2]), alpha=str(alpha),
                beta=str(beta), max_payoff=str(score),
                mixture=[dict(weight=str(w), stats=list(map(str, col))) for w, col in terms])


def run(out):
    hard = Budget()
    raw = joint()
    exact = Exact(raw, hard)
    frontier = Frontier(world(.95, .65), 3, hard)
    seeds = lru_cache(None)(lambda prices: seed(frontier, prices, raw))
    rows, certs, weights = [], {}, []
    targets = tuple(map(F, ("0.5", "0.75", "0.82", "0.8635", "0.9", "0.92", "0.94")))
    for axis, name, caps in (
        (1, "compute", ("1", "2", "3", "3.25", "3.5", "3.75", "4")),
        (2, "communication", ("2", "3", "3.75", "4", "4.25", "4.5", "5")),
    ):
        for target, cap in product(targets, map(F, caps)):
            row, mix = inverse(frontier, exact, seeds, axis, target, cap)
            idx = len(rows)
            rows.append(dict(id=idx, objective=name, target=float(target), other_cap=float(cap),
                             **dict.fromkeys(("minimum", "accuracy", "mean_c", "mean_m",
                                              "alpha", "beta", "dual_lower", "gap"), ""),
                             ) | row)
            for w, (a, c, m) in mix:
                weights.append(dict(id=idx, weight=w, accuracy=a, compute=c, communication=m))
            if target == TARGET and cap == 4:
                certs[name] = certificate(axis, target, cap, row, mix, exact)
    assert certs["communication"]["communication"] == "751/231"
    assert certs["communication"]["compute"] == "131/33"
    assert certs["compute"]["compute"] == "43/11"
    assert certs["compute"]["communication"] == "37/11"
    for name, slope, intercept in (("compute", F(33, 350), F(93, 175)),
                                    ("communication", F(77, 800), F(1409, 2400))):
        check = certs[name]
        assert F(check["beta"]) == 0
        assert 1 / F(check["alpha"]) == slope
        assert F(check["max_payoff"]) * slope == intercept
    write(out / "mean-boundaries.csv", rows)
    write(out / "mean-mixtures.csv", weights)
    (out / "mean-certificates.json").write_text(json.dumps(certs, indent=2) + "\n")
    n = sum(r["status"] == "optimal" for r in rows)
    gap = max(r["gap"] for r in rows if r["status"] == "optimal")
    print(f"Verified {len(rows)} inverse LP points: {n} feasible, maximum gap {gap:.2g}")
    for name, cert in certs.items():
        print(name, cert)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out)
