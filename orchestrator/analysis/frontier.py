"""Resource-matched accuracy. LP columns are entire legal deterministic policy trees."""

from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import linprog

from orchestrator.selection.core import Budget, fit, replay, world, write
from . import CASES

TOL = 1e-9


class Frontier:
    def __init__(self, bank, level, budget=Budget()):
        self.bank, self.level, self.budget = bank, level, budget
        self.price = lru_cache(None)(self._price)
        # A no-call policy keeps even the origin feasible.
        self.columns = [(0.0, 0.0), (1.0, 1.0)]
        if self.price(1.0, 1.0)[1:] != (0.0, 0.0):
            raise ValueError("expected free stopping to be feasible")

    def _price(self, pc, pm):
        tree = fit(self.bank, self.budget, self.level, (pc, pm))
        audit = self.bank.w @ replay(tree, self.bank, self.budget)
        np.testing.assert_allclose(audit, (*tree.stats, 0), atol=1e-12, rtol=0)
        return tuple(float(v) for v in tree.stats)

    def solve(self, c, m):
        """Dual nonnegative resource prices give a bound over every tree via exact DP."""
        if min(c, m) < 0:
            raise ValueError("negative expected budget")
        while True:
            columns = np.array([self.price(*p) for p in self.columns])
            result = linprog(
                -columns[:, 0],
                A_ub=columns[:, 1:].T,
                b_ub=[c, m],
                A_eq=np.ones((1, len(columns))),
                b_eq=[1],
                method="highs",
                options={
                    "dual_feasibility_tolerance": 1e-10,
                    "primal_feasibility_tolerance": 1e-10,
                },
            )
            if not result.success:
                raise RuntimeError(result.message)
            price = tuple(np.maximum(0.0, -result.ineqlin.marginals))
            a, k, d = self.price(*price)
            upper = a + price[0] * (c - k) + price[1] * (m - d)
            acc, compute, comm = result.x @ columns
            if upper - acc <= TOL:
                if (
                    upper < acc - TOL
                    or compute > c + TOL
                    or comm > m + TOL
                    or abs(result.x.sum() - 1) > TOL
                    or result.x.min() < -TOL
                ):
                    raise ArithmeticError("invalid primal or dual solution")
                mixture = [
                    (w, *self.columns[i], *columns[i]) for i, w in enumerate(result.x) if w > 0
                ]
                return (
                    dict(
                        accuracy=acc,
                        compute=compute,
                        communication=comm,
                        pc=price[0],
                        pm=price[1],
                        upper=upper,
                        gap=upper - acc,
                    ),
                    mixture,
                )
            if price in self.columns:
                raise ArithmeticError("pricing stalled")
            self.columns.append(price)


def matched(bank, dynamic):
    """Same D,A prefix. Stop on easy. Mandatory third call on every hard item."""
    z, a, b, c = bank.msg.T
    hard = a >= 2

    # Optimize the next identity within public groups. In both classes the
    # final answer can use all paid messages, including the first one.
    def correct_mass(mask, last):
        seen = np.column_stack([z, a, last])[mask]
        _, group = np.unique(seen, axis=0, return_inverse=True)
        w = bank.w[mask]
        yes = np.bincount(group, weights=w * bank.y[mask])
        return np.maximum(yes, np.bincount(group, weights=w) - yes).sum()

    acc = correct_mass(~hard, np.zeros_like(a))
    key = z * 6 + a if dynamic else z
    for k in np.unique(key[hard]):
        mask = hard & (key == k)
        acc += max(correct_mass(mask, b), correct_mass(mask, c))
    rate = bank.w @ hard
    return dict(accuracy=acc, compute=3 + 2 * rate, communication=3 + rate, continue_rate=rate)


def run(out):
    points, weights, fixed = [], [], []
    for case, (p, q) in CASES.items():
        bank = world(q, p)
        locked = fit(bank, Budget(), 2).stats
        caps = [("S2", *locked[1:]), ("L", 4.0, 1.0), ("full", 5.0, 4.0)]
        caps.extend(
            ("grid", c, m)
            for c, m in product(
                (0.0, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 5.0),
                (0.0, 1.0, 2.0, 2.5, 3.0, 3.25, 3.5, 3.75, 4.0),
            )
        )
        for level in (2, 3):
            solver = Frontier(bank, level)
            for label, c, m in caps:
                val, mixture = solver.solve(c, m)
                idx = len(points)
                points.append(
                    dict(id=idx, case=case, level=level, cap=label, mean_c=c, mean_m=m, **val)
                )
                for w, pc, pm, a, k, d in mixture:
                    weights.append(
                        dict(
                            id=idx,
                            weight=w,
                            pc=pc,
                            pm=pm,
                            accuracy=a,
                            compute=k,
                            communication=d,
                        )
                    )
            fixed.append(dict(case=case, level=level, **matched(bank, level == 3)))
    write(out / "frontier.csv", points)
    write(out / "mixtures.csv", weights)
    write(out / "equal-calls.csv", fixed)
