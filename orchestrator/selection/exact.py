"""R1/R2. Check the threshold proof, historic grid, and three-expert envelope."""

import argparse
import csv
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np

from orchestrator.routing.model import Config, Protocol
from orchestrator.routing.planner import Planner

from .certificate import fallback, m, solve, threshold_certificate
from .core import Budget, fit, frontier, replay, world, write


def old_grid(root):
    base = replace(
        Config.read(root / "configs/base.json"), lambda_compute=0.0, lambda_comm=0.0
    )
    rows = list(csv.DictReader((root / "results/routing/tables/horizons.csv").open()))
    assert len(rows) == 198
    for r in rows:
        for h in (2, 3, 4):
            p = Planner(
                Protocol(
                    replace(
                        base,
                        horizon=h,
                        specialization=float(r["h"]),
                        shared_error=float(r["g"]),
                        communication=int(r["M"]),
                    )
                )
            )
            assert abs(p.evaluate(p.solve())["accuracy"] - float(r[f"H{h}_V1"])) < 1e-11
    return len(rows)


def formula(p, q):
    """Analytic values only for the symmetric three-expert family with no offset."""
    if not (0.5 <= p <= 1 and 0.5 <= q <= 1):
        raise ValueError("use a non-adversarial frame")
    locked = 0.55 + 0.4 * p + max(0.0, 0.05 * (1 - p) * q - 0.35 * p * (1 - q))
    return 0.32 + 2 * locked / 3, 0.32 + 2 * (0.55 + 0.4 * max(p, q)) / 3


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    print("rechecked original cells:", old_grid(Path(__file__).resolve().parents[2]))
    threshold_certificate()
    h = F(7, 40)
    cases = []
    for alpha, tau in product(
        (F(85, 100), F(90, 100)), (F(-1, 5), 0, F(1, 5), F(7, 10))
    ):
        row = [solve(h, m * m - h * h, alpha, H, tau=tau) for H in [2, 3, 4]]
        rule = fallback(h, alpha, tau)
        assert row[0] == row[1] == F("0.899625") and row[2] == max(rule, row[0])
        cases.append(
            {
                "alpha": float(alpha),
                "tau": float(tau),
                "H2": float(row[0]),
                "H3": float(row[1]),
                "H4": float(row[2]),
                "rule": float(rule),
            }
        )
    write(out / "dependence.csv", cases)
    rows = []
    for p, q, g, offset in product(
        (0.5, 0.65, 0.8, 0.9, 1.0),
        np.linspace(0.5, 1, 21),
        (0.0, 0.5, 1.0),
        (0.0, 0.03, -0.03),
    ):
        bank = world(q, p, offset=offset, shared=g)
        b = Budget()
        trees = [fit(bank, b, l) for l in range(4)]
        vals = [t.stats[0] for t in trees]
        short = fit(bank, replace(b, h=2)).stats[0]
        assert min(np.diff(vals)) > -1e-10 and vals[-1] >= short - 1e-10
        if offset == 0:
            np.testing.assert_allclose(vals[2:], formula(p, q), rtol=0, atol=1e-12)
            np.testing.assert_allclose(short, 0.82, rtol=0, atol=1e-12)
        for t in trees:
            assert np.allclose(bank.w @ replay(t, bank, b)[:, :3], t.stats)
        rows.append(
            dict(
                p=p,
                q=q,
                g=g,
                offset=offset,
                H2=short,
                **{f"S{l}": a for l, a in enumerate(vals)},
                **{f"C{l}": t.stats[1] for l, t in enumerate(trees)},
                **{f"M{l}": t.stats[2] for l, t in enumerate(trees)},
                gain=vals[3] - vals[2],
                necessary=max(short, vals[2]) <= 0.9 + 1e-10 < vals[3],
            )
        )
    write(out / "selection.csv", rows)
    print(len(rows), "cells, strict wins", sum(r["necessary"] for r in rows))
    budgets = []
    for mode in ("answer", "structured"):
        bank = world(0.95, 0.65, answers=mode == "answer")
        for c, k in product(range(2, 8), range(1, 6)):
            b = Budget(
                c, k, 3, ((1, 1), (2, 1 if mode == "answer" else 2), (2, 1), (2, 1))
            )
            points = []
            for l, price in product(
                range(4),
                [(0.0, 0.0), (0.02, 0.0), (0.0, 0.03), (0.01, 0.02), (0.05, 0.05)],
            ):
                t = fit(bank, b, l, price)
                acc, compute, comm = t.stats
                points.append(
                    {
                        "mode": mode,
                        "C": c,
                        "M": k,
                        "level": f"S{l}",
                        "pc": price[0],
                        "pm": price[1],
                        "accuracy": acc,
                        "compute": compute,
                        "communication": comm,
                    }
                )
            if c >= 4:
                points.append(
                    {
                        "mode": mode,
                        "C": c,
                        "M": k,
                        "level": "L",
                        "pc": 0.0,
                        "pm": 0.0,
                        "accuracy": 0.9,
                        "compute": 4,
                        "communication": 1,
                    }
                )
            good = frontier(
                [(r["accuracy"], r["compute"], r["communication"]) for r in points]
            )
            budgets.extend(dict(**r, front=i in good) for i, r in enumerate(points))
    write(out / "budget.csv", budgets)
    fixed = []
    for mode, l, target in product(
        ("answer", "structured"), ("S0", "S1", "S2", "S3", "L"), (0.8, 0.85, 0.9, 0.95)
    ):
        data = [
            r
            for r in budgets
            if r["mode"] == mode and r["level"] == l and r["accuracy"] >= target - 1e-10
        ]
        for kind, keys in [
            ("cap", ("C", "M")),
            ("actual", ("compute", "communication")),
        ]:
            pairs = sorted({(round(r[keys[0]], 9), round(r[keys[1]], 9)) for r in data})
            ids = frontier([(target, *x) for x in pairs])
            for i in ids or [None]:
                a, d = pairs[i] if i is not None else ("", "")
                fixed.append(
                    {
                        "mode": mode,
                        "level": l,
                        "target": target,
                        "kind": kind,
                        "reachable": bool(ids),
                        "compute": a,
                        "communication": d,
                    }
                )
    write(out / "fixed.csv", fixed)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out)
