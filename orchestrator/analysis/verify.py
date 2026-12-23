"""Check saved analysis tables by replay, LP dual bounds and paired item arithmetic."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from orchestrator.selection.core import world
from . import CASES, OUTPUT
from .run import SUITES, sources, outputs
from .theory import PARTS


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)


def check_theory(out):
    rows = read(out / "theory.csv")
    require(len(rows) == 24, "theory coverage")
    for r in rows:
        close(float(r["optimum"]) - float(r["value"]), sum(float(r[k]) for k in PARTS))
    for r in read(out / "local.csv"):
        group = [t for t in rows if all(t[k] == r[k] for k in ("case", "pc", "pm"))]
        vals = [float(t["value"]) for t in group]
        require(len(vals) == 4 and min(np.diff(vals)) >= -1e-9, "nested classes")
        # These six particular cases share an optimal D,A prefix for both levels.
        close(vals[3] - vals[2], float(r["feedback_value"]))
    for r in read(out / "conditional.csv"):
        close(
            float(r["correction"]) - float(r["harm"]) - 2 * float(r["pc"]) - float(r["pm"]),
            float(r["net"]),
        )
    return f"{len(rows)} exact policies"


def check_frontier(out):
    from .frontier import Frontier, matched

    cols = defaultdict(list)
    for col in read(out / "mixtures.csv"):
        cols[col["id"]].append(col)
    solvers = {
        (name, lev): Frontier(world(q, p), lev)
        for name, (p, q) in CASES.items()
        for lev in (2, 3)
    }
    rows = read(out / "frontier.csv")
    require(len(rows) == len(cols) == 612, "frontier coverage")
    lookup = {}
    max_gap = 0.0
    for r in rows:
        name, lev = r["case"], int(r["level"])
        solver = solvers[name, lev]
        caps = np.array([float(r[k]) for k in ("mean_c", "mean_m")])
        values = np.zeros(3)
        total = 0.0
        fields = ("accuracy", "compute", "communication")
        for col in cols[r["id"]]:
            w = float(col["weight"])
            require(w >= 0.0, "negative mixture weight")
            policy = np.array(solver.price(float(col["pc"]), float(col["pm"])))
            close(policy, [float(col[k]) for k in fields])
            total += w
            values += w * policy
        close(total, 1)
        close(values, [float(r[k]) for k in fields])
        require(np.all(values[1:] <= caps + 1e-9), "resource violation")
        prices = np.array([float(r[k]) for k in ("pc", "pm")])
        require(np.all(prices >= 0.0), "negative dual price")
        a, c, m = solver.price(*prices)
        upper = a + prices @ (caps - [c, m])
        close(upper, values[0])
        close(upper, float(r["upper"]))
        max_gap = max(max_gap, abs(upper - values[0]))
        lookup[name, lev, *caps] = values[0]
    for (name, level, c, m), value in lookup.items():
        other = lookup.get((name, 3, c, m), value)
        require(value <= other + 1e-9, "adaptive class smaller than locked class")
    for r in read(out / "equal-calls.csv"):
        vals = matched(solvers[r["case"], 2].bank, int(r["level"]) == 3)
        for k, v in vals.items():
            close(v, float(r[k]))
    return f"{len(rows)} certified LPs, maximum gap {max_gap:.2g}"


def check_attribution(out):
    from .attribution import environment

    rows = read(out / "attribution.csv")
    keys = ("case", "seed", "logged", "method")
    by_policy = defaultdict(list)
    for t in read(out / "nodes.csv"):
        by_policy[tuple(t[k] for k in keys)].append(t)
    require(len(rows) == len(by_policy) == 120, "training coverage")
    for r in rows:
        model = environment(r["case"])
        stats, nodes = model.losses(np.array(list(r["policy"]), int))
        for key, value in stats.items():
            close(value, float(r[key]))
        trace = by_policy[tuple(r[k] for k in keys)]
        for saved, node in zip(trace, nodes, strict=True):
            for field in ("history", "action"):
                require(saved[field] == node[field], "trace changed")
            close(
                [float(saved[k]) for k in ("mass", "value", "chosen", *PARTS)],
                [node[k] for k in ("mass", "value", "chosen", *PARTS)],
            )
    for summary in read(out / "losses.csv"):
        selected = [
            r for r in rows if all(r[k] == summary[k] for k in ("case", "logged", "method"))
        ]
        require({int(r["seed"]) for r in selected} == set(range(10)), "incomplete seeds")
        for field in ("accuracy", "loss", *PARTS):
            close(np.mean([float(r[field]) for r in selected]), float(summary[field]))
    return f"{len(rows)} policies, {sum(map(len, by_policy.values()))} visited history records"


def check_feedback(out):
    key = lambda r: (r["task"], r["first"], r["features"])
    items = defaultdict(list)
    for r in read(out / "items.csv.gz"):
        items[key(r)].append(r)
    metrics = read(out / "feedback.csv")
    require(len(metrics) == len(items) == 54, "feedback coverage")
    selected = {
        (r["source"], r["first"], r["features"]): r
        for r in read(out / "validation.csv")
        if r["selected"] == "1"
    }
    require(len(selected) == 33, "validation choices")
    for r in metrics:
        rows = items[key(r)]
        n = int(r["n"])
        require(n == len(rows) == len({t["uid"] for t in rows}), "missing/repeated item")
        model = selected[r["source"], r["first"], r["features"]]
        require(all(model[k] == r[k] for k in ("model", "threshold")), "unfrozen predictor")
        u, v, locked, pick, delta = (
            np.array([int(t[k]) for t in rows])
            for k in ("left_correct", "right_correct", "locked", "choose_left", "delta")
        )
        score = np.array([float(t["score"]) for t in rows])
        np.testing.assert_array_equal(pick, score > float(r["threshold"]))
        np.testing.assert_array_equal(delta, (u - v) * (pick - locked))
        close(
            [
                np.mean(delta),
                np.sum(delta > 0),
                np.sum(delta < 0),
                np.sum(locked != pick),
                np.mean((score - u + v) ** 2),
                np.mean((pick - locked) * score),
                np.mean(np.where(pick, u, v)),
            ],
            [
                float(r[k])
                for k in (
                    "delta",
                    "wins",
                    "losses",
                    "switches",
                    "mse",
                    "predicted_delta",
                    "accuracy",
                )
            ],
        )
        for field, cap in zip(
            ("compute", "communication"), (5, 6) if r["source"] == "reviews" else (15, 192)
        ):
            cost = [float(t[field]) for t in rows]
            require(max(cost) <= cap, "item exceeds cap")
            close(np.mean(cost), float(r[field]))
    for g in read(out / "groups.csv"):
        for side in ("left", "right"):
            close(float(g[side + "_fix"]) - float(g[side + "_harm"]), float(g[side + "_gain"]))
        close(float(g["left_gain"]) - float(g["right_gain"]), float(g["actual_d"]))
    return (
        f"{len(metrics)} feedback settings, {sum(map(len,items.values()))} paired item records"
    )


def verify(out, suites=SUITES):
    checks = dict(
        theory=check_theory,
        frontier=check_frontier,
        attribution=check_attribution,
        feedback=check_feedback,
    )
    for suite in suites:
        meta = json.loads((out / (suite + ".json")).read_text(encoding="utf8"))
        require(sources(suite) == meta["inputs"], f"{suite} source fingerprint")
        require(outputs(suite, out) == meta["outputs"], f"{suite} output fingerprint")
        print("PASS", checks[suite](out), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--suite", choices=list(SUITES), nargs="+", default=list(SUITES))
    args = cli.parse_args()
    verify(args.output, args.suite)
