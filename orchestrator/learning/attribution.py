"""How much of the DDQN loss is recoverable by changing terminal guesses only?"""

import argparse
import csv
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Budget, fit, world, write
from orchestrator.learning.ddqn import SEEN, State, greedy, train


def loss_components(w, bank, budget):
    n = len(bank.y)
    s = State.initial([budget] * n)
    active = np.ones(n, bool)
    pred = np.full(n, -1)
    first = None
    for _ in range(4):
        a = greedy(w, s.observe(), s.mask())
        if first is None:
            first = "DABC01"[a[0]]
        end = (a >= 4) & active
        pred[end] = a[end] - 4
        active[end] = False
        if not active.any():
            break
        s.step(np.where(active, a, 4), bank.msg)
    assert (pred >= 0).all()
    # Group by whole public trajectory; condition using the true simulation
    # distribution only for post-hoc diagnosis. Not a trainable policy.
    _, idx = np.unique(s.observe(), axis=0, return_inverse=True)
    mass = [np.bincount(idx, weights=bank.w * (bank.y == y)) for y in [0, 1]]
    oracle = np.maximum(*mass).sum()
    acc = bank.w @ (bank.y == pred)
    opt = fit(bank, Budget(*budget)).stats[0]
    assert acc <= oracle + 1e-10 and oracle <= opt + 1e-10
    return {
        "first": first,
        "accuracy": acc,
        "diagnosis": bank.w @ s.used[:, 0],
        "bayes_terminal": oracle,
        "terminal_loss": oracle - acc,
        "routing_loss": opt - oracle,
        "dp": opt,
    }


def run(path):
    bank = world(0.95, 0.65)
    valid = bank.sample(1000, np.random.default_rng(401))
    with (path / "learning.csv").open() as f:
        reference = {
            (r["method"], int(r["seed"])): float(r["accuracy"])
            for r in csv.DictReader(f)
            if (r["domain"], r["C"], r["M"], r["pool"]) == ("iid", "5", "4", "4000")
            and float(r["price_c"]) == float(r["price_m"]) == 0
        }
    data = []
    for seed in range(5):
        pool = bank.sample(4000, np.random.default_rng(seed + 1000))
        for method, buds in [("independent", [(5, 4)]), ("shared", SEEN)]:
            w, _, _ = train(pool, valid, buds, seed + 73, 768 * len(buds))
            row = loss_components(w, bank, (5, 4))
            np.testing.assert_allclose(
                row["accuracy"], reference[method, seed], atol=1e-10, rtol=0
            )
            data.append(dict(method=method, seed=seed, **row))
    write(path / "attribution.csv", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    run(p.parse_args().results)
