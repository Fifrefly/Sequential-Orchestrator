"""Certify inverse mean budgets within a single fixed, physically priced encoder."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
import json
from pathlib import Path

from orchestrator.selection.core import Budget, world, write
from .frontier import Frontier
from .p0_boundary import certificate, inverse, seed
from .p0_communication import DECISION, Exact, TARGET, joint, partitions
from .p1_encoding import encode

PRICES = {"compute": F(33, 325), "communication": F(77, 800)}
UPPER = {"compute": F(1, 2), "communication": F(1409, 2400)}
MINIMUM = {"compute": F(130, 33), "communication": F(751, 231)}


def setup(mapping):
    bits = max(mapping).bit_length()
    budget = Budget(5, 4, 3, ((1, 1), (2, bits), (2, 1), (2, 1)))
    raw = encode(joint(), mapping)
    return budget, raw, Exact(raw, budget)


def priced_bound(exact, axis):
    c, m = (PRICES["compute"], 0) if axis == "compute" else (0, PRICES["communication"])
    a, k, d = exact.solve(1, c, m)
    return a - c * k - m * d


def witnesses():
    def terminal(y):
        return dict(predict=y)

    def expert(a):
        return dict(call=a, observed={v: terminal(v) for v in (0, 1)})

    adaptive = dict(call=0, observed={
        z: dict(call=1, observed={0: terminal(0), 1: terminal(1),
                                  2: expert(2 + z), 3: expert(3 - z)}) for z in (0, 1)
    })
    return dict(adaptive=adaptive, guess=terminal(0), B_only=expert(2))


def replay_exact(tree, raw, budget):
    a = c = m = F(0)
    for (y, *values), mass in raw.items():
        node, past = tree, ()
        while "call" in node:
            step = node["call"]
            if step not in budget.legal(past):
                raise ValueError("witness uses an unpaid or infeasible action")
            past += (step,)
            node = node["observed"][values[step]]
        a += mass * (node["predict"] == y)
        k, d = budget.spent(past)
        c += mass * k
        m += mass * d
    return a, c, m


def run(out):
    mappings = tuple(partitions(6, 6))
    assert len(mappings) == 203
    rows, certs = [], {}
    for enc in mappings:
        label = "".join(map(str, enc))
        budget, raw, exact = setup(enc)
        acc = exact.solve()[0]
        costs = {}
        for name in PRICES:
            upper = priced_bound(exact, name)
            costs[f"{name}_support"] = upper
            costs[f"min_{name}"] = ""
            costs[f"{name}_status"] = "excluded-by-hard-accuracy"
        if acc >= TARGET:
            # A fixed encoder with a smaller hard accuracy ceiling cannot
            # hit the target under any mixture, regardless of average budgets.
            assert all(costs[f"{k}_support"] <= UPPER[k] for k in PRICES)
            bank = world(.95, .65)
            bank.msg[:, 1] = [enc[v] for v in bank.msg[:, 1]]
            frontier = Frontier(bank, 3, budget)
            seeds = lru_cache(None)(lambda prices: seed(frontier, prices, raw))
            for axis, name in enumerate(PRICES, 1):
                result, mix = inverse(frontier, exact, seeds, axis, TARGET, F(4))
                costs[f"{name}_status"] = result["status"]
                if result["status"] == "optimal":
                    check = certificate(axis, TARGET, F(4), result, mix, exact)
                    costs[f"min_{name}"] = check[name]
                    assert F(check[name]) >= MINIMUM[name]
                    certs[f"{label}/{name}"] = check
        rows.append(dict(encoder=label, symbols=max(enc)+1, A_bits=max(enc).bit_length(),
                         hard_exact_accuracy=acc, target_possible=acc >= TARGET, **costs))
    eligible = [r for r in rows if r["target_possible"]]
    assert len(eligible) == 5
    assert all(max(r[f"{k}_support"] for r in eligible) == UPPER[k] for k in PRICES)
    assert any(r["compute_support"] > UPPER["compute"] for r in rows if not r["target_possible"])

    budget, raw, _ = setup(DECISION)
    trees = witnesses()
    triplets = {k: replay_exact(tree, raw, budget) for k, tree in trees.items()}
    mixtures = {"compute": {"adaptive": F(10, 11), "guess": F(1, 11)},
                "communication": {"adaptive": F(65, 77), "B_only": F(12, 77)}}
    for axis, (name, weights) in enumerate(mixtures.items(), 1):
        stats = tuple(sum(w * triplets[k][j] for k, w in weights.items()) for j in range(3))
        assert sum(weights.values()) == 1 and stats[0] == TARGET
        assert stats[3 - axis] <= 4 and stats[axis] == MINIMUM[name]
        assert F(certs[f"012233/{name}"][name]) == stats[axis]
    write(out / "fixed-encoding-boundaries.csv", rows)
    payload = dict(
        scope="Encoder fixed across all items; randomization only among trees for that encoder",
        eligible=[r["encoder"] for r in eligible], chosen="012233",
        hard_caps=[5, 4, 3], message_bits=[1, 2, 1, 1],
        support_slope={k: str(v) for k, v in PRICES.items()},
        support_upper={k: str(v) for k, v in UPPER.items()},
        exact_limits={k: str(v) for k, v in MINIMUM.items()},
        trees=trees, tree_stats={k: list(map(str, v)) for k, v in triplets.items()},
        explicit_mixtures={k: {name: str(w) for name, w in v.items()} for k, v in mixtures.items()},
        inverse_certificates=certs,
    )
    (out / "fixed-encoding-certificates.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Certified {len(rows)} fixed encoders; {len(eligible)} eligible; exact limits {MINIMUM}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
