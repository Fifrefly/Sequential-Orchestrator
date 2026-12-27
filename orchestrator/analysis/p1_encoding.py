"""Jointly optimize the local A encoder and S3 tree; all grid values are exact."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path

from orchestrator.selection.core import Budget, fit, world, write
from .p0_communication import DECISION, FULL, TARGET, Exact, joint, partitions

PS = tuple(map(F, ("0.5", "0.65", "0.8", "0.9", "0.95")))
QS = tuple(map(F, ("0.5", "0.6", "0.7", "0.8", "0.85", "0.9", "0.95", "1.0")))


def encode(raw, mapping):
    result = Counter()
    for (y, z, a, b, c), mass in raw.items():
        result[y, z, mapping[a], b, c] += mass
    return result


def solve(raw, mapping, c, m, bits):
    budget = Budget(c, m, 3, ((1, 1), (2, bits), (2, 1), (2, 1)))
    return Exact(encode(raw, mapping), budget).solve()[0]


def alphabet_optima(raw, maps, m):
    best = {}
    for mapping in maps:
        n = max(mapping) + 1
        bits = (n - 1).bit_length()
        # A is unreachable when its message alone exceeds the budget.
        if bits > m and n in best:
            continue
        accuracy = solve(raw, mapping, 5, m, bits)
        if n not in best or accuracy > best[n][0]:
            best[n] = accuracy, mapping
    return best


def minimum_requirements(by_cap, target, strict=False):
    # Width and alphabet size are different objectives: two encoders with
    # the same width can hit the target with different numbers of symbols.
    valid = [(m, n) for m, entries in by_cap.items() for n, (a, _) in entries.items()
             if a > target or (not strict and a == target)]
    return dict(min_total_bits=min((m for m, _ in valid), default=""),
                min_A_bits_any_cap=min(((n - 1).bit_length() for _, n in valid), default=""),
                **{f"min_symbols_M{cap}": min((n for m, n in valid if m == cap), default="")
                   for cap in (3, 4, 5)})


def run(out):
    maps = tuple(partitions(6, 6))
    assert len(maps) == len(set(maps)) == 203
    rows, sufficient, reliability = [], [], []
    for p, q in product(PS, QS):
        raw = joint(p=p, q=q)
        reference = solve(raw, FULL, 5, 5, 3)
        closed = F(8, 25) + F(2, 3) * (F(11, 20) + F(2, 5) * max(p, q))
        decision = solve(raw, DECISION, 5, 4, 2)
        assert reference == closed == decision
        assert abs(float(reference) - fit(world(float(q), float(p)), Budget(), 3).stats[0]) < 1e-12
        points = []
        alphabets = {}
        for m in range(6):
            by_symbols = alphabets[m] = alphabet_optima(raw, maps, m)
            prev = F(0)
            for bits in range(4):
                accuracy, symbols, mapping = max(
                    [(a, -n, e) for n, (a, e) in by_symbols.items() if n <= 2**bits],
                    key=lambda v: (v[0], v[1]),
                )
                n = -symbols
                assert prev <= accuracy <= reference
                prev = accuracy
                row = dict(p=float(p), q=float(q), C=5, M=m, H=3, A_max_bits=bits,
                           A_symbols=n, used_bits=(n - 1).bit_length(),
                           encoder="".join(map(str, mapping)), exact=accuracy,
                           accuracy=float(accuracy), reference=float(reference),
                           exact_shortfall=reference - accuracy, beats_L=accuracy > TARGET)
                points.append(row)
            assert points[-1]["exact"] == max(a for a, _ in by_symbols.values())
        rows.extend(points)
        for label, target, strict in (("full", reference, False),
                                      ("within_1pp", reference - F(1, 100), False),
                                      ("strictly_above_L", TARGET, True)):
            sufficient.append(dict(p=float(p), q=float(q), target=label, exact_target=target,
                                   **minimum_requirements(alphabets, target, strict),
                                   decision_at_M4=float(decision)))
    for p, m, width in product(PS, (3, 4, 5), (0, 1, 2, 3)):
        subset = [r for r in rows if (r["p"], r["M"], r["A_max_bits"]) == (float(p), m, width)]
        winning = [r["q"] for r in subset if r["beats_L"]]
        reliability.append(dict(p=float(p), M=m, A_max_bits=width,
                                first_q_on_grid=min(winning, default=""),
                                winning_grid_points=len(winning), tested_q=len(subset)))
    anchor = next(r for r in sufficient if (r["p"], r["q"], r["target"]) == (.65, .95, "full"))
    assert anchor["exact_target"] == F(47, 50) and anchor["min_total_bits"] == 4
    assert anchor["min_symbols_M4"] == 4 and anchor["min_A_bits_any_cap"] == 2
    write(out / "encoding-grid.csv", rows)
    write(out / "encoding-sufficiency.csv", sufficient)
    write(out / "encoding-reliability.csv", reliability)
    print(f"{len(PS)*len(QS)} channels, {len(rows)} exact endpoints, {len(reliability)} reliability slices")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
