"""Try complete binary prefixes for the fixed decision encoder and one known S3 tree."""

import argparse
import json
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path

from .p0_communication import DECISION, joint
from .r2_fixed_encoding import witnesses


def codebook(lengths):
    code, previous = 0, 0
    words = [""] * len(lengths)
    for n, symbol in sorted((n, s) for s, n in enumerate(lengths)):
        code <<= n - previous
        if code >= 2 ** n:
            raise ValueError("invalid prefix lengths")
        words[symbol] = f"{code:0{n}b}"
        code += 1
        previous = n
    return words


def replay(tree, rows, words):
    totals = [F(0)] * 3
    max_bits = 0
    for (y, *values), mass in rows.items():
        key, c, m, calls = tree, 0, 0, []
        while "call" in key:
            action = key["call"]
            assert action not in calls and (action != 0 or not calls)
            calls.append(action)
            symbol = values[action]
            c += 1 if action == 0 else 2
            m += len(words[symbol]) if action == 1 else 1
            assert c <= 5 and m <= 5 and len(calls) <= 3
            key = key["observed"][symbol]
        max_bits = max(max_bits, m)
        for j, v in enumerate((key["predict"] == y, c, m)):
            totals[j] += mass * v
    return totals, max_bits


def run(out):
    rows = joint(DECISION)
    trees = witnesses()
    records = []
    for lengths in ((2, 2, 2, 2), *sorted(set(permutations((1, 2, 3, 3))))):
        words = codebook(lengths)
        assert not any(b.startswith(a) for i, a in enumerate(words)
                       for j, b in enumerate(words) if i != j)
        totals, max_bits = replay(trees["adaptive"], rows, words)
        assert totals[:2] == [F(47, 50), F(13, 3)]
        fallback, _ = replay(trees["B_only"], rows, words)
        at_90 = [(65 * a + 12 * b) / 77 for a, b in zip(totals, fallback)]
        assert at_90[0] == F(9, 10)
        records.append(dict(words=words, lengths=lengths, hard_bits_used=max_bits,
                            adaptive=list(map(str, totals)), mixed_at_90=list(map(str, at_90))))
    best = min(records, key=lambda r: F(r["adaptive"][2]))
    out.mkdir(parents=True, exist_ok=False)
    payload = dict(scope="Only decision mapping 012233 and known S3 trees; not a global prefix frontier",
                   hard_caps=[5, 5, 3], stats_order=["accuracy", "compute", "bits"],
                   mixed_at_90_weights={"adaptive": "65/77", "B_only": "12/77"},
                   trees=trees, records=records, best=best)
    (out / "prefix-pilot.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(best)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out)
