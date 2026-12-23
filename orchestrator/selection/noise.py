"""Exact sensitivity to errors in the three-expert easy-question signal."""

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from .core import Bank, Budget, fit, world, write


def corrupt(bank, rate):
    original = bank.msg[:, 1] // 2
    transitions = np.zeros((3, 3))
    transitions[0] = [1 - rate, rate / 2, rate / 2]
    transitions[1] = [rate, 1 - rate, 0]
    transitions[2] = [rate, 0, 1 - rate]
    messages = np.repeat(bank.msg, 3, axis=0)
    messages[:, 1] = messages[:, 1] % 2 + 2 * np.tile(np.arange(3), len(bank.y))
    mass = (bank.w[:, None] * transitions[original]).ravel()
    support = mass > 0
    return Bank(messages[support], np.repeat(bank.y, 3)[support], mass[support])


def run(output):
    data = []
    for q in (0.8, 0.95, 1.0):
        for p in (0.5, 0.65, 0.8, 0.95):
            source = world(q, p)
            for rate in (0.0, 0.05, 0.1, 0.2, 0.3):
                bank = corrupt(source, rate)
                estimates = [fit(bank, Budget(), level).stats[0] for level in range(4)]
                short = fit(bank, Budget(h=2)).stats[0]
                if any(a > b + 1e-10 for a, b in pairwise(estimates)):
                    raise ValueError("Policy family nesting was violated")
                data.append(
                    {
                        "q": q,
                        "p": p,
                        "difficulty_error": rate,
                        **{f"S{i}": result for i, result in enumerate(estimates)},
                        "short": short,
                        "switch_delta": estimates[3] - estimates[2],
                        "both_necessary_to_beat_90": short <= 0.9 + 1e-10
                        and estimates[2] <= 0.9 + 1e-10 < estimates[3],
                    }
                )
    write(output, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output already exists")
    run(args.out)
