"""Freeze and evaluate a last-expert replacement on the review prediction cache."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np

from orchestrator.selection.core import Bank, Budget, fit, replay, write
from .reviews import interval

BUDGET = Budget(5, 6, 4, ((1, 2),) + ((2, 2),) * 3)
PRICES = ((0.0, 0.0), (0.01, 0.0), (0.0, 0.01), (0.01, 0.01))
MODES = ("diagnosis", "answer", "structured")
THRESHOLDS = (0.0, 0.03, 0.06, 0.10, None)
MIN_SUPPORT = 10


@dataclass(frozen=True)
class Opportunity:
    diagnosis: int
    first: int
    message: int
    planned: int
    alternate: int

    def key(self, mode):
        context = (self.diagnosis, self.first, self.planned, self.alternate)
        return {
            "diagnosis": context,
            "answer": (*context, self.message % 2),
            "structured": (*context, self.message),
        }[mode]


def load(source, splits):
    parts = {split: [] for split in splits}
    items = set()
    with source.open(newline="") as f:
        for row in csv.DictReader(f):
            uid = row["item"]
            if uid in items:
                raise ValueError("duplicate review across prediction rows")
            items.add(uid)
            if row["split"] in parts:
                parts[row["split"]].append(
                    (uid, tuple(int(row[a]) for a in "DABC"), int(row["y"]))
                )
    if not all(parts.values()):
        raise ValueError("missing split")
    return parts


def bank(rows):
    return Bank.empirical([msg for _, msg, _ in rows], [label for _, _, label in rows])


def opportunity(tree, messages):
    if tree.act != 0:
        return None
    diagnosis = messages[0]
    first_call = tree.children.get(diagnosis)
    if first_call is None or first_call.act <= 0:
        return None
    first = first_call.act
    message = messages[first]
    next_call = first_call.children.get(message)
    if next_call is None or next_call.act <= 0:
        return None
    planned = next_call.act
    candidates = BUDGET.legal((0, first))
    if len(candidates) != 2 or planned not in candidates:
        raise ValueError("expected exactly two affordable last calls")
    (alternate,) = (a for a in candidates if a != planned)
    if BUDGET.legal((0, first, alternate)):
        raise ValueError("replacement must be a terminal call")
    return Opportunity(diagnosis, first, message, planned, alternate)


def fit_terminal(cases):
    votes = defaultdict(Counter)
    for op, (_, messages, label) in cases:
        for action in (op.planned, op.alternate):
            votes[op, action, messages[action]][label] += 1
    return {key: int(count[1] > count[0]) for key, count in votes.items()}


def correct(terminal, op, messages, label, action):
    value = messages[action]
    return int(terminal.get((op, action, value), value % 2) == label)


def replacement_gain(terminal, op, row):
    _, messages, label = row
    return correct(terminal, op, messages, label, op.alternate) - correct(
        terminal, op, messages, label, op.planned
    )


def estimate(cases):
    counts = {mode: Counter() for mode in MODES}
    totals = {mode: Counter() for mode in MODES}
    for parity in (0, 1):
        terminal = fit_terminal(cases[1 - parity :: 2])
        for op, row in cases[parity::2]:
            delta = replacement_gain(terminal, op, row)
            for mode in MODES:
                key = op.key(mode)
                counts[mode][key] += 1
                totals[mode][key] += delta
    return {
        mode: {key: (n, totals[mode][key] / n) for key, n in counts[mode].items()}
        for mode in MODES
    }


def prepare(source):
    parts = load(source, ("route", "valid"))
    train, validation = (bank(parts[split]) for split in ("route", "valid"))
    candidates = [(p, fit(train, BUDGET, 2, p)) for p in PRICES]
    prices, tree = max(
        candidates,
        key=lambda entry: tuple(
            replay(entry[1], validation, BUDGET).mean(0)[:3] * [1, -1, -1]
        ),
    )
    cases = []
    for row in sorted(parts["route"]):
        if (op := opportunity(tree, row[1])) is not None:
            cases.append((op, row))
    estimates = estimate(cases)
    terminal = fit_terminal(cases)
    valid_outcome, validation = measure(tree, terminal, parts["valid"])
    trials = []
    chosen = {}
    for mode in MODES:
        _, gains = predict(validation, estimates[mode], mode)
        choices = []
        for threshold in THRESHOLDS:
            mask = switch(gains, threshold)
            delta = valid_outcome[mask]
            choices.append((int(delta.sum()), -int(mask.sum())))
            trials.append(
                {
                    "mode": mode,
                    "threshold": threshold if threshold is not None else "never",
                    "switches": int(mask.sum()),
                    "corrections": int((delta > 0).sum()),
                    "induced_errors": int((delta < 0).sum()),
                    "net": int(delta.sum()),
                }
            )
        selected = max(range(len(choices)), key=lambda i: (*choices[i], i))
        chosen[mode] = THRESHOLDS[selected]
        for i, trial in enumerate(trials[-len(choices) :]):
            trial["selected"] = i == selected
    frozen = {
        "development_rows_sha256": sha256(json.dumps(parts).encode()).hexdigest(),
        "implementation_sha256": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__),
                Path(__file__).parents[1] / "selection/core.py",
                Path(__file__).with_name("reviews.py"),
            )
        },
        "budget": [BUDGET.c, BUDGET.m],
        "baseline_prices": list(prices),
        "minimum_training_support": MIN_SUPPORT,
        "thresholds": chosen,
    }
    return tree, terminal, estimates, frozen, trials


def measure(tree, terminal, rows):
    baseline = replay(tree, bank(rows), BUDGET)
    cases = {}
    delta = np.zeros(len(rows), dtype=int)
    for i, row in enumerate(rows):
        _, messages, label = row
        if (op := opportunity(tree, messages)) is None:
            continue
        cases[i] = op
        if correct(terminal, op, messages, label, op.planned) != baseline[i, 0]:
            raise ValueError("reference branch deviates from frozen S2")
        delta[i] = replacement_gain(terminal, op, row)
    return delta, (baseline, cases)


def predict(measurement, estimates, mode):
    baseline, cases = measurement
    support = np.zeros(len(baseline), dtype=int)
    gains = np.full(len(baseline), np.nan)
    for i, op in cases.items():
        n, mean = estimates.get(op.key(mode), (0, 0.0))
        support[i] = n
        if n >= MIN_SUPPORT:
            gains[i] = mean
    return support, gains


def switch(gains, threshold):
    return gains > (np.inf if threshold is None else threshold)


def evaluate(tree, terminal, estimates, frozen, parts):
    summary = []
    prefixes = []
    for split, rows in parts.items():
        delta, measurement = measure(tree, terminal, rows)
        baseline, cases = measurement
        outcomes = {}
        for mode in MODES:
            _, gains = predict(measurement, estimates[mode], mode)
            for variant, threshold in (
                ("frozen", frozen["thresholds"][mode]),
                ("zero", 0.0),
            ):
                mask = switch(gains, threshold)
                outcomes[mode, variant] = (delta * mask, mask, gains, threshold)
        for (mode, variant), (added, mask, gains, threshold) in outcomes.items():
            reference = (
                outcomes["answer", "frozen"][0]
                if (mode, variant) == ("structured", "frozen")
                else None
            )
            increment = (
                interval(added - reference) if reference is not None else ("", "", "")
            )
            mean, low, high = interval(added)
            summary.append(
                {
                    "split": split,
                    "mode": mode,
                    "threshold_rule": variant,
                    "threshold": threshold if threshold is not None else "never",
                    "n": len(rows),
                    "opportunities": len(cases),
                    "supported": int(np.isfinite(gains).sum()),
                    "switches": int(mask.sum()),
                    "corrections": int((added > 0).sum()),
                    "induced_errors": int((added < 0).sum()),
                    "S2_accuracy": baseline[:, 0].mean(),
                    "accuracy": baseline[:, 0].mean() + mean,
                    "delta": mean,
                    "lo": low,
                    "hi": high,
                    "delta_vs_answer": increment[0],
                    "lo_vs_answer": increment[1],
                    "hi_vs_answer": increment[2],
                    "compute": baseline[:, 1].mean(),
                    "communication": baseline[:, 2].mean(),
                }
            )
        by_prefix = defaultdict(list)
        for i, op in cases.items():
            by_prefix[op].append(i)
        for op, ids in sorted(
            by_prefix.items(), key=lambda entry: entry[0].key("structured")
        ):
            change = delta[ids]
            out = {
                "split": split,
                "diagnosis": op.diagnosis,
                "first": "DABC"[op.first],
                "first_answer": op.message % 2,
                "high_confidence": op.message // 2,
                "planned": "DABC"[op.planned],
                "alternate": "DABC"[op.alternate],
                "n": len(ids),
                "observed_corrections": int((change > 0).sum()),
                "observed_induced_errors": int((change < 0).sum()),
                "observed_gain": change.mean(),
            }
            for mode in MODES:
                n, gain = estimates[mode].get(op.key(mode), (0, 0.0))
                out[f"{mode}_training_n"] = n
                out[f"{mode}_predicted_gain"] = gain if n else ""
            prefixes.append(out)
    return summary, prefixes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "evaluate"))
    parser.add_argument("joint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tree, terminal, estimates, frozen, trials = prepare(args.joint)
    config = args.out / "frozen.json"
    if args.phase == "freeze":
        args.out.mkdir(exist_ok=True, parents=True)
        with config.open("x") as f:
            json.dump(frozen, f, indent=2)
            f.write("\n")
        write(args.out / "validation.csv", trials)
        return
    if json.loads(config.read_text()) != frozen:
        raise ValueError("development data or rule changed after freeze")
    parts = load(args.joint, ("valid", "test", "ood"))
    summary, prefixes = evaluate(tree, terminal, estimates, frozen, parts)
    write(args.out / "summary.csv", summary)
    write(args.out / "prefixes.csv", prefixes)


if __name__ == "__main__":
    main()
