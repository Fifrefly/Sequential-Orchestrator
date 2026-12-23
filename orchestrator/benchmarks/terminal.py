"""Factorial replay of adaptive second calls and calibrated terminal decisions."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np

from orchestrator.selection.core import interval, write
from .llm_evaluation import bundle
from .llm_policy import COMPUTE
from .answer_order import extracted

ROLES = "ABC"
MODES = ("basic", "rich")
RULES = ("vote", "calibrated")


def ridge(x, y, penalty=2.0):
    reg = np.eye(x.shape[1]) * penalty
    reg[0, 0] = 1e-8
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def diagnostic(item, record):
    choices = item["choices"]
    explanation = record["reason"]
    if not choices:
        return extracted(explanation)
    labels = "".join(re.escape(label) for label in choices if len(label) == 1)
    search = (
        re.findall(
            r"\b(?:final answer|correct answer|answer|option)\s*(?:is\s*)?[:=]?\s*(["
            + labels
            + r"])\b",
            explanation,
        )
        if labels
        else []
    )
    return search[-1] if search else None


class Data:
    def __init__(self, items, gold, blind, threshold):
        self.items = items
        self.gold = np.asarray([gold[q["uid"]] for q in items], dtype=object)
        self.answers = np.empty((len(items), 3), dtype=object)
        self.sizes = np.empty((len(items), 3, 2), dtype=int)
        self.inputs = np.zeros((len(items), 3, 6))
        for i, item in enumerate(items):
            for j, role in enumerate(ROLES):
                record = blind[role][item["uid"]]
                a = record["answer"]
                if a is not None and len(a.encode()) > 20:
                    a = None
                self.answers[i, j] = a
                conf = round(100 * record["confidence"]) if a is not None else -1
                length_bin = min(15, len(record["reason"].encode()) // 32)
                d = diagnostic(item, record)
                agreement = -1 if d is None else int(d == a)
                basic = [a, int(conf >= 80)]
                rich = [a, conf, length_bin, agreement]
                for k, message in enumerate((basic, rich)):
                    size = len(json.dumps(message, separators=(",", ":")).encode())
                    if size > 48:
                        raise ValueError("Per-expert communication cap exceeded")
                    self.sizes[i, j, k] = size
                self.inputs[i, j] = [
                    a is not None,
                    conf >= 80,
                    conf / 100,
                    length_bin / 15,
                    agreement >= 0,
                    agreement == 1,
                ]
        self.correct = self.answers == self.gold[:, None]
        self.prior = np.column_stack(
            (np.ones(len(items)), [len(i["stem"].split()) > threshold for i in items])
        )

    def public(self, role, mode):
        return self.inputs[:, role, : 2 if mode == "basic" else 6]

    def route_x(self, mode):
        feedback = self.public(0, mode)
        return np.column_stack((self.prior, feedback, self.prior[:, 1:] * feedback))

    def terminal_x(self, role, other, mode):
        a, b = self.public(role, mode), self.public(other, mode)
        return np.column_stack((self.prior, a, b, a * b))


def terminal_predictor(data, ids, mode, rule):
    if rule == "vote":
        rank = np.argsort(-data.correct[ids].mean(0), kind="stable")
        return rank.tolist(), {}
    fits = {
        (a, b): ridge(data.terminal_x(a, b, mode)[ids], data.correct[ids, a])
        for a, b in ((0, 1), (0, 2), (1, 0), (2, 0))
    }
    return None, fits


def pairs(data, mode, fit):
    ranking, coefs = fit
    out = []
    for second in (1, 2):
        a, b = data.answers[:, 0], data.answers[:, second]
        if ranking is None:
            score_a = data.terminal_x(0, second, mode) @ coefs[0, second]
            score_b = data.terminal_x(second, 0, mode) @ coefs[second, 0]
            choose_b = score_b > score_a
        else:
            choose_b = ranking.index(second) < ranking.index(0)
        pick = (b != None) & ((a == None) | choose_b)
        out.append(np.where(pick, b, a))
    return np.column_stack(out)


def run(root, output):
    items_train, gt, bt, _ = bundle(root, "train")
    items_dev, gd, bd, _ = bundle(root, "dev")
    items_test, ge, be, _ = bundle(root, "test")
    rows = []
    details = []
    terminal_rows = []
    for task in items_test:
        source = "ARC-Challenge" if task == "ARC-Easy" else task
        threshold = np.median([len(i["stem"].split()) for i in items_train[source]])
        tr = Data(items_train[source], gt, bt, threshold)
        dev = Data(items_dev[source], gd, bd, threshold)
        test = Data(items_test[task], ge, be, threshold)
        ix = np.arange(len(tr.items))
        for mode_i, mode in enumerate(MODES):
            paired_vote = None
            for rule in RULES:
                cross = np.empty((len(ix), 2), dtype=object)
                for fold in range(4):
                    hold = ix % 4 == fold
                    fit = terminal_predictor(tr, ix[~hold], mode, rule)
                    cross[hold] = pairs(tr, mode, fit)[hold]
                success = cross == tr.gold[:, None]
                gain = success[:, 0].astype(float) - success[:, 1]
                no_feedback = ridge(tr.prior, gain)
                with_feedback = ridge(tr.route_x(mode), gain)
                fit = terminal_predictor(tr, ix, mode, rule)
                dev_pair, test_pair = pairs(dev, mode, fit), pairs(test, mode, fit)
                if rule == "vote":
                    paired_vote = test_pair == test.gold[:, None]
                else:
                    for j, expert in enumerate("BC"):
                        delta = (test_pair[:, j] == test.gold).astype(
                            int
                        ) - paired_vote[:, j]
                        change, low, high = interval(delta)
                        terminal_rows.append(
                            {
                                "task": task,
                                "message": mode,
                                "path": "A" + expert,
                                "n": len(delta),
                                "vote_correct": int(paired_vote[:, j].sum()),
                                "calibrated_correct": int(
                                    (test_pair[:, j] == test.gold).sum()
                                ),
                                "delta": change,
                                "lower": low,
                                "upper": high,
                                "wins": int((delta > 0).sum()),
                                "losses": int((delta < 0).sum()),
                            }
                        )
                policies = {}
                for adaptive in (False, True):
                    beta = with_feedback if adaptive else no_feedback
                    score = (dev.route_x(mode) if adaptive else dev.prior) @ beta
                    dv = np.arange(len(dev.items))
                    # C is cheaper. Prefer C if estimated B advantage is too small.
                    threshold_dev = max(
                        (-1.0, 0.0, 0.04, 0.10, 1.0),
                        key=lambda t: (
                            np.sum(dev_pair[dv, (score <= t).astype(int)] == dev.gold),
                            -np.sum(score > t),
                        ),
                    )
                    test_x = test.route_x(mode) if adaptive else test.prior
                    select = np.where(test_x @ beta > threshold_dev, 0, 1)
                    result = test_pair[np.arange(len(test.items)), select]
                    policies[adaptive] = (select, result, threshold_dev)
                locked, closed, t0 = policies[False]
                route, result, t1 = policies[True]
                delta = (result == test.gold).astype(int) - (closed == test.gold)
                change, lo, hi = interval(delta)
                wire = (
                    test.sizes[:, 0, mode_i]
                    + test.sizes[np.arange(len(test.items)), route + 1, mode_i]
                    + 1
                )
                compute = (
                    np.where(route == 0, COMPUTE["B"], COMPUTE["C"]) + COMPUTE["A"] + 1
                )
                assert max(wire) <= 192 and max(compute) <= 15
                summary = {
                    "task": task,
                    "message": mode,
                    "terminal": rule,
                    "n": len(delta),
                    "a_alone": int(test.correct[:, 0].sum()),
                    "locked": int((closed == test.gold).sum()),
                    "adaptive": int((result == test.gold).sum()),
                    "delta": change,
                    "lower": lo,
                    "upper": hi,
                    "switched": int((locked != route).sum()),
                    "wins": int((delta > 0).sum()),
                    "losses": int((delta < 0).sum()),
                    "selected_threshold_locked": t0,
                    "selected_threshold_adaptive": t1,
                    "adaptive_b_calls": int((route == 0).sum()),
                    "locked_b_calls": int((locked == 0).sum()),
                    "adaptive_compute": mean(compute.tolist()),
                    "locked_compute": 10 + 4 * float((locked == 0).mean()),
                    "adaptive_bytes": mean(wire.tolist()),
                    "locked_bytes": float(
                        (
                            test.sizes[:, 0, mode_i]
                            + test.sizes[np.arange(len(test.items)), locked + 1, mode_i]
                            + 1
                        ).mean()
                    ),
                    "pair_oracle": int(
                        np.any(test_pair == test.gold[:, None], axis=1).sum()
                    ),
                }
                rows.append(summary)
                for j, item in enumerate(test.items):
                    details.append(
                        {
                            "uid": item["uid"],
                            "task": task,
                            "message": mode,
                            "terminal": rule,
                            "gold": test.gold[j],
                            "a": test.answers[j, 0],
                            "ab": test_pair[j, 0],
                            "ac": test_pair[j, 1],
                            "locked_expert": "BC"[locked[j]],
                            "adaptive_expert": "BC"[route[j]],
                            "locked_answer": closed[j],
                            "adaptive_answer": result[j],
                        }
                    )
    write(output / "routing-metrics.csv", rows)
    write(output / "routing-items.csv", details)
    write(output / "routing-terminal.csv", terminal_rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("formal", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    for file in ("routing-metrics.csv", "routing-items.csv", "routing-terminal.csv"):
        if (args.output / file).exists():
            cli.error(f"{file} already exists")
    run(args.formal, args.output)
