"""Matched offline Double DQN for independent and shared LLM budgets."""

import json
from dataclasses import dataclass
from statistics import median

import numpy as np

from orchestrator.selection.core import write
from orchestrator.learning.ddqn import greedy, targets, update, weights
from .llm_policy import (
    CAPS,
    COMPUTE,
    EXPERTS,
    cap_cost,
    legal,
    reply,
    terminal,
)

MOVES = "DABCS"
SLOT = 11
WIDTH = SLOT * 4 + 3
SEEN = ("tight", "main", "wide")
HELD = ("held", "short")
STEPS = 384
BATCH = 64


@dataclass
class Example:
    uid: str
    long: bool
    replies: dict
    label: str


def examples(items, records, labels, threshold):
    return [
        Example(
            item["uid"],
            len(item["stem"].split()) > threshold,
            {
                role: reply(records[role][item["uid"]], structured=True)
                for role in EXPERTS
            },
            labels[item["uid"]],
        )
        for item in items
    ]


def encode(path, observed, example, caps):
    x = np.zeros(WIDTH, np.float32)
    for i, role in enumerate(path):
        base = i * SLOT
        x[base + MOVES.index(role)] = 1
        if role == "D":
            x[base + 6] = example.long
        else:
            answer, high, _ = observed[role]
            x[base + 4] = answer is not None
            x[base + 5] = high
            for j, earlier in enumerate(path[:i]):
                x[base + 7 + j] = (
                    answer is not None
                    and earlier != "D"
                    and answer == observed[earlier][0]
                )
    c, m = cap_cost(path)
    x[-3:] = ((caps[0] - c) / 19, (caps[1] - m) / 256, (caps[2] - len(path)) / 4)
    return x


def mask(path, caps):
    choices = legal(path, caps)
    return np.asarray(
        [
            role in choices or (role == "S" and bool(path.replace("D", "")))
            for role in MOVES
        ]
    )


def transitions(data, budgets, ranking):
    rows = []

    def visit(example, caps, path, observed):
        x, allowed = encode(path, observed, example, caps), mask(path, caps)
        for action in np.flatnonzero(allowed):
            role = MOVES[action]
            if role == "S":
                rows.append(
                    (
                        x,
                        action,
                        terminal(observed, ranking) == example.label,
                        x,
                        allowed,
                        True,
                    )
                )
            else:
                next_observed = (
                    observed
                    if role == "D"
                    else {**observed, role: example.replies[role]}
                )
                next_path = path + role
                rows.append(
                    (
                        x,
                        action,
                        0,
                        encode(next_path, next_observed, example, caps),
                        mask(next_path, caps),
                        False,
                    )
                )
                visit(example, caps, next_path, next_observed)

    for budget in budgets:
        for example in data:
            visit(example, CAPS[budget], "", {})
    return tuple(map(np.asarray, zip(*rows, strict=True)))


def replay(weights1, data, budget, ranking):
    caps = CAPS[budget]
    rows = []
    for example in data:
        path = ""
        observed = {}
        while True:
            x, allowed = encode(path, observed, example, caps), mask(path, caps)
            role = MOVES[int(greedy(weights1, x[None, :], allowed[None, :])[0])]
            if role == "S":
                break
            path += role
            if role != "D":
                observed[role] = example.replies[role]
        wire = ("D" in path) + sum(value[2] for value in observed.values())
        compute = sum(COMPUTE[role] for role in path)
        if not observed or compute > caps[0] or wire > caps[1] or len(path) > caps[2]:
            raise ValueError("Infeasible learned path")
        rows.append((terminal(observed, ranking) == example.label, compute, wire))
    return np.asarray(rows, float).mean(0)


def train(table, dev, budgets, ranking, seed, steps):
    rng = np.random.default_rng(seed)
    online = weights(rng, WIDTH, len(MOVES))
    target = [value.copy() for value in online]
    first = [np.zeros_like(value) for value in online]
    second = [np.zeros_like(value) for value in online]
    best = None
    for i in range(1, steps + 1):
        ids = rng.integers(len(table[0]), size=BATCH)
        x, action, reward, nx, allowed, done = (column[ids] for column in table)
        update(
            online,
            first,
            second,
            x,
            action,
            targets(online, target, nx, allowed, reward, done),
            i,
        )
        if i % 50 == 0:
            target = [value.copy() for value in online]
        if i % max(1, steps // 4) == 0 or i == steps:
            accuracy, compute, wire = np.asarray(
                [replay(online, dev, budget, ranking) for budget in budgets]
            ).mean(0)
            score = (accuracy, -compute, -wire)
            if best is None or score > best[0]:
                best = (score, [value.copy() for value in online], i)
    return best[1], best[2]


def legal_paths(budget, path=""):
    yield path
    for role in legal(path, CAPS[budget]):
        yield from legal_paths(budget, path + role)


def donor(target):
    target_paths = set(legal_paths(target))
    return min(
        SEEN, key=lambda b: (len(target_paths.symmetric_difference(legal_paths(b))), b)
    )


def freeze(root, training, development, *, steps_per_budget=STEPS, seeds=5):
    train_items, train_labels, train_blind, _ = training
    dev_items, dev_labels, dev_blind, _ = development
    models = []
    arrays = {}
    for task in ("ARC-Challenge", "gsm8k"):
        threshold = median(len(item["stem"].split()) for item in train_items[task])
        pool = examples(train_items[task], train_blind, train_labels, threshold)
        dev = examples(dev_items[task], dev_blind, dev_labels, threshold)
        ranking = "".join(
            sorted(
                EXPERTS,
                key=lambda role: (
                    -sum(example.replies[role][0] == example.label for example in pool)
                ),
            )
        )
        cases = {budget: [budget] for budget in (*SEEN, *HELD)} | {"shared": SEEN}
        for name, budgets in cases.items():
            table = transitions(pool, budgets, ranking)
            if not table[0].size:
                raise ValueError("An empty transition set cannot be trained")
            steps = steps_per_budget * len(budgets)
            for seed in range(seeds):
                key = f"{task}-{name}-{seed}"
                model, checkpoint = train(
                    table, dev, budgets, ranking, seed + 73, steps
                )
                arrays.update({f"{key}-{i}": value for i, value in enumerate(model)})
                models.append(
                    {
                        "key": key,
                        "source_task": task,
                        "trained": name,
                        "seed": seed,
                        "threshold": threshold,
                        "ranking": ranking,
                        "updates": steps,
                        "checkpoint": checkpoint,
                        "logged_transitions": len(table[0]),
                        "samples_used": steps * BATCH,
                    }
                )
    np.savez_compressed(root / "rl-frozen.npz", **arrays)
    (root / "rl-frozen.json").write_text(json.dumps(models, indent=2) + "\n")


def evaluate(root, destination, test):
    items, labels, blind, _ = test
    models = json.loads((root / "rl-frozen.json").read_text())
    rows = []
    with np.load(root / "rl-frozen.npz") as arrays:
        for task, questions in items.items():
            source = "ARC-Challenge" if task == "ARC-Easy" else task
            for model in models:
                if model["source_task"] != source:
                    continue
                data = examples(questions, blind, labels, model["threshold"])
                key, trained = model["key"], model["trained"]
                weight = [arrays[f"{key}-{i}"] for i in range(4)]
                for budget in (*SEEN, *HELD):
                    if trained == "shared":
                        method = "shared"
                    elif trained == budget:
                        method = "target_retrained" if budget in HELD else "independent"
                    elif budget in HELD and trained == donor(budget):
                        method = "transferred"
                    else:
                        continue
                    acc, c, wire = replay(weight, data, budget, model["ranking"])
                    rows.append(
                        {
                            "task": task,
                            "budget": budget,
                            "method": method,
                            "accuracy": acc,
                            "compute": c,
                            "wire_bytes": wire,
                            **model,
                        }
                    )
    write(destination / "rl-metrics.csv", rows)
