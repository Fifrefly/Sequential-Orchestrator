"""Freeze development choices and score previously unseen LLM outputs."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

import numpy as np

from . import llm_learning
from orchestrator.selection.core import frontier, interval, write
from .llm import read
from .llm_formal import MODES, RUN_SIZES, TASKS
from .llm_policy import CAPS, COMPUTE, EXPERTS, PRICES, Policy, execute, fit, reply

HANDOFF_LIMITS = {"dev": 12, "train": 0, "test": 64}


def bundle(root, phase, sizes=RUN_SIZES, handoff_limits=HANDOFF_LIMITS):
    items = defaultdict(list)
    questions = list(read(root / "manifest" / f"{phase}.jsonl"))
    labels = {
        row["uid"]: row["gold"] for row in read(root / "labels" / f"{phase}.jsonl")
    }
    if (
        len(questions) != len(labels)
        or {item["uid"] for item in questions} != labels.keys()
    ):
        raise ValueError(f"Manifest and labels differ in {phase}")
    for item in questions:
        items[item["task"]].append(item)
    roles = EXPERTS if phase == "train" else EXPERTS + "L"
    blind = {role: {} for role in roles}
    contextual = {role: {mode: {} for mode in MODES} for role in "BC"}
    keys = set()
    for role in roles:
        path = root / "records" / phase / f"{role}.jsonl"
        for row in read(path):
            uid, mode = row["uid"], row["mode"]
            target = blind[role] if mode == "blind" else contextual[role][mode]
            if (
                row["role"] != role
                or uid not in labels
                or uid in target
                or row["key"] in keys
            ):
                raise ValueError(f"Unexpected record in {path}")
            if mode != "blind" and row["parent"] != blind["A"][uid]["key"]:
                raise ValueError(f"Wrong upstream answer in {path}")
            target[uid] = row
            keys.add(row["key"])
        if blind[role].keys() != labels.keys():
            raise ValueError(f"Missing independent responses in {path}")
    phase_index = ("dev", "train", "test").index(phase)
    handoff_limit = handoff_limits[phase]
    expected = {item["uid"] for task in TASKS for item in items[task][:handoff_limit]}
    for modes in contextual.values():
        if any(records.keys() != expected for records in modes.values()):
            raise ValueError(
                f"Incomplete or unexpected contextual responses for {phase}"
            )
    for task in TASKS:
        if len(items[task]) != sizes[task][phase_index]:
            raise ValueError(f"Wrong count for {task} {phase}")
    return items, labels, blind, contextual


def paths(policy, questions, blind, labels):
    out = []
    for item in questions:
        uid = item["uid"]
        record = execute(policy, item, lambda role, uid=uid: blind[role][uid])
        out.append(
            {"uid": uid, "correct": int(record["answer"] == labels[uid]), **record}
        )
    return out


def performance(rows):
    fields = (
        "correct",
        "compute",
        "wire_bytes",
        "input_tokens",
        "output_tokens",
        "seconds",
        "fallback",
        "opportunities",
    )
    return {key: mean(row[key] for row in rows) for key in fields}


def generation_report(items, labels, blind, contextual):
    report = {}
    for task, questions in items.items():
        if not questions:
            continue
        ids = [item["uid"] for item in questions]
        result = {}
        for role, outputs in blind.items():
            rows = [outputs[uid] for uid in ids]
            result[role] = {
                "n": len(rows),
                "correct": sum(row["answer"] == labels[row["uid"]] for row in rows),
                "accepted": sum(row["answer"] is not None for row in rows),
                "strict_valid": sum(row["strict_valid"] for row in rows),
                "token_limited": sum(
                    row["output_tokens"] >= row["limit"] for row in rows
                ),
                "peak_bytes": max(row["peak_bytes"] for row in rows),
            }
        result["B_C"] = {
            "both_valid_disagree": sum(
                blind["B"][uid]["answer"] is not None
                and blind["C"][uid]["answer"] is not None
                and blind["B"][uid]["answer"] != blind["C"][uid]["answer"]
                for uid in ids
            ),
            "only_B_correct": sum(
                blind["B"][uid]["answer"] == labels[uid]
                and blind["C"][uid]["answer"] != labels[uid]
                for uid in ids
            ),
            "only_C_correct": sum(
                blind["C"][uid]["answer"] == labels[uid]
                and blind["B"][uid]["answer"] != labels[uid]
                for uid in ids
            ),
        }
        result["handoff"] = {}
        for role, modes in contextual.items():
            for mode, entries in modes.items():
                pairs = [uid for uid in ids if uid in entries]
                if not pairs:
                    continue
                before = [blind[role][uid]["answer"] == labels[uid] for uid in pairs]
                after = [entries[uid]["answer"] == labels[uid] for uid in pairs]
                delta = interval(
                    np.asarray([int(y) - x for x, y in zip(before, after, strict=True)])
                )
                counts = defaultdict(Counter)
                for uid, was, now in zip(pairs, before, after, strict=True):
                    a = blind["A"][uid]
                    strata = [
                        "A_invalid"
                        if a["answer"] is None
                        else "A_correct"
                        if a["answer"] == labels[uid]
                        else "A_wrong"
                    ]
                    if a["confidence"] is not None:
                        strata.append("A_high" if a["confidence"] >= 0.8 else "A_low")
                    for stratum in strata:
                        counts[stratum]["n"] += 1
                        counts[stratum]["corrected"] += now and not was
                        counts[stratum]["misled"] += was and not now
                result["handoff"][f"{role}_{mode}"] = {
                    "n": len(pairs),
                    "standalone_correct": sum(before),
                    "correct": sum(after),
                    "corrected": sum(
                        y and not x for x, y in zip(before, after, strict=True)
                    ),
                    "misled": sum(
                        x and not y for x, y in zip(before, after, strict=True)
                    ),
                    "accepted": sum(
                        entries[uid]["answer"] is not None for uid in pairs
                    ),
                    "strict_valid": sum(entries[uid]["strict_valid"] for uid in pairs),
                    "delta_ci95": list(map(float, delta)),
                    "mean_prior_bytes": mean(
                        entries[uid]["transmitted_bytes"] for uid in pairs
                    ),
                    "mean_input_tokens": mean(
                        entries[uid]["input_tokens"] for uid in pairs
                    ),
                    "mean_output_tokens": mean(
                        entries[uid]["output_tokens"] for uid in pairs
                    ),
                    "mean_seconds": mean(entries[uid]["seconds"] for uid in pairs),
                    "strata": {key: dict(value) for key, value in counts.items()},
                }
        report[task] = result
    return report


def fingerprint(root):
    files = [root / "manifest" / "test.jsonl"]
    for phase in ("train", "dev"):
        files.extend(root / kind / f"{phase}.jsonl" for kind in ("manifest", "labels"))
        files.extend(sorted((root / "records" / phase).glob("*.jsonl")))
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def render_report(summaries, primary, generation):
    lines = [
        "# LLM 独立测试结果",
        "",
        "同一题目按逐题预算比较四层策略和 14B 基线。ARC-Easy 使用 ARC-Challenge 冻结策略。",
        "",
        "| 任务 | 主预算候选 | 准确率 | 平均计算单位 | 平均通信字节 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in summaries:
        if row["budget"] == "main" and row["structured"]:
            lines.append(
                f"| {row['task']} | {row['strategy']} | {row['correct']:.2%} | {row['compute']:.2f} | {row['wire_bytes']:.2f} |"
            )
    lines.extend(
        [
            "",
            "| 任务 | S3 对照 | 准确率差（百分点） | 配对 95% 区间（百分点） | 纠正 / 诱错 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in primary:
        lines.append(
            f"| {row['task']} | {row['comparator']} | {row['delta'] * 100:+.2f} | "
            f"[{row['low'] * 100:+.2f}, {row['high'] * 100:+.2f}] | {row['corrected']} / {row['misled']} |"
        )
    lines.extend(
        [
            "",
            "| 任务 | 独立模型 | 答对 | 严格格式 | 最终可解析 |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for task, models in generation.items():
        for role in "ABCL":
            row = models[role]
            n = row["n"]
            lines.append(
                f"| {task} | {role} | {row['correct']}/{n} | {row['strict_valid']}/{n} | {row['accepted']}/{n} |"
            )
    return "\n".join(
        lines
        + ["", "逐题路径与置信区间见同目录的 CSV。端到端耗时来自单独的在线作业。", ""]
    )


def freeze(root, sizes=RUN_SIZES, handoff_limits=HANDOFF_LIMITS, learning_options=None):
    destination = root / "frozen.json"
    if destination.exists():
        raise FileExistsError(destination)
    training = bundle(root, "train", sizes, handoff_limits)
    development = bundle(root, "dev", sizes, handoff_limits)
    train, train_labels, train_blind, _ = training
    dev, dev_labels, dev_blind, dev_context = development
    frozen = {
        "inputs": fingerprint(root),
        "policies": [],
        "dev_generation": generation_report(dev, dev_labels, dev_blind, dev_context),
    }
    for task in TASKS[:2]:
        for structured in (False, True):
            for budget, caps in CAPS.items():
                for level in range(4):
                    trials = []
                    for price in PRICES:
                        policy = fit(
                            train[task],
                            train_blind,
                            train_labels,
                            caps,
                            level,
                            structured,
                            price,
                        )
                        metrics = performance(
                            paths(policy, dev[task], dev_blind, dev_labels)
                        )
                        trials.append((metrics, price, policy))
                    stats, price, policy = max(
                        trials,
                        key=lambda t: (
                            t[0]["correct"],
                            -t[0]["compute"],
                            -t[0]["wire_bytes"],
                        ),
                    )
                    frozen["policies"].append(
                        {
                            "source": task,
                            "budget": budget,
                            "structured": structured,
                            "level": level,
                            "dev": stats,
                            "price": price,
                            "policy": policy.as_dict(),
                        }
                    )
    llm_learning.freeze(root, training, development, **(learning_options or {}))
    frozen["rl"] = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("rl-frozen.npz", "rl-frozen.json")
    }
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w") as output:
        json.dump(frozen, output, indent=2)
        output.write("\n")
    temporary.replace(destination)


def evaluate(root, sizes=RUN_SIZES, handoff_limits=HANDOFF_LIMITS):
    frozen = json.loads((root / "frozen.json").read_text())
    if frozen["inputs"] != fingerprint(root):
        raise ValueError("Recorded train/dev data differ from the freeze")
    if any(
        hashlib.sha256((root / name).read_bytes()).hexdigest() != digest
        for name, digest in frozen["rl"].items()
    ):
        raise ValueError("Frozen learned policies changed")
    test = bundle(root, "test", sizes, handoff_limits)
    items, labels, blind, contextual = test
    destination = root / "evaluation"
    if destination.exists():
        raise FileExistsError(destination)
    results = Path(mkdtemp(dir=root, prefix=".evaluation-"))
    summaries = []
    per_item = []
    primary = []
    compared = {}
    for task, questions in items.items():
        source = "ARC-Challenge" if task == "ARC-Easy" else task
        for spec in frozen["policies"]:
            if spec["source"] != source:
                continue
            context = {
                "task": task,
                "budget": spec["budget"],
                "structured": spec["structured"],
                "strategy": f"S{spec['level']}",
            }
            policy = Policy.from_dict(spec["policy"])
            rows = paths(policy, questions, blind, labels)
            summaries.append({**context, "feasible": True, **performance(rows)})
            per_item.extend({**context, **row} for row in rows)
            if context["budget"] == "main" and context["structured"]:
                compared[task, context["strategy"]] = [row["correct"] for row in rows]
        for budget, caps in CAPS.items():
            for structured in (False, True):
                context = {
                    "task": task,
                    "budget": budget,
                    "structured": structured,
                    "strategy": "L",
                }
                rows = []
                for item in questions:
                    uid = item["uid"]
                    r = blind["L"][uid]
                    answer, _, width = reply(r, structured)
                    rows.append(
                        {
                            "uid": uid,
                            "correct": int(answer == labels[uid]),
                            "answer": answer,
                            "path": "L",
                            "compute": COMPUTE["L"],
                            "wire_bytes": width,
                            "fallback": 0,
                            "opportunities": 0,
                            **{
                                field: r[field]
                                for field in (
                                    "input_tokens",
                                    "output_tokens",
                                    "seconds",
                                )
                            },
                        }
                    )
                summaries.append(
                    {
                        **context,
                        "feasible": COMPUTE["L"] <= caps[0],
                        **performance(rows),
                    }
                )
                if budget == "main" and structured:
                    compared[task, "L"] = [row["correct"] for row in rows]
                    per_item.extend({**context, **row} for row in rows)
        dev = {
            f"S{s['level']}": s["dev"]["correct"]
            for s in frozen["policies"]
            if s["source"] == source and s["structured"] and s["budget"] == "main"
        }
        for comparator in ("S2", "L"):
            delta = [
                a - b
                for a, b in zip(
                    compared[task, "S3"], compared[task, comparator], strict=True
                )
            ]
            avg, low, high = interval(np.asarray(delta))
            primary.append(
                {
                    "task": task,
                    "comparator": comparator,
                    "n": len(delta),
                    "delta": avg,
                    "low": low,
                    "high": high,
                    "corrected": delta.count(1),
                    "misled": delta.count(-1),
                    "predicted_dev_delta": dev["S3"] - dev["S2"]
                    if comparator == "S2"
                    else None,
                }
            )
    for task in TASKS:
        candidates = [
            row for row in summaries if row["task"] == task and row["feasible"]
        ]
        for row in summaries:
            if row["task"] == task:
                row["pareto"] = False
        for index in frontier(
            [(r["correct"], r["compute"], r["wire_bytes"]) for r in candidates]
        ):
            candidates[index]["pareto"] = True
    write(results / "metrics.csv", summaries)
    write(results / "paths.csv", per_item)
    write(results / "primary.csv", primary)
    llm_learning.evaluate(root, results, test)
    generation = generation_report(items, labels, blind, contextual)
    (results / "generation.json").write_text(json.dumps(generation, indent=2) + "\n")
    (results / "report.md").write_text(render_report(summaries, primary, generation))
    results.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dev", "freeze", "evaluate"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.action == "dev":
        print(json.dumps(generation_report(*bundle(args.root, "dev")), indent=2))
    elif args.action == "freeze":
        freeze(args.root)
    else:
        evaluate(args.root)
