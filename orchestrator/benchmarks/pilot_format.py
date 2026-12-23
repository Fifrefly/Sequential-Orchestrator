"""Audit format failures and replay conservative recovery on the ARC pilot."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .llm import parse, read

JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)\n```", re.IGNORECASE | re.DOTALL)


def inspect_output(raw, choices):
    labels = list(choices)
    strict = parse(raw, labels)
    if strict["answer"] is not None:
        return "valid", strict["answer"]

    fenced = JSON_FENCE.fullmatch(raw.strip())
    try:
        obj = json.loads(fenced[1] if fenced else raw)
    except json.JSONDecodeError as exc:
        return f"json: {exc.msg}", None
    if (
        not isinstance(obj, dict)
        or not {"answer", "reason", "confidence"} <= obj.keys()
    ):
        if isinstance(obj, dict) and "confidence" not in obj:
            return "missing confidence", None
        return "missing required fields", None

    answer = str(obj["answer"]).strip()
    if answer in choices:
        label = answer
        category = "fenced label" if fenced else "invalid metadata"
    else:
        compact = answer.removesuffix(".")
        matches = [
            key
            for key, option in choices.items()
            if compact
            in {option.removesuffix("."), f"{key}. {option.removesuffix('.')}"}
        ]
        label = matches[0] if len(matches) == 1 else None
        wrapper = "fenced" if fenced else "bare"
        category = f"{wrapper} option text" if label else f"{wrapper} unmatched answer"
    if label is None or any(
        key in obj and obj[key] != label for key in ("option", "option_label")
    ):
        return category, None
    recovered = parse(json.dumps({**obj, "answer": label}), labels)
    return category, recovered["answer"]


def audit(folder):
    questions = {}
    for item in read(folder / "questions.jsonl"):
        labels = item["labels"]
        if not labels:
            raise ValueError("Format audit requires ARC multiple-choice questions")
        pairs = [
            line.split(". ", 1)
            for line in item["question"].splitlines()[-len(labels) :]
        ]
        choices = dict(pairs)
        if list(choices) != labels:
            raise ValueError(f"Option list differs from labels for {item['uid']}")
        questions[item["uid"]] = choices, item["gold"]

    groups = defaultdict(Counter)
    breakdown = defaultdict(Counter)
    for name in ("A", "B", "C", "handoff"):
        for row in read(folder / f"{name}.jsonl"):
            choices, gold = questions[row["uid"]]
            category, recovered = inspect_output(row["raw"], choices)
            key = f"{name}_{row['mode']}"
            strict = row["answer"]
            if (strict is not None) != (category == "valid") or (
                strict is not None and strict != recovered
            ):
                raise ValueError(f"Strict replay differs for {row['key']}")
            stats = groups[key]
            stats["n"] += 1
            stats["strict_valid"] += strict is not None
            stats["strict_correct"] += strict == gold
            stats["replay_valid"] += recovered is not None
            stats["replay_correct"] += recovered == gold
            stats["invalid_at_token_limit"] += (
                strict is None and row["output_tokens"] >= row["limit"]
            )
            breakdown[key][category] += 1
    return {
        key: {**stats, "format_breakdown": dict(breakdown[key])}
        for key, stats in groups.items()
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    args = cli.parse_args()
    print(json.dumps(audit(args.folder), indent=2))
