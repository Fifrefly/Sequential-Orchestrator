"""Fit on archived development waves and score an untouched development wave."""

import argparse
import json
from pathlib import Path

from .llm_feedback_data import write_rows
from .llm_feedback_judge import fit_outer, load, partitions, scored, summarize

ROLES = "ABCL"


def assess(train, evaluation):
    uids = {item.uid for item in train}
    groups = {item.group for item in train}
    if (
        not train
        or not evaluation
        or any(item.uid in uids or item.group in groups for item in evaluation)
    ):
        raise ValueError(
            "Training and development holdback must be nonempty and disjoint"
        )
    fit = fit_outer(train, partitions(train))
    return [scored(item, ROLES, fit, -1) for item in evaluation]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    train = load(args.train, ROLES)
    evaluation = load(args.evaluation, ROLES)
    rows = assess(train, evaluation)
    report = summarize(rows, ROLES)
    report["kind"] = (
        "Development holdback: training fit used only the earlier two waves; not formal test"
    )
    report["training_items"] = len(train)
    report["posthoc_development_screen"] = report.pop("judge_screen")
    args.out.mkdir(parents=True)
    write_rows(args.out / "paired.jsonl", rows)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Fitted on {len(train)} earlier development questions, scored {len(rows)} held-back development questions"
    )
