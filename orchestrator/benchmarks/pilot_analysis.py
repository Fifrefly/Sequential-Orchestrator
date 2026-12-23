"""Analyze a complete ARC development pilot from the saved generation rows."""

import argparse
import json
from pathlib import Path

import numpy as np

from .llm import read, score
from .reviews import interval


def summarize(folder, *, include_baseline=True):
    stats = score(folder, include_baseline=include_baseline)
    questions = list(read(folder / "questions.jsonl"))
    order = [q["uid"] for q in questions]
    if len(set(order)) != len(order):
        raise ValueError("Duplicate question in manifest")
    gold = np.asarray([q["gold"] for q in questions], dtype=object)
    modes = ("answer", "structured", "text")
    roles = "ABCL" if include_baseline else "ABC"
    groups = {f"{role}_blind": list(read(folder / f"{role}.jsonl")) for role in roles}
    handoff = list(read(folder / "handoff.jsonl"))
    for mode in modes:
        groups[f"handoff_{mode}"] = [r for r in handoff if r["mode"] == mode]
    if len(handoff) != len(modes) * len(order):
        raise ValueError("Unexpected number of handoff records")

    answers = {}
    for key, rows in groups.items():
        by_uid = {r["uid"]: r for r in rows}
        if len(rows) != len(order) or set(by_uid) != set(order):
            raise ValueError(f"Missing or unexpected records for {key}")
        answers[key] = np.asarray(
            [by_uid[uid]["answer"] for uid in order], dtype=object
        )
        stats[key]["median_generation_seconds"] = float(
            np.median([r["seconds"] for r in rows])
        )

    a_valid = np.not_equal(answers["A_blind"], None)
    a_correct = answers["A_blind"] == gold
    b_correct = answers["B_blind"] == gold
    c_correct = answers["C_blind"] == gold
    candidates_valid = np.not_equal(answers["B_blind"], None) & np.not_equal(
        answers["C_blind"], None
    )
    confidence = np.asarray(
        [r["confidence"] for r in groups["A_blind"] if r["confidence"] is not None]
    )

    pairs = {}
    for mode in modes:
        after = answers[f"handoff_{mode}"] == gold
        delta = after.astype(int) - b_correct.astype(int)
        mean, low, high = map(float, interval(delta))
        pairs[mode] = {"delta": mean, "ci95": [low, high]}
        strata = {
            "A_correct": a_correct,
            "A_wrong_parsed": a_valid & ~a_correct,
            "A_unparsed": ~a_valid,
        }
        for key, mask in strata.items():
            pairs[mode][key] = {
                "n": int(mask.sum()),
                "corrected": int((mask & (delta > 0)).sum()),
                "induced_errors": int((mask & (delta < 0)).sum()),
            }

    return {
        "n": len(order),
        "generation": stats,
        "B_C_complementarity": {
            "both_parsed": int(candidates_valid.sum()),
            "different_parsed_answers": int(
                (candidates_valid & (answers["B_blind"] != answers["C_blind"])).sum()
            ),
            "B_only_correct": int((b_correct & ~c_correct).sum()),
            "C_only_correct": int((c_correct & ~b_correct).sum()),
            "both_correct": int((b_correct & c_correct).sum()),
            "both_wrong": int((~b_correct & ~c_correct).sum()),
        },
        "A_reported_confidence": {
            "parsed": int(a_valid.sum()),
            "distinct_values": len(np.unique(confidence)),
            "below_0_8": int((confidence < 0.8).sum()),
            "at_least_0_8": int((confidence >= 0.8).sum()),
        },
        "B_handoff_vs_blind": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--without-baseline", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(args.folder, include_baseline=not args.without_baseline), indent=2
        )
    )
