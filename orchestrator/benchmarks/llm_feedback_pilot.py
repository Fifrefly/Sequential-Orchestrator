"""Cross-fitted A-first routing and application byte ledger for the MMLU-Pro pilot."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .llm import identity, read
from .llm_feedback_data import write_rows
from .llm_policy import COMPUTE

ROLES = "ABCL"
RECIPIENTS = "BC"
PROTOCOLS = ("answer", "generic", "decision", "full", "generic_padded")
FEATURES = ("alternative_option", "hedged", "non_strict", "long_reason")
ANSWER_BYTES = 1
REPLY_RESERVE = 1
CALL_CAP = 2
COMPUTE_CAP = COMPUTE["A"] + max(COMPUTE[role] for role in RECIPIENTS)


def load(root, *, without_large=False):
    def unique(path, key):
        rows = list(read(path))
        out = {r[key]: r for r in rows}
        if not out or len(out) != len(rows):
            raise ValueError(f"Empty or duplicate records: {path}")
        return out

    items = unique(root / "manifest/dev.jsonl", "uid")
    labels = unique(root / "labels/dev.jsonl", "uid")
    if items.keys() != labels.keys():
        raise ValueError("Manifest and labels do not match")
    roles = "ABC" if without_large else ROLES
    records = {}
    keys = set()
    for role in roles:
        records[role] = entries = unique(root / f"records/dev/{role}.jsonl", "uid")
        if (
            entries.keys() != items.keys()
            or len({r["revision"] for r in entries.values()}) != 1
        ):
            raise ValueError(f"Missing generations or mixed revisions: {role}")
        for uid, row in entries.items():
            if (row["role"], row["mode"], row["parent"], row["task"]) != (
                role,
                "blind",
                None,
                "mmlu-pro",
            ):
                raise ValueError(f"Unexpected cache row: {role}/{uid}")
            if (
                row["key"] in keys
                or row["transmitted_bytes"]
                or (
                    row["answer"] is not None
                    and row["answer"] not in items[uid]["choices"]
                )
            ):
                raise ValueError(f"Invalid cache row: {role}/{uid}")
            keys.add(row["key"])
    return [
        dict(
            **item,
            gold=labels[uid]["gold"],
            replies={role: records[role][uid] for role in roles},
        )
        for uid, item in items.items()
    ]


def quantized(a):
    return 255 if a["confidence"] is None else round(a["confidence"] * 100)


def cues(a, choices):
    reason = a["reason"]
    options = re.findall(r"(?i)\b(?:option|choice|answer)\s+([A-Z0-9])\b", reason)
    return {
        "alternative_option": any(
            k.upper() != a["answer"] and k.upper() in choices for k in options
        ),
        "hedged": bool(
            re.search(
                r"(?i)\b(?:possibly|uncertain|probably|likely|might|unclear|guess)\b",
                reason,
            )
        ),
        "non_strict": not a["strict_valid"],
        "long_reason": len(reason.split()) > 20,
    }


def payload(item, protocol, cue):
    a = item["replies"]["A"]
    base = bytes(
        [0 if a["answer"] is None else tuple(item["choices"]).index(a["answer"]) + 1]
    )
    if protocol == "answer":
        return base
    if protocol == "decision":
        return base + bytes([cues(a, item["choices"])[cue]])
    if protocol in ("generic", "generic_padded"):
        extra = bytes([quantized(a)])
        return base + extra + (b"\x00" if protocol.endswith("_padded") else b"")
    if protocol == "full":
        extra = json.dumps(
            [a["confidence"], a["reason"], a["strict_valid"]],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return base + extra.encode("utf-8")
    raise ValueError(f"Unknown protocol: {protocol}")


def confidence_bin(confidence):
    return -1 if confidence == 255 else int(confidence >= 80)


def feedback_bin(choices, protocol, cue, wire):
    if protocol == "answer":
        return (wire[0] == 0,)
    if protocol == "decision":
        return (wire[0] == 0, wire[1])
    if protocol in ("generic", "generic_padded"):
        return (wire[0] == 0, confidence_bin(wire[1]))
    confidence, reason, strict_valid = json.loads(wire[1:])
    a = {
        "answer": tuple(choices)[wire[0] - 1] if wire[0] else None,
        "reason": reason,
        "strict_valid": strict_valid,
    }
    return (
        wire[0] == 0,
        confidence_bin(255 if confidence is None else round(100 * confidence)),
        cues(a, choices)[cue],
    )


def fit_judge(items):
    scores = Counter()
    for item in items:
        a = item["replies"]["A"]["answer"]
        for role in RECIPIENTS:
            other = item["replies"][role]["answer"]
            if a is not None and other is not None and a != other:
                delta = int(other == item["gold"]) - int(a == item["gold"])
                scores[role] += delta
                scores[role, item["category"]] += delta
    return scores


def adjudicate(item, role, judge):
    a, b = (item["replies"][key]["answer"] for key in ("A", role))
    if b is None:
        return a
    if a is None or a == b or judge is None:
        return b
    return b if judge[role] + 2 * judge[role, item["category"]] > 0 else a


def folds(items):
    by_category = defaultdict(list)
    for item in items:
        by_category[item["category"]].append(item)
    return {
        item["uid"]: i % 4
        for rows in by_category.values()
        for i, item in enumerate(
            sorted(rows, key=lambda row: identity([252, row["uid"]]))
        )
    }


def fit_router(items, partitions, held, *, prefer_recipient=False):
    train = [item for item in items if partitions[item["uid"]] != held]
    inner = {
        fold: None
        if prefer_recipient
        else fit_judge([item for item in train if partitions[item["uid"]] != fold])
        for fold in range(4)
        if fold != held
    }
    pairs = [
        (
            item,
            sum(
                sign
                * int(
                    adjudicate(item, role, inner[partitions[item["uid"]]])
                    == item["gold"]
                )
                for role, sign in zip(RECIPIENTS, (1, -1), strict=True)
            ),
        )
        for item in train
    ]

    def contrast(criterion):
        by_cue = defaultdict(list)
        for item, delta in pairs:
            by_cue[cues(item["replies"]["A"], item["choices"])[criterion]].append(delta)
        positives, negatives = by_cue[True], by_cue[False]
        return abs(
            sum(positives) / (len(positives) + 2)
            - sum(negatives) / (len(negatives) + 2)
        )

    cue = max(FEATURES, key=contrast)
    counts, scores = Counter(), Counter()
    for item, delta in pairs:
        category = item["category"]
        for key in ((), (category,)):
            counts[key] += 1
            scores[key] += delta
        for protocol in PROTOCOLS:
            b = feedback_bin(
                item["choices"], protocol, cue, payload(item, protocol, cue)
            )
            for key in ((protocol, b), (category, protocol, b)):
                counts[key] += 1
                scores[key] += delta

    def prior(key):
        return scores[key] / (counts[key] + 2)

    def route(category, protocol=None, b=None):
        value = prior(()) + prior((category,))
        if protocol is not None:
            value += prior((protocol, b)) + prior((category, protocol, b))
        return "B" if value >= 0 else "C"

    return (None if prefer_recipient else fit_judge(train)), cue, route


def replay(item, role, judge, wire, cap):
    # The sender can reject nonessential feedback bytes before sending them;
    # the one-byte first answer is always delivered.
    if cap < ANSWER_BYTES:
        raise ValueError("A's answer does not fit")
    alternatives = {}
    for candidate in RECIPIENTS:
        compute = COMPUTE["A"] + COMPUTE[candidate]
        reasons = []
        if compute > COMPUTE_CAP:
            reasons.append("compute")
        if 2 > CALL_CAP:
            reasons.append("calls")
        if len(wire) + REPLY_RESERVE > cap:
            reasons.append("application_bytes")
        alternatives[candidate] = {
            "compute": compute,
            "reserve_bytes": REPLY_RESERVE,
            "total_if_called": len(wire) + REPLY_RESERVE,
            "rejected_by": reasons,
        }
    called = not alternatives[role]["rejected_by"]
    if not called and any(not entry["rejected_by"] for entry in alternatives.values()):
        raise ValueError("This fixed-prefix pilot expects a common recipient gate")
    answer = adjudicate(item, role, judge) if called else item["replies"]["A"]["answer"]
    return {
        "planned_recipient": role,
        "path": "A" + (role if called else ""),
        "answer": answer,
        "correct": int(answer == item["gold"]),
        "actual_application_bytes": len(wire) + ANSWER_BYTES
        if called
        else ANSWER_BYTES,
        "first_answer_bytes": ANSWER_BYTES,
        "optional_feedback_bytes": len(wire) - ANSWER_BYTES if called else 0,
        "recipient_reply_bytes": ANSWER_BYTES if called else 0,
        "physical_network_bytes": None,
        "compute": COMPUTE["A"] + (COMPUTE[role] if called else 0),
        "alternatives": alternatives,
    }


def run(items, out, *, prefer_recipient=False):
    roles = tuple(items[0]["replies"])
    if set(roles) not in (set("ABC"), set(ROLES)) or any(
        set(item["replies"]) != set(roles) for item in items
    ):
        raise ValueError("Each question must have the same set of independent experts")
    partitions = folds(items)
    if set(partitions.values()) != set(range(4)):
        raise ValueError("At least four development folds are required")
    fitted = [
        fit_router(items, partitions, fold, prefer_recipient=prefer_recipient)
        for fold in range(4)
    ]
    caps = {
        "tight": ANSWER_BYTES + REPLY_RESERVE,
        "middle": ANSWER_BYTES + 1 + REPLY_RESERVE,
        "loose": max(
            len(payload(item, p, FEATURES[0])) for item in items for p in PROTOCOLS
        )
        + REPLY_RESERVE,
    }
    traces, paired = [], []
    reversals = defaultdict(Counter)
    for item in items:
        fold = partitions[item["uid"]]
        judge, cue, route = fitted[fold]
        frozen = route(item["category"])
        outcomes = {
            role: int(adjudicate(item, role, judge) == item["gold"])
            for role in RECIPIENTS
        }
        paired.append(
            {
                "uid": item["uid"],
                "category": item["category"],
                "fold": fold,
                "cue": cue,
                "confidence_bin": confidence_bin(quantized(item["replies"]["A"])),
                "prior_recipient": frozen,
                "adjudicated_correct": outcomes,
                "candidate_correct": {
                    role: int(item["replies"][role]["answer"] == item["gold"])
                    for role in roles
                },
                "parser_valid": {
                    role: item["replies"][role]["answer"] is not None for role in roles
                },
                "strict_valid": {
                    role: item["replies"][role]["strict_valid"] for role in roles
                },
            }
        )
        for protocol in PROTOCOLS:
            wire = payload(item, protocol, cue)
            b = feedback_bin(item["choices"], protocol, cue, wire)
            if protocol == "generic":
                delta = outcomes["B"] - outcomes["C"]
                reversals[item["category"], frozen, b].update(
                    n=1, b_only=delta > 0, c_only=delta < 0, net=delta
                )
            revised = route(item["category"], protocol, b)
            for budget, limit in caps.items():
                for strategy, choice in (("S2", frozen), ("S3", revised)):
                    row = replay(item, choice, judge, wire, limit)
                    allowed = [
                        outcomes[r]
                        for r, entry in row["alternatives"].items()
                        if not entry["rejected_by"]
                    ]
                    row.update(
                        uid=item["uid"],
                        strategy=strategy,
                        protocol=protocol,
                        budget=budget,
                        application_cap=limit,
                        feedback_bin=b,
                        full_payload_bytes=len(wire),
                        feasible_forced_recipient_oracle=max(
                            allowed, default=paired[-1]["candidate_correct"]["A"]
                        ),
                        feasible_stop_or_call_oracle=max(
                            [paired[-1]["candidate_correct"]["A"], *allowed]
                        ),
                    )
                    traces.append(row)
    if any(row["actual_application_bytes"] > row["application_cap"] for row in traces):
        raise ValueError("Hard communication cap exceeded")
    stats = defaultdict(Counter)
    lookup = {(r["uid"], r["strategy"], r["protocol"], r["budget"]): r for r in traces}
    for row in traces:
        stats[row["strategy"], row["protocol"], row["budget"]].update(
            n=1,
            correct=row["correct"],
            actual_application_bytes=row["actual_application_bytes"],
            followed=len(row["path"]) == 2,
            feasible_forced_recipient_oracle=row["feasible_forced_recipient_oracle"],
            feasible_stop_or_call_oracle=row["feasible_stop_or_call_oracle"],
            rejected_candidates=sum(
                a["rejected_by"] == ["application_bytes"]
                for a in row["alternatives"].values()
            ),
        )
        if row["protocol"] == "generic_padded":
            other = lookup[row["uid"], row["strategy"], "generic", row["budget"]]
            if (
                row["full_payload_bytes"] != other["full_payload_bytes"] + 1
                or row["feedback_bin"] != other["feedback_bin"]
                or row["planned_recipient"] != other["planned_recipient"]
            ):
                raise ValueError(
                    "Padding changed message information or routing before the gate"
                )
    comparisons = defaultdict(Counter)
    same_width = defaultdict(Counter)
    interactions = defaultdict(Counter)
    for row in traces:
        uid, strategy, protocol, budget = (
            row[k] for k in ("uid", "strategy", "protocol", "budget")
        )
        if protocol == "decision":
            generic = lookup[uid, strategy, "generic", budget]
            if row["full_payload_bytes"] != generic["full_payload_bytes"]:
                raise ValueError(
                    "Decision and generic messages must have the same width"
                )
            delta = row["correct"] - generic["correct"]
            same_width[strategy, budget].update(
                improved=delta > 0,
                harmed=delta < 0,
                net=delta,
                changed_path=row["path"] != generic["path"],
            )
        if row["strategy"] == "S3":
            other = lookup[uid, "S2", protocol, budget]
            delta = row["correct"] - other["correct"]
            comparisons[protocol, budget].update(
                corrected=delta > 0,
                harmed=delta < 0,
                net=delta,
                changed_path=row["path"] != other["path"],
            )
            if budget != "loose":
                loose_gain = (
                    lookup[uid, "S3", protocol, "loose"]["correct"]
                    - lookup[uid, "S2", protocol, "loose"]["correct"]
                )
                interaction = delta - loose_gain
                interactions[protocol, budget].update(
                    positive=interaction > 0,
                    negative=interaction < 0,
                    net=interaction,
                )
    summary = {
        "n": len(items),
        "kind": "development-only cross-fitted replay; no live network measurement",
        "reported_roles": roles,
        "adjudicator": "exploratory-recipient-first"
        if prefer_recipient
        else "cross-fitted",
        "caps": caps,
        "compute_cap": COMPUTE_CAP,
        "call_cap": CALL_CAP,
        "cue_by_outer_fold": [fit[1] for fit in fitted],
        "raw_abc_coverage": sum(
            any(p["candidate_correct"][r] for r in "ABC") for p in paired
        ),
        "recipient_adjudicated_coverage": sum(
            max(p["adjudicated_correct"].values()) for p in paired
        ),
        "baselines": {
            role: {
                k: sum(p[k][role] for p in paired)
                for k in ("candidate_correct", "parser_valid", "strict_valid")
            }
            for role in roles
        },
        "cells": [
            dict(strategy=s, protocol=p, budget=b, **value)
            for (s, p, b), value in sorted(stats.items())
        ],
        "s3_minus_s2": [
            dict(protocol=p, budget=b, **value)
            for (p, b), value in sorted(comparisons.items())
        ],
        "decision_minus_generic": [
            dict(strategy=s, budget=b, **value)
            for (s, b), value in sorted(same_width.items())
        ],
        "gain_minus_loose_gain": [
            dict(protocol=p, budget=b, **value)
            for (p, b), value in sorted(interactions.items())
        ],
        "generic_bin_diagnostic": [
            dict(category=c, initial_recipient=r, feedback_bin=b, **value)
            for (c, r, b), value in sorted(reversals.items())
        ],
    }
    out.mkdir(parents=True)
    write_rows(out / "ledger.jsonl", traces)
    write_rows(out / "paired.jsonl", paired)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(paired)} questions, {len(traces)} ledger rows, caps={caps}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--without-large", action="store_true")
    cli.add_argument("--prefer-recipient", action="store_true")
    args = cli.parse_args()
    run(
        load(args.root, without_large=args.without_large),
        args.out,
        prefer_recipient=args.prefer_recipient,
    )
