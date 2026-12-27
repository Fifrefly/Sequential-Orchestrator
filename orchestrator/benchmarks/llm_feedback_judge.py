"""A1 development-only comparison on independent answers; not an A2 byte ledger."""

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from .llm import identity, read
from .llm_feedback_data import write_rows

RECIPIENTS = ("B", "C")
JUDGES = ("a_first", "historical", "recipient_first", "pair")
FOLDS = 4


@dataclass(frozen=True)
class Reply:
    answer: str | None
    confidence: float | None
    strict: bool


@dataclass(frozen=True)
class Visible:
    category: str
    option_count: int
    replies: dict[str, Reply]


@dataclass(frozen=True)
class Item:
    uid: str
    group: str
    visible: Visible
    gold: str


def validate_roles(roles):
    if len(set(roles)) != len(roles) or not set("ABC") <= set(roles) <= set("ABCLM"):
        raise ValueError("List distinct role aliases A B C, optionally L and/or M")


def load(root, roles):
    validate_roles(roles)

    def unique(path):
        rows = list(read(path))
        records = {row["uid"]: row for row in rows}
        if not records or len(records) != len(rows):
            raise ValueError(f"Empty or duplicate records: {path}")
        return records

    manifest = unique(root / "manifest/dev.jsonl")
    labels = unique(root / "labels/dev.jsonl")
    if labels.keys() != manifest.keys():
        raise ValueError("Development manifest and labels do not match")
    records, keys = {}, set()
    for role in roles:
        entries = unique(root / f"records/dev/{role}.jsonl")
        revisions = {row["revision"] for row in entries.values()}
        if (
            entries.keys() != manifest.keys()
            or len(revisions) != 1
            or not all(revisions)
        ):
            raise ValueError(f"Missing generations or mismatched revisions: {role}")
        records[role] = {}
        for uid, row in entries.items():
            item = manifest[uid]
            answer, confidence, strict = (
                row["answer"],
                row["confidence"],
                row["strict_valid"],
            )
            if (
                (
                    row["role"],
                    row["task"],
                    row["mode"],
                    row["parent"],
                    row["transmitted_bytes"],
                )
                != (role, "mmlu-pro", "blind", None, 0)
                or item["task"] != row["task"]
                or not item["group"]
                or not row["key"]
                or row["key"] in keys
                or (answer is not None and answer not in item["choices"])
                or not isinstance(strict, bool)
                or (
                    confidence is not None
                    and (
                        type(confidence) not in (int, float)
                        or not math.isfinite(confidence)
                        or not 0 <= confidence <= 1
                    )
                )
            ):
                raise ValueError(f"Invalid independent cache row: {role}/{uid}")
            keys.add(row["key"])
            records[role][uid] = Reply(answer, confidence, strict)
    items = []
    for uid, row in manifest.items():
        gold = labels[uid]["gold"]
        if gold not in row["choices"]:
            raise ValueError(f"Invalid development label: {uid}")
        visible = Visible(
            row["category"],
            len(row["choices"]),
            {role: records[role][uid] for role in roles},
        )
        items.append(Item(uid, row["group"], visible, gold))
    return items


def partitions(items):
    groups, strata = defaultdict(list), defaultdict(list)
    for item in items:
        groups[item.group].append(item)
    for group, rows in groups.items():
        strata[min(row.visible.category for row in rows)].append(group)
    assigned = {}
    for groups_in_category in strata.values():
        ordered = sorted(
            groups_in_category,
            key=lambda g: identity([252, min(row.uid for row in groups[g])]),
        )
        for i, group in enumerate(ordered):
            assigned[group] = i % FOLDS
    if len(assigned) < FOLDS:
        raise ValueError("At least four independent development groups are required")
    sizes = Counter(assigned.values())
    for fold in range(FOLDS):
        if not sizes[fold]:
            donor = max(range(FOLDS), key=sizes.__getitem__)
            group = min(group for group, source in assigned.items() if source == donor)
            assigned[group] = fold
            sizes.update({fold: 1, donor: -1})
    return {item.uid: assigned[item.group] for item in items}


def conflict(a, b):
    return a.answer is not None and b.answer is not None and a.answer != b.answer


def raw_features(reply):
    return [
        0.0 if reply.confidence is None else 2 * reply.confidence - 1,
        float(reply.confidence is None),
        float(reply.strict),
    ]


def fit_calibration(items):
    fitted = {}
    for role in ("A", *RECIPIENTS):
        rows = [(item.visible.replies[role], item.gold) for item in items]
        valid = [(reply, gold) for reply, gold in rows if reply.answer is not None]
        targets = [reply.answer == gold for reply, gold in valid]
        if len(set(targets)) == 2:
            fitted[role] = LogisticRegression().fit(
                [raw_features(reply) for reply, _ in valid], targets
            )
        else:
            fitted[role] = (sum(targets) + 1) / (len(targets) + 2)
    return fitted


def pair_features(visible, role, calibration):
    features = defaultdict(float)
    for alias, sign in (("A", -1), (role, 1)):
        reply = visible.replies[alias]
        raw, missing, strict = raw_features(reply)
        calibrator = calibration[alias]
        calibrated = (
            calibrator
            if isinstance(calibrator, float)
            else calibrator.predict_proba([[raw, missing, strict]])[0, 1]
        )
        features[f"alias:{alias}"] += sign
        features[f"category:{visible.category}:{alias}"] += sign
        features[f"options:{visible.option_count}:{alias}"] += sign
        features["confidence"] += sign * raw
        features["missing_confidence"] += sign * missing
        features["strict"] += sign * strict
        features["calibrated_confidence"] += sign * (2 * calibrated - 1)
    return features


@dataclass
class Adjudicator:
    historical: Counter
    calibration: dict
    vectorizer: DictVectorizer | None
    model: LogisticRegression | None

    def preferences(self, visible):
        predictions = {name: {} for name in JUDGES}
        for role in RECIPIENTS:
            a, b = visible.replies["A"], visible.replies[role]
            if not conflict(a, b):
                for name in JUDGES:
                    predictions[name][role] = (
                        role if a.answer is None and b.answer is not None else "A"
                    )
                continue

            historical = (
                self.historical[role] + 2 * self.historical[role, visible.category]
            )
            margin = 0.0
            if self.model is not None:
                x = self.vectorizer.transform(
                    [pair_features(visible, role, self.calibration)]
                )
                margin = self.model.decision_function(x)[0]
            predictions["a_first"][role] = "A"
            predictions["recipient_first"][role] = role
            predictions["historical"][role] = role if historical > 0 else "A"
            predictions["pair"][role] = role if margin > 0 else "A"
        return predictions


def fit_adjudicator(train, folds):
    historical = Counter()
    # Meta-training features must not use calibrators fitted on those same labels.
    calibration_by_fold = {
        fold: fit_calibration([item for item in train if folds[item.uid] != fold])
        for fold in sorted({folds[item.uid] for item in train})
    }
    features, targets = [], []
    for item in train:
        a = item.visible.replies["A"]
        for role in RECIPIENTS:
            b = item.visible.replies[role]
            if not conflict(a, b):
                continue
            delta = int(b.answer == item.gold) - int(a.answer == item.gold)
            historical[role] += delta
            historical[role, item.visible.category] += delta
            # Neither answer being right gives no preference between the two.
            if delta:
                features.append(
                    pair_features(
                        item.visible, role, calibration_by_fold[folds[item.uid]]
                    )
                )
                targets.append(delta > 0)

    vectorizer, model = None, None
    if features:
        # Signed features let the same utility model prefer either candidate.
        # Reversing each training comparison gives an exact symmetric objective.
        features += [{key: -v for key, v in row.items()} for row in features]
        targets += [not target for target in targets]
        vectorizer = DictVectorizer(sparse=False)
        x = vectorizer.fit_transform(features)
        model = LogisticRegression(fit_intercept=False).fit(x, targets)
    return Adjudicator(historical, fit_calibration(train), vectorizer, model)


def router_feedback(visible):
    a = visible.replies["A"]
    return a.answer is None, -1 if a.confidence is None else int(
        round(100 * a.confidence) >= 80
    )


@dataclass
class Router:
    counts: Counter
    scores: Counter

    def route(self, category, feedback=None):
        keys = [(), (category,)]
        if feedback is not None:
            keys += [(feedback,), (category, feedback)]
        value = sum(self.scores[key] / (self.counts[key] + 2) for key in keys)
        return "B" if value >= 0 else "C"


def fit_outer(train, folds):
    counts = Counter()
    scores = {name: Counter() for name in JUDGES}
    for fold in sorted({folds[item.uid] for item in train}):
        inner = fit_adjudicator(
            [item for item in train if folds[item.uid] != fold], folds
        )
        for item in train:
            if folds[item.uid] != fold:
                continue
            visible = item.visible
            category, feedback = visible.category, router_feedback(visible)
            winners = inner.preferences(visible)
            for key in ((), (category,), (feedback,), (category, feedback)):
                counts[key] += 1
                for name, pair in winners.items():
                    scores[name][key] += int(
                        visible.replies[pair["B"]].answer == item.gold
                    ) - int(visible.replies[pair["C"]].answer == item.gold)
    return fit_adjudicator(train, folds), {
        name: Router(counts, score) for name, score in scores.items()
    }


def predict(visible, judge, routers):
    category, feedback = visible.category, router_feedback(visible)
    return {
        "winner": judge.preferences(visible),
        "feedback": feedback,
        "routes": {
            name: {"S2": router.route(category), "S3": router.route(category, feedback)}
            for name, router in routers.items()
        },
    }


def scored(item, roles, fit, fold):
    return {
        "uid": item.uid,
        "fold": fold,
        "category": item.visible.category,
        "solo": {
            role: item.visible.replies[role].answer == item.gold for role in roles
        },
        "valid": {
            role: item.visible.replies[role].answer is not None for role in roles
        },
        "strict": {role: item.visible.replies[role].strict for role in roles},
        "conflict": {
            role: conflict(item.visible.replies["A"], item.visible.replies[role])
            for role in RECIPIENTS
        },
        **predict(item.visible, *fit),
    }


def cross_fit(items, roles):
    validate_roles(roles)
    if any(set(item.visible.replies) != set(roles) for item in items):
        raise ValueError("Every development item must carry exactly the declared roles")
    folds = partitions(items)
    fits = {
        held: fit_outer([item for item in items if folds[item.uid] != held], folds)
        for held in range(FOLDS)
    }
    return [
        scored(item, roles, fits[folds[item.uid]], folds[item.uid]) for item in items
    ]


def paired(first, second):
    pairs = list(zip(first, second, strict=True))
    corrected = sum(b and not a for a, b in pairs)
    harmed = sum(a and not b for a, b in pairs)
    return {
        "n": len(pairs),
        "corrected": corrected,
        "harmed": harmed,
        "net": corrected - harmed,
    }


def raw_coverage(rows, roles):
    return [any(row["solo"][role] for role in roles) for row in rows]


def screen(rows, roles):
    if "M" not in roles:
        return {"status": "not_run", "reason": "M cache not requested"}
    coverage_delta = paired(raw_coverage(rows, "ABC"), raw_coverage(rows, "ABM"))
    solo_delta = paired(
        (row["solo"]["C"] for row in rows), (row["solo"]["M"] for row in rows)
    )
    return {
        "status": "raw_gate_passed"
        if coverage_delta["net"] > 0 and solo_delta["net"] >= 0
        else "raw_gate_failed",
        "rule": "Exploratory ABM comparison only. Candidate selection uses llm_feedback_screen "
        "to compare all recipient pairs using parsed rate, coverage, and nested S2.",
        "abm_minus_abc": coverage_delta,
        "m_minus_c_solo": solo_delta,
        "am_minus_ac": paired(raw_coverage(rows, "AC"), raw_coverage(rows, "AM")),
    }


def feedback_strata(rows, post, *, by_initial_route):
    strata = defaultdict(Counter)
    for row, pair in zip(rows, post, strict=True):
        group = (row["category"],)
        if by_initial_route:
            group += (row["routes"]["historical"]["S2"],)
        bucket = strata[group, tuple(row["feedback"])]
        raw_delta = int(row["solo"]["B"]) - int(row["solo"]["C"])
        delta = int(pair["B"]) - int(pair["C"])
        bucket.update(
            n=1,
            b_only=delta > 0,
            c_only=delta < 0,
            b_minus_c=delta,
            raw_b_only=raw_delta > 0,
            raw_c_only=raw_delta < 0,
            raw_b_minus_c=raw_delta,
        )

    signs = defaultdict(set)
    cells = []
    for (group, feedback), counts in sorted(strata.items()):
        cell = {"category": group[0], "feedback": feedback, **counts}
        if by_initial_route:
            cell["initial_recipient"] = group[1]
        cells.append(cell)
        if counts["b_minus_c"]:
            signs[group].add(counts["b_minus_c"] > 0)
    return {
        "cells": cells,
        "sign_reversals": [list(group) for group in signs if len(signs[group]) == 2],
    }


def summarize(rows, roles):
    a = [row["solo"]["A"] for row in rows]
    result = {
        "kind": "A1 development-only cached independent response diagnostic; not an A2 byte-constrained replay",
        "n": len(rows),
        "roles": list(roles),
        "fold_counts": dict(sorted(Counter(row["fold"] for row in rows).items())),
        "adjudicator_information": "A and queried recipient answers (only agreement/validity), raw "
        "and fold-calibrated confidence, strict validity, role, category, "
        "nominal option count; no source/stem/option text/other reply",
        "router_information": "S2 category; S3 category and A answer missing / rounded confidence "
        "missing, <80, or >=80; no recipient reply at routing time",
        "recipient_admissibility": "Both cached recipient paths admitted on every row by A1 design; "
        "answer validity reported separately; no resource gate applied.",
        "baseline": {
            role: {
                "correct": sum(row["solo"][role] for row in rows),
                "valid_answer": sum(row["valid"][role] for row in rows),
                "strict": sum(row["strict"][role] for row in rows),
                "admissible_calls": len(rows) if role in RECIPIENTS else None,
            }
            for role in roles
        },
        "raw_coverage": {
            pair: sum(raw_coverage(rows, pair)) for pair in ("AB", "AC", "ABC")
        },
        "specialist_raw_diagnostic": screen(rows, roles),
        "judges": {},
    }
    if "M" in roles:
        result["raw_coverage"].update(
            {pair: sum(raw_coverage(rows, pair)) for pair in ("AM", "ABM")}
        )
    for name in JUDGES:
        post = [
            {role: row["solo"][row["winner"][name][role]] for role in RECIPIENTS}
            for row in rows
        ]
        coverage = [any(pair.values()) for pair in post]
        report = {
            "forced_recipient_post_judge_coverage": sum(coverage),
            "post_judge_coverage_with_stop": sum(
                first or second for first, second in zip(a, coverage, strict=True)
            ),
            "arms": {
                role: {
                    "correct": sum(pair[role] for pair in post),
                    "vs_solo_A": paired(a, (pair[role] for pair in post)),
                    "valid_conflicts": sum(row["conflict"][role] for row in rows),
                    "valid_conflicts_chose_recipient": sum(
                        row["conflict"][role] and row["winner"][name][role] == role
                        for row in rows
                    ),
                }
                for role in RECIPIENTS
            },
            "route_comparison": {},
        }
        result["judges"][name] = report
        for mode in dict.fromkeys(("historical", name)):
            paths = [row["routes"][mode] for row in rows]
            s2, s3 = (
                [pair[path[strategy]] for pair, path in zip(post, paths, strict=True)]
                for strategy in ("S2", "S3")
            )
            report["route_comparison"][
                "refit" if mode == name else "frozen_historical"
            ] = {
                "S2_correct": sum(s2),
                "S3_correct": sum(s3),
                "S3_minus_S2": paired(s2, s3),
                "S2_S3_changed_paths": sum(path["S2"] != path["S3"] for path in paths),
                "vs_historical_changed_S2": sum(
                    path["S2"] != row["routes"]["historical"]["S2"]
                    for path, row in zip(paths, rows, strict=True)
                ),
                "vs_historical_changed_S3": sum(
                    path["S3"] != row["routes"]["historical"]["S3"]
                    for path, row in zip(paths, rows, strict=True)
                ),
            }
        report["within_category_by_A_feedback"] = feedback_strata(
            rows, post, by_initial_route=False
        )
        report["within_category_and_initial_route_by_A_feedback"] = feedback_strata(
            rows, post, by_initial_route=True
        )
        report["vs_historical_coverage"] = paired(
            (
                any(
                    row["solo"][winner]
                    for winner in row["winner"]["historical"].values()
                )
                for row in rows
            ),
            coverage,
        )
    eligible = [
        name
        for name in JUDGES
        if result["judges"][name]["vs_historical_coverage"]["net"] > 0
        and all(
            arm["vs_solo_A"]["net"] >= 0
            for arm in result["judges"][name]["arms"].values()
        )
    ]
    result["judge_screen"] = {
        "rule": "Advance only if paired forced-recipient coverage improves over historical "
        "and neither fixed recipient arm is worse than solo A; maximize coverage, "
        "ties in declared judge order. If none pass, retain historical.",
        "eligible": eligible,
        "development_choice": max(
            eligible,
            key=lambda name: result["judges"][name][
                "forced_recipient_post_judge_coverage"
            ],
            default="historical",
        ),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--roles", nargs="+", required=True, choices=list("ABCLM"))
    args = parser.parse_args()
    rows = cross_fit(load(args.root, args.roles), args.roles)
    summary = summarize(rows, args.roles)
    args.out.mkdir(parents=True)
    write_rows(args.out / "paired.jsonl", rows)
    (args.out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(rows)} development questions, {len(JUDGES)} judges; {args.out}")


if __name__ == "__main__":
    main()
