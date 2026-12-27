import json
import subprocess
import sys
from copy import deepcopy

import pytest

from orchestrator.benchmarks.llm_feedback_data import group, write_rows
from orchestrator.benchmarks.llm_feedback_pilot import (
    adjudicate,
    fit_router,
    folds,
    load,
)


def cache(root):
    for directory in ("manifest", "labels", "records/dev"):
        (root / directory).mkdir(parents=True)
    items = [
        {
            "uid": str(i),
            "task": "mmlu-pro",
            "category": f"cat{i // 8}",
            "choices": {"A": "first", "B": "second", "C": "third"},
        }
        for i in range(24)
    ]
    write_rows(root / "manifest/dev.jsonl", items)
    write_rows(
        root / "labels/dev.jsonl", ({"uid": str(i), "gold": "B"} for i in range(24))
    )
    for role in "ABCL":
        write_rows(
            root / f"records/dev/{role}.jsonl",
            (
                {
                    "key": f"{role}{i}",
                    "uid": str(i),
                    "role": role,
                    "task": "mmlu-pro",
                    "mode": "blind",
                    "parent": None,
                    "revision": f"pinned-{role}",
                    "transmitted_bytes": 0,
                    "strict_valid": True,
                    "answer": "A"
                    if role == "A"
                    else ("B" if (i % 2 == 0) == (role == "B") else "C"),
                    "confidence": 0.9 if i % 2 == 0 else 0.4,
                    "reason": "option C, 比较" if i % 2 == 0 else "option A",
                }
                for i in range(24)
            ),
        )


def test_full_cli_writes_matched_ledger(tmp_path):
    root, out = tmp_path / "dev", tmp_path / "out"
    cache(root)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "orchestrator.benchmarks.llm_feedback_pilot",
            str(root),
            str(out),
        ],
        check=True,
    )
    summary = json.loads((out / "summary.json").read_text())
    rows = [
        json.loads(line) for line in (out / "ledger.jsonl").read_text().splitlines()
    ]
    assert summary["caps"]["tight"] == 2
    assert summary["caps"]["middle"] == 3
    assert len(rows) == 24 * 5 * 3 * 2
    indexed = {(r["uid"], r["protocol"], r["budget"], r["strategy"]): r for r in rows}
    for row in rows:
        assert row["physical_network_bytes"] is None
        assert row["actual_application_bytes"] == sum(
            row[k]
            for k in (
                "first_answer_bytes",
                "optional_feedback_bytes",
                "recipient_reply_bytes",
            )
        )
        assert row["actual_application_bytes"] <= row["application_cap"]
        assert row["feasible_forced_recipient_oracle"] >= row["correct"]
        assert (
            row["feasible_stop_or_call_oracle"]
            >= row["feasible_forced_recipient_oracle"]
        )
        if (
            row["strategy"] != "S3"
            or row["budget"] != "middle"
            or row["protocol"] != "generic"
        ):
            continue
        uid = row["uid"]
        decision = indexed[uid, "decision", "middle", "S3"]
        padded = indexed[uid, "generic_padded", "middle", "S3"]
        full = indexed[uid, "full", "loose", "S3"]
        assert len(row["path"]) == 2 and len(decision["path"]) == 2
        assert (
            row["actual_application_bytes"] == decision["actual_application_bytes"] == 3
        )
        assert padded["path"] == "A" and padded["actual_application_bytes"] == 1
        assert padded["feedback_bin"] == row["feedback_bin"]
        assert padded["planned_recipient"] == row["planned_recipient"]
        assert all(
            v["rejected_by"] == ["application_bytes"]
            for v in padded["alternatives"].values()
        )
        reason = "option C, 比较" if int(uid) % 2 == 0 else "option A"
        confidence = 0.9 if int(uid) % 2 == 0 else 0.4
        assert full["actual_application_bytes"] == 2 + len(
            json.dumps(
                [confidence, reason, True], separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
        )

    s3_same_width = next(
        r
        for r in summary["decision_minus_generic"]
        if (r["strategy"], r["budget"]) == ("S3", "middle")
    )
    manual_same_width = [
        indexed[str(i), "decision", "middle", "S3"]["correct"]
        - indexed[str(i), "generic", "middle", "S3"]["correct"]
        for i in range(24)
    ]
    assert s3_same_width["net"] == sum(manual_same_width)
    tight = next(
        r
        for r in summary["gain_minus_loose_gain"]
        if (r["protocol"], r["budget"]) == ("generic", "tight")
    )
    assert tight["net"] == sum(
        indexed[str(i), "generic", "loose", "S2"]["correct"]
        - indexed[str(i), "generic", "loose", "S3"]["correct"]
        for i in range(24)
    )


def test_outer_fold_gold_cannot_change_policy(tmp_path):
    root = tmp_path / "dev"
    cache(root)
    items = load(root)
    assignment = folds(items)
    mutated = deepcopy(items)
    for item in mutated:
        if assignment[item["uid"]] == 0:
            item["gold"] = "C"
    judge, cue, route = fit_router(items, assignment, 0)
    other_judge, other_cue, other_route = fit_router(mutated, assignment, 0)
    assert (judge, cue) == (other_judge, other_cue)
    for category in {item["category"] for item in items}:
        assert route(category) == other_route(category)
        for b in [(False, 0), (False, 1)]:
            assert route(category, "decision", b) == other_route(
                category, "decision", b
            )


def test_incomplete_cache_and_normalized_stem(tmp_path):
    root = tmp_path / "dev"
    cache(root)
    (root / "records/dev/L.jsonl").unlink()
    with pytest.raises(ValueError, match="Empty or duplicate"):
        load(root)
    assert all(
        set(item["replies"]) == set("ABC") for item in load(root, without_large=True)
    )
    (root / "records/dev/C.jsonl").unlink()
    with pytest.raises(ValueError, match="Empty or duplicate"):
        load(root, without_large=True)
    assert group(" Ａ   so\nMATH ") == group("a so math")


def test_recipient_first_does_not_need_a_label():
    item = {
        "replies": {"A": {"answer": "A"}, "B": {"answer": "B"}, "C": {"answer": None}}
    }
    assert adjudicate(item, "B", None) == "B"
    assert adjudicate(item, "C", None) == "A"
