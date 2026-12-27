import json
from dataclasses import replace

import pytest

from orchestrator.benchmarks import llm_feedback_judge as judge


def fixture_items():
    items = []
    for category in ("cat1", "cat2"):
        for i in range(32):
            a_wins = i % 2 == 0
            high, low = 0.96, 0.18
            visible = judge.Visible(
                category,
                4,
                {
                    "A": judge.Reply("X", high if a_wins else low, True),
                    "B": judge.Reply("Y", low if a_wins else high, True),
                    "C": judge.Reply("Y", low if a_wins else high, True),
                },
            )
            uid = f"{category}-{i}"
            items.append(judge.Item(uid, uid, visible, "X" if a_wins else "Y"))
    return items


def test_outer_label_changes_do_not_change_held_predictions_or_routes():
    items = fixture_items()
    folds = judge.partitions(items)
    perturbed = [
        replace(item, gold="Y" if item.gold == "X" else "X")
        if folds[item.uid] == 0
        else item
        for item in items
    ]
    assert judge.partitions(perturbed) == folds
    before = judge.cross_fit(items, "ABC")
    after = judge.cross_fit(perturbed, "ABC")
    for left, right in zip(before, after, strict=True):
        if left["fold"] == 0:
            assert left["solo"] != right["solo"]
            assert left["winner"] == right["winner"]
            assert left["routes"] == right["routes"]


def test_pair_model_can_pick_either_candidate_on_held_conflicts():
    rows = judge.cross_fit(fixture_items(), "ABC")
    for role in ("B", "C"):
        assert all(row["conflict"][role] for row in rows)
        assert {row["winner"]["pair"][role] for row in rows} == {"A", role}
        assert all(row["solo"][row["winner"]["pair"][role]] for row in rows)


def test_calibration_features_for_meta_training_exclude_own_fold(monkeypatch):
    items = fixture_items()
    folds = judge.partitions(items)
    seen = []

    def spy(train):
        seen.append({folds[item.uid] for item in train})
        return dict.fromkeys("ABC", 0.5)

    monkeypatch.setattr(judge, "fit_calibration", spy)
    judge.fit_adjudicator([item for item in items if folds[item.uid] != 0], folds)
    assert seen == [{2, 3}, {1, 3}, {1, 2}, {1, 2, 3}]


def test_grouped_folds_and_shared_validity_fallback():
    items = fixture_items()
    items[-1] = replace(items[-1], group=items[0].group)
    folds = judge.partitions(items)
    assert folds[items[-1].uid] == folds[items[0].uid]
    model = judge.fit_adjudicator(items, folds)
    valid = judge.Reply("X", 0.9, True)
    invalid = judge.Reply(None, None, False)
    visible = judge.Visible("cat1", 4, {"A": invalid, "B": valid, "C": invalid})
    for winners in model.preferences(visible).values():
        assert winners == {"B": "B", "C": "A"}
    visible = replace(visible, replies={"A": valid, "B": invalid, "C": valid})
    for winners in model.preferences(visible).values():
        assert winners == {"B": "A", "C": "A"}


def test_screen_requires_paired_coverage_and_solo_guard():
    def row(a=False, b=False, c=False, m=False):
        return {"solo": {"A": a, "B": b, "C": c, "M": m}}

    # C's solo wins overlap A; M's wins are complementary.
    rows = [row(a=True, c=True), row(m=True)]
    assert judge.screen(rows, "ABCM")["status"] == "raw_gate_passed"
    assert (
        judge.screen([*rows, row(b=True, c=True)], "ABCM")["status"]
        == "raw_gate_failed"
    )
    assert (
        judge.screen([row(c=True), row(m=True)], "ABCM")["status"] == "raw_gate_failed"
    )
    assert judge.screen([], "ABC")["status"] == "not_run"


def test_feedback_reversal_compares_bins_within_frozen_groups():
    rows = [
        {
            "category": "cat1",
            "feedback": (False, 1),
            "solo": {"B": True, "C": False},
            "routes": {"historical": {"S2": "C"}},
        },
        {
            "category": "cat1",
            "feedback": (False, 0),
            "solo": {"B": False, "C": True},
            "routes": {"historical": {"S2": "C"}},
        },
    ]
    post = [row["solo"] for row in rows]
    assert judge.feedback_strata(rows, post, by_initial_route=False)[
        "sign_reversals"
    ] == [["cat1"]]
    assert judge.feedback_strata(rows, post, by_initial_route=True)[
        "sign_reversals"
    ] == [["cat1", "C"]]
    persisted = json.loads(json.dumps(rows))
    assert judge.feedback_strata(persisted, post, by_initial_route=True) == (
        judge.feedback_strata(rows, post, by_initial_route=True)
    )
    rows[1]["routes"]["historical"]["S2"] = "B"
    assert not judge.feedback_strata(rows, post, by_initial_route=True)[
        "sign_reversals"
    ]


def test_loader_explicit_aliases_and_no_question_source_fields(tmp_path):
    def save(path, row):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(row) + "\n")

    save(
        "manifest/dev.jsonl",
        {
            "uid": "u",
            "group": "g",
            "task": "mmlu-pro",
            "category": "biology",
            "choices": {"X": "expected", "Y": "other"},
            "stem": "do not use",
            "source": "do not use",
            "source_id": 17,
            "gold": "Y",
        },
    )
    save("labels/dev.jsonl", {"uid": "u", "gold": "X"})
    for role in "ABCLM":
        save(
            f"records/dev/{role}.jsonl",
            {
                "uid": "u",
                "role": role,
                "key": f"key-{role}",
                "revision": f"revision-{role}",
                "task": "mmlu-pro",
                "mode": "blind",
                "parent": None,
                "transmitted_bytes": 0,
                "answer": "X",
                "confidence": 0.51,
                "strict_valid": True,
                "reason": "do not use",
            },
        )
    (item,) = judge.load(tmp_path, "ABCLM")
    assert item.gold == "X"
    assert set(vars(item.visible)) == {"category", "option_count", "replies"}
    assert set(vars(item.visible.replies["M"])) == {"answer", "confidence", "strict"}
    assert tuple(item.visible.replies) == tuple("ABCLM")
    assert tuple(judge.load(tmp_path, "ABCM")[0].visible.replies) == tuple("ABCM")
    with pytest.raises(ValueError, match="distinct"):
        judge.load(tmp_path, "AABC")
