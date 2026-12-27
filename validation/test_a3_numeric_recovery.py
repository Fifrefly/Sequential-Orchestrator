import json
from fractions import Fraction
from pathlib import Path

import pytest

from orchestrator.benchmarks import a3_numeric_handoffs as a3
from orchestrator.benchmarks import a3_numeric_recovery as recovery

DEV = (
    Path(__file__).resolve().parents[1] / "runs/two-week-a3-math-numeric-day1-20261225"
)
SOURCE = DEV / "gpu-smoke-1171513/verified"


@pytest.fixture
def source():
    return recovery.load(DEV, SOURCE)


def test_plan_only_replaces_the_missing_number(source):
    items, _, original, plan = source
    by_uid = {r["uid"]: r for r in items}
    assert len(plan) == 20 and len({r["key"] for _, r in plan.values()}) == 20
    for slot, (prompt, metadata) in plan.items():
        _, mode, uid = slot
        old = original[slot]
        sender = original["A", "blind", uid]
        detected = json.loads(sender["raw"], parse_int=Fraction, parse_float=Fraction)
        assert isinstance(detected["answer"], Fraction)
        changed = json.loads(metadata["message"])
        assert changed.pop("answer") == str(detected["answer"])
        assert json.loads(old["message"]) == {**changed, "answer": None}
        assert metadata["key"] != old["key"]
        assert metadata["original_key"] == old["key"]
        assert (metadata["model"], metadata["limit"], metadata["precision"]) == (
            old["model"],
            old["limit"],
            old["precision"],
        )
        assert prompt.replace(metadata["message"], old["message"]) == a3.prompt(
            by_uid[uid], old["message"]
        )
        assert mode in ("answer", "answer_explanation")


def test_collect_without_labels_resumes_and_checks_output(tmp_path, source):
    items, _, before, plan = source
    calls = []

    class Engine:
        def __init__(self, role):
            self.role = role

        def generate(self, query, limit):
            assert limit == 192
            calls.append((self.role, query))
            if len(calls) == 2:
                raise RuntimeError("interrupted")
            return {"raw": '{"explanation":"Test","answer":"1"}'}

    with pytest.raises(RuntimeError, match="interrupted"):
        recovery.regenerated(plan, tmp_path, Engine)
    with pytest.raises((ValueError, FileNotFoundError)):
        recovery.regenerated(plan, tmp_path)
    new = recovery.regenerated(plan, tmp_path, Engine)
    assert len(calls) == 21
    assert len(new) == 20
    assert recovery.regenerated(plan, tmp_path) == new
    assert recovery.regenerated(plan, tmp_path, Engine) == new
    assert len(calls) == 21
    report, summary = recovery.score(items, a3.dev_labels(DEV, items), before, new)
    assert summary["sender_recovered"] == 5 and summary["sender_recovered_correct"] == 4
    assert summary["no_call_correct"] == 3 and summary["reused_generations"] == 43
    assert summary["recovered_vs_original"]["all_items"]["B_explanation"]["net"] == 0
    assert sum(c["regenerated"] for row in report for c in row["cells"].values()) == 20
    assert summary["recovered_vs_original"]["changed_items"]["B_answer"]["n"] == 5
    with (tmp_path / "B.jsonl").open("a", encoding="utf-8") as f:
        f.write((tmp_path / "B.jsonl").read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        recovery.regenerated(plan, tmp_path)


def test_locked_inputs_reject_tampering_and_plan_works_without_labels(tmp_path):
    dev = tmp_path / "dev"
    (dev / "manifest").mkdir(parents=True)
    (dev / "manifest/dev.jsonl").write_bytes((DEV / "manifest/dev.jsonl").read_bytes())
    assert len(recovery.load(dev, SOURCE)[3]) == 20
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    for name in recovery.BASELINE:
        (baseline / name).write_bytes((SOURCE / name).read_bytes())
    (baseline / "C.jsonl").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="C.jsonl"):
        recovery.load(dev, baseline)


def test_l40_regenerates_both_versions_and_scores_against_new_controls(
    tmp_path, source
):
    items, _, before, changed = source
    by_uid = {r["uid"]: r for r in items}
    by_pair = recovery.l40_plan(items, before, changed)
    assert len(by_pair) == len({meta["key"] for _, meta in by_pair.values()}) == 40
    for slot, (new_query, new_meta) in changed.items():
        old = before[slot]
        control_query, control_meta = by_pair[(*slot, "control")]
        recovered_query, recovered_meta = by_pair[(*slot, "recovered")]
        assert control_query == a3.prompt(by_uid[slot[2]], old["message"])
        assert control_meta["message"] == old["message"]
        assert (
            recovered_query == new_query
            and recovered_meta["message"] == new_meta["message"]
        )
        assert {control_meta["key"], recovered_meta["key"]}.isdisjoint(
            {old["key"], new_meta["key"]}
        )

    seen = []

    class Engine:
        def __init__(self, role):
            self.role = role

        def generate(self, query, limit):
            seen.append((self.role, query))
            return {"raw": "invalid"}

    result = recovery.regenerated(by_pair, tmp_path, Engine)
    assert len(seen) == len(result) == 40
    assert result == recovery.regenerated(by_pair, tmp_path)
    seen.clear()
    assert result == recovery.regenerated(by_pair, tmp_path, Engine)
    assert not seen
    rows, summary = recovery.l40_score(
        items,
        a3.dev_labels(DEV, items),
        before,
        changed,
        result,
        {"device": "NVIDIA L40", "protocol": recovery.L40_PROTOCOL},
    )
    assert summary["new_generations"] == 40 and summary["reused_generations"] == 43
    assert (
        summary["recovered_vs_original"]["changed_items"]["B_answer_explanation"]["net"]
        == 0
    )
    assert (
        summary["l40_control_vs_archived_a40"]["changed_items"]["B_answer_explanation"][
            "net"
        ]
        == -3
    )
    for row in rows:
        if row["sender_recovered"]:
            meta = row["cells"]["B_answer_explanation"]
            assert (
                meta["before"]["key"]
                == result["B", "answer_explanation", row["uid"], "control"]["key"]
            )
    with pytest.raises(ValueError, match="fresh old and new"):
        recovery.l40_score(items, {}, before, changed, {}, {})
