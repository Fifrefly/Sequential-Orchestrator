import json

import numpy as np
import pytest

from orchestrator.analysis import c2_replication as c2
from orchestrator.benchmarks import a1_native as a1
from orchestrator.benchmarks import a3_replication as a3


def item(uid="q1"):
    return dict(uid=uid, stem="What is one plus one?", category="Algebra", level="Level 3",
                group=uid)


def config(revisions, limit):
    return dict(models={r: {"revision": v, "path": r} for r, v in revisions.items()},
                limit=limit, precision="bf16")


def generated(raw):
    return dict(raw=raw, input_tokens=10, output_tokens=5, seconds=0.1, peak_bytes=1024)


def test_c2_quarter_dose_counts_repeated_occurrences():
    s = np.array([0, 0, 0, 1, 1, 0])
    a = np.array([4, 4, 4, 5, 5, 0])
    r = np.array([1, 1, 0, 0, 1, 0])
    end = a >= 4
    responses = c2.block_responses(s, a, r, end, 2)
    np.testing.assert_allclose(responses[0.25], [0.75, 0.75, 0.5, 0.375, 0.625])
    stats = c2.check_block(s, a, r, end, responses)
    assert stats[1]["weighted_variance"] == pytest.approx(stats[-1]["weighted_variance"] / 16)
    assert stats[1]["terminal_occurrences"] == 5


def test_a3_pipeline_cache_replay_counts_upstream_cost(tmp_path):
    cfg = config(a3.REVISIONS, 192)

    class Engine:
        def __init__(self, role):
            self.role = role

        def generate(self, prompt, limit):
            answer = "2" if self.role == "C" else "3"
            return generated(json.dumps(dict(explanation="one plus one gives 2", answer=answer)))

        def sample(self, prompt, limit, seed):
            assert seed > 0
            return self.generate(prompt, limit)

    q = item()
    calls = a3.records([q], cfg, tmp_path, Engine)
    assert len(calls) == 14
    assert calls["A", "sample-1", q["uid"]]["sample_seed"] != calls["A", "sample-2", q["uid"]]["sample_seed"]
    assert '"answer":"3"' in calls["C", "mask-all", q["uid"]]["message"]
    assert "gives [number]" in calls["C", "mask-all", q["uid"]]["message"]
    assert calls == a3.records([q], cfg, tmp_path)
    row = a3.per_item(q, "2", calls)["cells"]
    assert row["C-full"]["calls"] == row["AC-select"]["calls"] == 2
    assert row["C-full"]["input_tokens"] == row["AC-select"]["input_tokens"] == 20
    assert row["AC-select"]["correct"]
    assert row["A-extract"]["correct"] and row["A-extract"]["calls"] == 1
    assert row["A-greedy-plus2-vote"]["calls"] == 3


def test_a3_validation_budget_handles_saturated_cells():
    feasible, plan = a3.validation_allocation([40, 2000, 2000], 1000)
    assert not feasible
    assert plan["counts"] == [40, 980, 980]
    assert plan["effective"] < plan["total"]
    feasible, plan = a3.validation_allocation([800, 800, 800], 1000)
    assert feasible and plan["counts"] == [334, 334, 333]


def test_a1_valid_disagreement_can_adopt_new_correct_answer(tmp_path):
    q = item()
    cfg = config(a1.REVISIONS, a1.LIMIT)

    class Engine:
        def __init__(self, role):
            self.role = role

        def generate(self, prompt, limit):
            assert limit == a1.LIMIT
            if "Candidates in order:" in prompt:
                options = json.loads(prompt.split("Candidates in order:\n")[-1])
                answer = next(i for i, c in enumerate(options, 1) if c["answer"] == "2")
            else:
                answer = 2 if self.role == "M" else 3
            return generated(f"Reason.\nConfidence: 91\n\\boxed{{{answer}}}")

    rows = a1.records([q], cfg, tmp_path, Engine)
    assert rows == a1.records([q], cfg, tmp_path)
    assert len(rows) == 5 and ("judge-M", q["uid"]) in rows
    assert a1.native(r"$\boxed{\frac{4}{2}}$")["answer"] == "2"
    assert a1.native(r"\boxed{2} \boxed{")["answer"] is None
    scored = a1.outcome(q, "2", rows)
    assert scored["feedback"] == "high" and scored["adopted_on_disagreement"]["M"]
    assert not scored["cells"]["A"]["correct"] and scored["cells"]["M"]["correct"]
    assert scored["cells"]["M"]["calls"] == 3 and scored["cells"]["C"]["calls"] == 2


def test_a1_route_uses_only_fit_outcomes_and_same_level_feedback():
    def example(feedback, correct):
        return dict(level="Level 3", feedback=feedback,
                    cells={r: {"correct": r == correct} for r in "CM"})

    fit = [example("high", "C") for _ in range(4)] + [example("low", "M") for _ in range(3)]
    check = [example("high", "M"), example("low", "C")]
    rows = a1.route(fit, check, ("C", "M"))
    assert [r["S2_role"] for r in rows] == ["C", "C"]
    assert [r["S3_role"] for r in rows] == ["C", "M"]
