import json
from dataclasses import replace
from pathlib import Path

import pytest

from orchestrator.benchmarks.llm import identity
from orchestrator.benchmarks.llm_feedback_data import write_rows
from orchestrator.benchmarks.llm_feedback_judge import Item, Reply, Visible
from orchestrator.benchmarks.llm_feedback_wave_check import assess
from orchestrator.benchmarks.llm_formal import LIMIT, query
from orchestrator.benchmarks.llm_specialist_format import SYSTEM, collect, score


def items(start, end):
    return [
        Item(
            f"u{i}",
            f"g{i}",
            Visible(
                "math",
                4,
                {
                    "A": Reply("A", 0.75, True),
                    "B": Reply("B", 0.95, True),
                    "C": Reply("C", 0.35, True),
                    "L": Reply("B", 0.85, True),
                },
            ),
            "B" if i % 3 else "A",
        )
        for i in range(start, end)
    ]


def test_holdback_answers_do_not_change_actions():
    train, held = items(0, 24), items(24, 30)
    before = assess(train, held)
    after = assess(train, [replace(row, gold="C") for row in held])
    assert [row["solo"] for row in before] != [row["solo"] for row in after]
    for key in ("winner", "routes", "feedback"):
        assert [row[key] for row in before] == [row[key] for row in after]
    with pytest.raises(ValueError, match="disjoint"):
        assess(train, [replace(held[0], group=train[0].group)])


def test_format_control_changes_only_system_and_uses_same_parser(tmp_path):
    root = tmp_path / "dev"
    for folder in ("manifest", "labels"):
        (root / folder).mkdir(parents=True)
    item = {
        "uid": "q",
        "task": "mmlu-pro",
        "choices": {"A": "one", "B": "two"},
        "stem": "Toy problem",
    }
    manifest = root / "manifest/dev.jsonl"
    write_rows(manifest, [item])
    write_rows(root / "labels/dev.jsonl", [{"uid": "q", "gold": "B"}])
    revision = "locked"
    old, new = tmp_path / "old.jsonl", tmp_path / "new.jsonl"
    prompt = query(item)
    write_rows(
        old,
        [
            {
                "uid": "q",
                "key": identity(
                    ["q", "M", revision, "bf16", LIMIT, "blind", prompt, None]
                ),
                "revision": revision,
                "prompt_hash": identity(prompt),
                "limit": LIMIT,
                "raw": r"\boxed{B}",
                "answer": None,
                "confidence": None,
                "strict_valid": False,
                "reason": "",
                "output_tokens": LIMIT,
            }
        ],
    )
    seen = []

    class FakeGPU:
        def __init__(self, path):
            assert path == "weights"

        def generate(self, user, limit, *, system_prompt):
            seen.append((user, limit, system_prompt))
            return {
                "raw": json.dumps({"answer": "B", "confidence": 0.8, "reason": "test"}),
                "output_tokens": 12,
            }

    collect(manifest, new, Path("weights"), revision, FakeGPU)
    collect(manifest, new, Path("weights"), revision, FakeGPU)
    assert seen == [(prompt, LIMIT, SYSTEM)]
    result = score(root, old, new)["protocols"]
    assert result["default_system"] == {
        "parsed": 0,
        "strict": 0,
        "correct": 0,
        "at_token_limit": 1,
        "contains_box": 1,
    }
    assert result["explicit_json_system"] == {
        "parsed": 1,
        "strict": 1,
        "correct": 1,
        "at_token_limit": 0,
        "contains_box": 0,
    }
