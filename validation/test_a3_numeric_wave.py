import json
from pathlib import Path

import pytest

from orchestrator.benchmarks import a3_numeric_handoffs as a3
from orchestrator.benchmarks import a3_numeric_wave as wave

RUNS = Path(__file__).resolve().parents[1] / "runs"
PRIOR = RUNS / "two-week-a3-math-numeric-day1-20261225"
DATA = RUNS / "two-week-a-dev-20261225/datasets"


def test_metadata_selection_is_disjoint_and_reorder_invariant():
    eligible = a3.locked_rows(PRIOR / "items.jsonl", wave.ITEMS_SHA)
    original = a3.dev_items(PRIOR)
    selected = wave.select(eligible, original)
    assert len(selected) == len({r["uid"] for r in selected}) == 21
    assert {r["group"] for r in original}.isdisjoint({r["group"] for r in selected})
    assert selected == wave.select(eligible[::-1], original)
    assert [(r["category"], r["level"]) for r in selected] == list(wave.CELLS)


def test_projected_wave_collects_and_replays_without_crossing_label_boundary(tmp_path):
    pytest.importorskip("pyarrow")
    root = tmp_path / "dev"
    wave.prepare(DATA, PRIOR, root)
    assignment = json.loads((root / "assignment.json").read_text())
    assert assignment["remaining_unallocated_eligible"] == 3758
    items, digest = wave.inputs(root)
    labels = root / "labels"
    labels.rename(tmp_path / "temporarily_sealed")
    out = tmp_path / "out"
    cfg = a3.run_config(
        out,
        {
            "protocol": wave.PROTOCOL,
            "sender_json_number": True,
            "manifest_sha256": digest,
            "models": {
                r: {"path": r, "revision": v} for r, v in wave.REVISIONS.items()
            },
            "limit": 192,
            "precision": "bf16",
        },
        protocol=wave.PROTOCOL,
    )
    calls = []

    class Engine:
        def __init__(self, role):
            self.role = role

        def generate(self, prompt, limit):
            calls.append((self.role, prompt))
            assert limit == 192
            return {
                "raw": '{"explanation":"We get 2.","answer":2}',
                "input_tokens": 10,
                "output_tokens": 5,
                "seconds": 0.5,
            }

    rows = a3.process(items, out, cfg, Engine)
    assert len(rows) == len(calls) == 189
    assert a3.process(items, out, cfg, Engine) == rows and len(calls) == 189
    for role in "BC":
        for item in items:
            uid = item["uid"]
            assert rows[role, "answer", uid]["message"] == '{"answer":"2"}'
            assert json.loads(rows[role, "explanation", uid]["message"]) == {
                "explanation": "We get 2."
            }
            assert json.loads(rows[role, "answer_explanation", uid]["message"]) == {
                "answer": "2",
                "explanation": "We get 2.",
            }
    (tmp_path / "temporarily_sealed").rename(labels)
    wave.score(root, out)
    report = json.loads((out / "summary.json").read_text())
    assert report["n"] == 21 and report["generation_records"] == 189
    assert report["cells"]["A_blind"]["invalid"] == 0
    assert report["cells"]["A_blind"]["strict_valid"] == 0
    assert report["primary"]["sender_answer_available"]["B"]["n"] == 21
    assert report["primary"]["all_items"]["C"]["net"] == 0
