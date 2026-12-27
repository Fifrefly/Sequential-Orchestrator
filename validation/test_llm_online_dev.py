import json
from pathlib import Path

import pytest

from orchestrator.benchmarks import llm_online_dev as dev

ITEM = {
    "uid": "local-test",
    "category": "math",
    "source_id": 0,
    "stem": "Which option represents seven?",
    "choices": {"A": "six", "B": "seven"},
    "gold": "DO NOT PASS TO GENERATION",
}


def reply(answer, confidence=0.75):
    return json.dumps(
        {"answer": answer, "confidence": confidence, "reason": "not sent to recipient"}
    )


class FakeEngine:
    def __init__(self, role, prompts, raw, tick=lambda seconds: None):
        self.role = role
        self.prompts = prompts
        self.raw = raw
        self.tick = tick

    def generate(self, prompt, limit):
        self.prompts.append((self.role, prompt))
        assert limit == 192
        self.tick(3)
        return {
            "raw": self.raw,
            "seconds": 2,
            "input_tokens": 10,
            "output_tokens": 4,
            "peak_bytes": ord(self.role),
        }


def test_distinct_actual_recipient_prompts_and_blind_baselines():
    prompts = []
    engines = {role: FakeEngine(role, prompts, reply("B")) for role in dev.REVISIONS}
    a = dev.measure_path(ITEM, "A", engines, lambda: None)
    ab = dev.measure_path(ITEM, "A->B", engines, lambda: None)
    engines["A"].raw = reply("A", 0.25)
    ac = dev.measure_path(ITEM, "A->C", engines, lambda: None)
    large = dev.measure_path(ITEM, "L", engines, lambda: None)

    assert [role for role, _ in prompts] == ["A", "A", "B", "A", "C", "L"]
    assert prompts[0][1] == prompts[1][1] == prompts[3][1] == prompts[-1][1]
    assert prompts[2][1] == dev.query(ITEM, '{"answer":"B","confidence":0.75}')
    assert prompts[4][1] == dev.query(ITEM, '{"answer":"A","confidence":0.25}')
    assert prompts[2][1] != prompts[4][1]
    for _, text in prompts:
        assert ITEM["gold"] not in text
        assert "not sent to recipient" not in text
    assert ac["answer"] == "B" and ac["selected_role"] == "C"
    assert ab["path_calls"] == 2
    assert ab["gpu_generation_seconds"] == 4
    assert ab["input_tokens"] == 20 and ab["output_tokens"] == 8
    assert ab["peak_allocated_bytes"] == ord("B")
    assert ab["handoff_payload_bytes"] == len(b'{"answer":"B","confidence":0.75}')
    for row in (a, large):
        assert row["handoff_payload"] is None
        assert row["handoff_payload_bytes"] == 0 and row["path_calls"] == 1


@pytest.mark.parametrize(
    ("a_raw", "b_raw", "expected", "selected"),
    [
        ("invalid", reply("B"), "B", "B"),
        (reply("A"), "invalid", "A", "A"),
        ("invalid", "invalid", None, None),
    ],
)
def test_invalid_answers_do_not_change_path_calls(a_raw, b_raw, expected, selected):
    prompts = []
    engines = {
        "A": FakeEngine("A", prompts, a_raw),
        "B": FakeEngine("B", prompts, b_raw),
    }
    row = dev.measure_path(ITEM, "A->B", engines, lambda: None)
    assert [role for role, _ in prompts] == ["A", "B"]
    assert row["answer"] == expected and row["selected_role"] == selected
    assert row["valid"] == (expected is not None)
    if a_raw == "invalid":
        assert not row["calls"][0]["valid"]
        assert '{"answer":null,"confidence":null}' in prompts[1][1]
        assert row["handoff_payload_bytes"] == len(b'{"answer":null,"confidence":null}')
    if b_raw == "invalid":
        assert not row["calls"][1]["valid"]


@pytest.fixture
def original_manifest_only(tmp_path):
    target = tmp_path / "manifest" / "dev.jsonl"
    target.parent.mkdir()
    target.write_bytes((dev.DEV_ROOT / "manifest" / "dev.jsonl").read_bytes())
    return tmp_path


def test_locked_selection_and_unlabeled_collection(original_manifest_only, monkeypatch):
    original_open = Path.open
    opened = []

    def open_no_labels(path, *args, **kwargs):
        opened.append(path)
        assert path == original_manifest_only / "manifest" / "dev.jsonl"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_no_labels)
    items, warmup = dev.select_items(original_manifest_only)
    assert [item["source_id"] for item in items] == [
        20,
        15,
        25,
        30,
        35,
        40,
        5,
        55,
        66,
        0,
        50,
        45,
        10,
        60,
    ]
    assert len({item["category"] for item in items}) == 14
    assert warmup["uid"] not in {item["uid"] for item in items}
    assert all("gold" not in item for item in [*items, warmup])

    prompts, loaded, releases, time = [], [], [], [0]

    def tick(seconds):
        time[0] += seconds

    def load(role):
        loaded.append(role)
        tick(10)
        return FakeEngine(role, prompts, reply("A"), tick)

    def release():
        releases.append("".join(loaded))
        loaded.clear()

    rows, regimes = dev.collect(
        items, warmup, load, lambda: None, release, lambda: len(loaded), lambda: time[0]
    )
    assert opened == [original_manifest_only / "manifest" / "dev.jsonl"]
    assert len(rows) == 56 and len(prompts) == 90
    assert [record["residency"] for record in regimes] == releases == ["ABC", "L"]
    assert [record["allocated_after_load_bytes"] for record in regimes] == [3, 1]
    assert all(
        seconds == 10
        for regime in regimes
        for seconds in regime["load_seconds_by_role"].values()
    )
    assert len(regimes[0]["warmups"]) == 3 and len(regimes[1]["warmups"]) == 1
    for i in range(14):
        offset = i % 3
        assert tuple(row["arm"] for row in rows[3 * i : 3 * i + 3]) == (
            dev.ABC[offset:] + dev.ABC[:offset]
        )
    assert [row["uid"] for row in rows[-14:]] == [item["uid"] for item in items]
    assert all(row["arm"] == "L" for row in rows[-14:])
    assert all(row["end_to_end_seconds"] == 3 * row["path_calls"] for row in rows)
    assert all(row["gpu_generation_seconds"] == 2 * row["path_calls"] for row in rows)


def test_manifest_and_labels_reject_same_size_changes(original_manifest_only):
    manifest = original_manifest_only / "manifest" / "dev.jsonl"
    manifest.write_bytes(
        manifest.read_bytes().replace(b"Microtubules", b"MICROTUBULES", 1)
    )
    with pytest.raises(ValueError, match="manifest SHA-256 mismatch"):
        dev.select_items(original_manifest_only)
    labels = original_manifest_only / "labels" / "dev.jsonl"
    labels.parent.mkdir()
    labels.write_bytes(
        (dev.DEV_ROOT / "labels" / "dev.jsonl").read_bytes().replace(b'"H"', b'"A"', 1)
    )
    with pytest.raises(ValueError, match="labels SHA-256 mismatch"):
        dev.score(original_manifest_only, [], [])


def test_descriptive_paired_deltas_not_subtracted_medians():
    items, warmup = dev.select_items(dev.DEV_ROOT)
    rows, _ = dev.collect(
        items,
        warmup,
        lambda role: FakeEngine(role, [], reply("A")),
        lambda: None,
        lambda: None,
        lambda: 0,
    )
    for row in rows:
        row["end_to_end_seconds"] = 0
    for i, item in enumerate(items):
        targets = {"A": (1, 5, 6)[i % 3], "A->B": (2, 9, 3)[i % 3]}
        for row in rows:
            if row["uid"] == item["uid"]:
                row["end_to_end_seconds"] = targets.get(row["arm"], 0)
    summary = dev.score(dev.DEV_ROOT, items, rows)
    a = summary["arms"]["A"]
    ab = summary["arms"]["A->B"]
    pair = summary["paired_arm_minus_baseline"]["A->B minus A"]
    assert a["n"] == ab["n"] == len(pair["item_deltas"]) == 14
    assert len(summary["item_correctness"]) == 14
    assert a["correct"] == sum(
        row["correct"]["A"] for row in summary["item_correctness"]
    )
    assert pair["median_delta_end_to_end_seconds"] == 1
    assert ab["median_end_to_end_seconds"] - a["median_end_to_end_seconds"] == -2
    assert pair["same_residency"]
    assert not summary["paired_arm_minus_baseline"]["L minus A"]["same_residency"]
    assert "p95" not in json.dumps(summary)
