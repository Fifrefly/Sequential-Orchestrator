import json
from collections import Counter
from pathlib import Path

from orchestrator.benchmarks import a3_numeric_masking as masking
from orchestrator.benchmarks import a3_numeric_recovery as recovery

ROOT = Path(__file__).resolve().parents[1] / "runs/two-week-a3-numeric-wave"
BASELINE = ROOT / "gpu-1173897"


def test_selective_exact_mask_preserves_nonmatching_numbers_and_answer_field():
    text = r"Start from 7, then -0.5 and \frac{-2}{4}; check 7.25."
    sender = {"answer": "-1/2", "explanation": text}
    msgs = {k: json.loads(v) for k, v in masking.messages(sender).items()}
    assert msgs["answer"] == {"answer": "-1/2"}
    assert msgs["full"]["explanation"] == text
    assert (
        msgs["mask-sender"]["explanation"]
        == "Start from 7, then [number] and [number]; check 7.25."
    )
    assert (
        msgs["mask-all"]["explanation"]
        == "Start from [number], then [number] and [number]; check [number]."
    )
    assert {r["answer"] for r in msgs.values()} == {"-1/2"}
    assert masking.masked(text, sender=None) == text
    assert masking.masked(None, all_literals=True) is None


def test_same_run_deduplication_and_paired_scoring_without_collection_labels(tmp_path):
    label_free = tmp_path / "dev"
    (label_free / "manifest").mkdir(parents=True)
    for name in ("assignment.json", "manifest/dev.jsonl"):
        (label_free / name).write_bytes((ROOT / name).read_bytes())
    items, cfg, pre = masking.load(label_free, BASELINE)
    plan, aliases = masking.plans(items, cfg, pre)
    assert len(aliases) == 168
    assert len(plan) == len({meta["key"] for _, meta in plan.values()})
    assert len(plan) < len(aliases)
    assert len(
        {(meta["uid"], meta["role"], meta["message"]) for _, meta in plan.values()}
    ) == len(plan)
    counts = Counter()
    for item in items:
        uid = item["uid"]
        for role in "BC":
            for arm, old in (("answer", "answer"), ("full", "answer_explanation")):
                meta = plan[aliases[role, uid, arm]][1]
                assert meta["message"] == pre[role, old, uid]["message"]
                assert meta["prompt_sha256"] == pre[role, old, uid]["prompt_sha256"]
                assert meta["key"] != pre[role, old, uid]["key"]
            counts[role] += (
                aliases[role, uid, "full"] != aliases[role, uid, "mask-sender"]
            )
    assert counts == {"B": 13, "C": 13}
    calls = []

    class Engine:
        def __init__(self, role):
            self.role = role

        def generate(self, prompt, limit):
            calls.append((self.role, prompt))
            raw = (
                '{"explanation":"Works","answer":"2"}'
                if masking.MASK in prompt
                else "invalid"
            )
            return {"raw": raw}

    out = tmp_path / "out"
    out.mkdir()
    result = recovery.regenerated(plan, out, Engine)
    assert len(calls) == len(plan)
    assert result == recovery.regenerated(plan, out, Engine)
    assert len(calls) == len(plan)
    _, summary = masking.score(items, {i["uid"]: "2" for i in items}, aliases, result)
    assert summary["aliased_calls_avoided"] == 168 - len(plan)
    changed = summary["contrasts"]["C"]["mask-all_vs_full"]["prompt_changed"]
    assert 13 <= changed["n"] <= 21
    assert changed["net"] == changed["corrected"] == changed["n"]
    assert not (label_free / "labels").exists()
