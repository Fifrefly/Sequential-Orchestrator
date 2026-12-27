import json
from pathlib import Path

import pytest

from orchestrator.benchmarks import llm_feedback_expansion as expansion
from orchestrator.benchmarks.llm import identity, read
from orchestrator.benchmarks.llm_feedback_bundle import merge
from orchestrator.benchmarks.llm_feedback_data import group, prepared, write_rows
from orchestrator.benchmarks.llm_formal import LIMIT, query


def entry(i, question, category="science"):
    return {
        "question_id": i,
        "question": question,
        "options": ["One", "Two"],
        "category": category,
        "src": "test-source",
    }


def test_frozen_waves_are_independent_of_input_order_and_reserve_stems():
    valid = [entry(0, "Held over from validation")]
    picked = [
        entry(0, "A changed stem using the same validation ID"),
        entry(1, " held over FROM validation "),
        entry(2, "Previously used"),
        entry(3, "Repeated"),
        entry(4, " repeated "),
        entry(5, "New A"),
        entry(6, "New B"),
        entry(7, "New C"),
    ]
    waste = {group("Previously used")}
    first = expansion.freeze(valid, picked, waste, wave_sizes=(1, 1))
    assert first == expansion.freeze(valid, picked[::-1], waste, wave_sizes=(1, 1))
    waves, retained = first
    assert list(map(len, waves)) == [1, 1] and len(retained) == 2
    all_rows = waves[0] + waves[1] + retained
    groups = {item["group"] for item in all_rows}
    assert len(groups) == len(all_rows)
    assert {item["source_id"] for item in all_rows}.isdisjoint({0, 1, 2})
    assert group("Held over from validation") not in groups and not groups & waste


def cache(root, row, revision="pinned"):
    item = prepared(row)
    for name in ("manifest", "labels", "records/dev"):
        (root / name).mkdir(parents=True)
    uid, prompt = item["uid"], query(item)
    write_rows(root / "manifest/dev.jsonl", [item])
    write_rows(root / "labels/dev.jsonl", [{"uid": uid, "gold": "A"}])
    write_rows(
        root / "records/dev/A.jsonl",
        [
            {
                "uid": uid,
                "role": "A",
                "task": "mmlu-pro",
                "mode": "blind",
                "parent": None,
                "limit": LIMIT,
                "revision": revision,
                "prompt_hash": identity(prompt),
                "answer": "A",
                "transmitted_bytes": 0,
                "key": identity(
                    [uid, "A", revision, "bf16", LIMIT, "blind", prompt, None]
                ),
            }
        ],
    )


def test_merge_requires_disjoint_stems_and_same_prompt_revision(tmp_path):
    a, b, c, d = (tmp_path / name for name in "abcd")
    cache(a, entry(10, "First"))
    cache(b, entry(11, "Second"))
    cache(c, entry(12, " first "))
    cache(d, entry(13, "Third"), revision="different")
    out = tmp_path / "merged"
    merge([a, b], out, "A")
    assert len(list(read(out / "records/dev/A.jsonl"))) == 2
    assert json.loads((out / "provenance.json").read_text())["revisions"] == {
        "A": "pinned"
    }
    with pytest.raises(ValueError, match="Duplicate stem"):
        merge([a, c], tmp_path / "bad", "A")
    with pytest.raises(ValueError, match="Mixed model revisions"):
        merge([a, d], tmp_path / "bad", "A")
    path = b / "records/dev/A.jsonl"
    altered = next(read(path))
    altered["prompt_hash"] = "different"
    path.write_text(json.dumps(altered) + "\n")
    with pytest.raises(ValueError, match="provenance"):
        merge([a, b], tmp_path / "bad", "A")


def test_real_allocation_queries_labels_only_for_selected_ids(tmp_path, monkeypatch):
    pa = pytest.importorskip("pyarrow")
    import hashlib

    from pyarrow import parquet

    shards = {}
    for name in ("test", "validation"):
        rows = [
            entry(
                j + i * 10 + (1000 if name == "validation" else 0),
                f"{name} item {i} {j}",
                f"subject-{i}",
            )
            for i in range(14)
            for j in range(1 if name == "validation" else 4)
        ]
        if name == "test":
            rows = [{**row, "answer": "A", "answer_index": 0} for row in rows]
        path = tmp_path / f"mmlu-pro-{name}.parquet"
        parquet.write_table(pa.Table.from_pylist(rows), path)
        shards[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    prior = tmp_path / "previous.jsonl"
    write_rows(prior, [prepared(entry(9000, "prior question"))])
    monkeypatch.setattr(expansion, "CHECKSUMS", shards)
    original = parquet.read_table
    observed = []

    def spy(path, *, columns, filters=None):
        if "answer" in columns:
            assert Path(path).name == "mmlu-pro-test.parquet"
            assert filters and filters[0][:2] == ("question_id", "in")
            observed.extend(filters[0][2])
        return original(path, columns=columns, filters=filters)

    monkeypatch.setattr(parquet, "read_table", spy)
    out = tmp_path / "new"
    expansion.prepare(tmp_path, out, [], prior, wave_sizes=(1, 1))
    dev = {r["source_id"] for r in read(out / "development-uids.jsonl")}
    held = {r["source_id"] for r in read(out / "retained-uids.jsonl")}
    assert len(dev) == len(held) == 28
    assert set(observed) == dev and dev.isdisjoint(held)
