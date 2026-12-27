"""Freeze a development tranche from MMLU-Pro without opening retained labels."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .llm import identity, read
from .llm_feedback_data import (
    CHECKSUMS,
    REPOSITORY,
    REVISION,
    legacy_groups,
    prepared,
    write_rows,
)

FIELDS = ["question_id", "question", "options", "category", "src"]
SEED = "feedback-round2-dev-v1"


def freeze(validation, native_test, previous, *, wave_sizes):
    blocked = set(previous)
    validation_ids = set()
    for row in validation:
        item = prepared(row)
        blocked.add(item["group"])
        validation_ids.add(item["source_id"])
    eligible = defaultdict(list)
    seen = set()
    for row in sorted(native_test, key=lambda r: identity([252, r["question_id"]])):
        item = prepared(row)
        source_id = item["source_id"]
        if source_id in seen:
            raise ValueError("Repeated native test source ID")
        seen.add(source_id)
        if source_id not in validation_ids and item["group"] not in blocked:
            eligible[item["category"]].append(item)
            blocked.add(item["group"])
    waves = [[] for _ in wave_sizes]
    retained = []
    if not eligible or not wave_sizes or min(wave_sizes) <= 0:
        raise ValueError("Expected nonempty category pools and positive wave sizes")
    for category, rows in sorted(eligible.items()):
        queue = sorted(rows, key=lambda item: identity([SEED, item["uid"]]))
        end = 0
        for wave, size in zip(waves, wave_sizes, strict=True):
            wave.extend(queue[end : end + size])
            end += size
        if end >= len(queue):
            raise ValueError(
                f"Insufficient pool to reserve held-out items for {category}"
            )
        retained.extend(queue[end:])
    return waves, retained


def prepare(dataset_dir, out, legacy, previous_dev, wave_sizes=(4, 12)):
    from pyarrow.parquet import read_table

    if out.exists():
        raise FileExistsError(out)
    paths = {name: dataset_dir / f"mmlu-pro-{name}.parquet" for name in CHECKSUMS}
    for name, path in paths.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUMS[name]:
            raise ValueError(f"Pinned MMLU-Pro checksum mismatch: {name}")
    prior = list(read(previous_dev))
    if not prior or any(item["task"] != "mmlu-pro" for item in prior):
        raise ValueError("Expected the previous MMLU-Pro development manifest")
    validation = read_table(paths["validation"], columns=FIELDS).to_pylist()
    native_test = read_table(paths["test"], columns=FIELDS).to_pylist()
    waves, retained = freeze(
        validation,
        native_test,
        legacy_groups([*legacy, previous_dev]),
        wave_sizes=wave_sizes,
    )
    if any(
        len(rows) != 14 * size for rows, size in zip(waves, wave_sizes, strict=True)
    ):
        raise ValueError("Expected fourteen stratified MMLU-Pro categories")
    chosen = {item["source_id"]: item for wave in waves for item in wave}
    retained_ids = {item["source_id"] for item in retained}
    if chosen.keys() & retained_ids:
        raise ValueError("Development and retained source IDs overlap")
    out.mkdir(parents=True)
    write_rows(
        out / "development-uids.jsonl",
        (
            {
                "uid": item["uid"],
                "source_id": item["source_id"],
                "group": item["group"],
                "category": item["category"],
            }
            for wave in waves
            for item in wave
        ),
    )
    write_rows(
        out / "retained-uids.jsonl",
        (
            {
                "uid": item["uid"],
                "source_id": item["source_id"],
                "group": item["group"],
                "category": item["category"],
            }
            for item in retained
        ),
    )
    # The development allocation is fixed on label-free metadata before the label query.
    gold = {}
    for row in read_table(
        paths["test"],
        columns=["question_id", "answer", "answer_index"],
        filters=[("question_id", "in", sorted(chosen))],
    ).to_pylist():
        key = row["question_id"]
        choices = tuple(chosen[key]["choices"])
        index = row["answer_index"]
        if (
            key in gold
            or not 0 <= index < len(choices)
            or choices[index] != row["answer"]
        ):
            raise ValueError(f"Invalid development label for ID {key}")
        gold[key] = row["answer"]
    if gold.keys() != chosen.keys():
        raise ValueError("Missing development labels")
    for i, wave in enumerate(waves, 1):
        root = out / f"wave{i}"
        (root / "manifest").mkdir(parents=True)
        (root / "labels").mkdir()
        write_rows(root / "manifest/dev.jsonl", wave)
        write_rows(
            root / "labels/dev.jsonl",
            ({"uid": item["uid"], "gold": gold[item["source_id"]]} for item in wave),
        )
    meta = {
        "dataset": REPOSITORY,
        "revision": REVISION,
        "parquet_sha256": CHECKSUMS,
        "ordering_salt": SEED,
        "wave_n": list(map(len, waves)),
        "previous_development_n": len(prior),
        "native_test_rows": len(native_test),
        "development_reserved_from_native_test": len(chosen),
        "retained_candidate_n": len(retained),
        "retained_labels_loaded": False,
        "formal_test_frozen": False,
        "retained_by_category": dict(Counter(item["category"] for item in retained)),
        "retained_ids_sha256": hashlib.sha256(
            (out / "retained-uids.jsonl").read_bytes()
        ).hexdigest(),
        "development_ids_sha256": hashlib.sha256(
            (out / "development-uids.jsonl").read_bytes()
        ).hexdigest(),
        "prior_manifest_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*legacy, previous_dev]
        },
    }
    (out / "dataset-audit.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"Reserved development waves {meta['wave_n']}; {len(retained)} candidate IDs retained, no retained labels opened"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--legacy", type=Path, nargs="+", required=True)
    parser.add_argument("--previous-dev", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.datasets, args.out, args.legacy, args.previous_dev)
