"""Prepare a development-only MMLU-Pro cache and audit the untouched test pool."""

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from string import ascii_uppercase

from .llm import identity, read

REPOSITORY = "TIGER-Lab/MMLU-Pro"
REVISION = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
CHECKSUMS = {
    "validation": "139423c23722e480c807ac4a191409a710cfce4eba744c1d641cf88e730e2078",
    "test": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8",
}


def group(stem):
    return identity(" ".join(unicodedata.normalize("NFKC", stem).casefold().split()))


def legacy_groups(paths):
    result = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix == ".json":
            rows = json.loads(path.read_text())
            if isinstance(rows, dict):
                rows = (
                    rows["questions"]
                    if "questions" in rows
                    else rows["dev"] + rows["test"]
                )
        else:
            rows = read(path)
        for row in rows:
            row = row.get("item", row)
            stem = row.get("stem") or row["question"]
            result.add(group(stem))
            # Pilot manifests stored option text in the question itself.
            result.add(group(re.split(r"\n[0-9A-Z]+\.\s", stem, maxsplit=1)[0]))
    return result


def prepared(row):
    stem = row["question"].strip()
    options = row["options"]
    if not stem or not 2 <= len(options) <= 26 or not all(o.strip() for o in options):
        raise ValueError(f"Invalid MMLU-Pro question {row['question_id']}")
    choices = dict(zip(ascii_uppercase[: len(options)], options, strict=True))
    return {
        "uid": identity([REPOSITORY, row["question_id"], stem, list(choices.items())]),
        "group": group(stem),
        "task": "mmlu-pro",
        "source_id": row["question_id"],
        "category": row["category"],
        "source": row["src"],
        "stem": stem,
        "choices": choices,
    }


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=False) + "\n")


def prepare(datasets, out, legacy, per_category=4):
    from pyarrow.parquet import read_table

    if per_category < 1:
        raise ValueError("Expected at least one item per category")
    if not legacy:
        raise ValueError(
            "Pass the historical manifests used to exclude prior questions"
        )
    if out.exists():
        raise FileExistsError(out)
    fields = ["question_id", "question", "options", "category", "src"]
    previous = legacy_groups(legacy)
    blocked = previous.copy()
    blocked_ids = set()
    counts = {}
    selected = defaultdict(list)
    eligible_test = defaultdict(list)
    for split in ("validation", "test"):
        path = datasets / f"mmlu-pro-{split}.parquet"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != CHECKSUMS[split]:
            raise ValueError(f"Pinned MMLU-Pro checksum mismatch: {split}")
        columns = fields + (["answer", "answer_index"] if split == "validation" else [])
        rows = read_table(path, columns=columns).to_pylist()
        audit = Counter(raw=len(rows))
        seen = set()
        for row in sorted(rows, key=lambda x: identity([252, x["question_id"]])):
            item = prepared(row)
            key, source_id = item["group"], item["source_id"]
            if source_id in seen:
                raise ValueError(f"Duplicate source ID in {split}: {source_id}")
            seen.add(source_id)
            if key in blocked or source_id in blocked_ids:
                audit[
                    "excluded_prior_stem" if key in previous else "excluded_repeated"
                ] += 1
                continue
            blocked.add(key)
            audit["eligible"] += 1
            if split == "validation":
                blocked_ids.add(source_id)
                if (
                    row["answer"] != ascii_uppercase[row["answer_index"]]
                    or row["answer"] not in item["choices"]
                ):
                    raise ValueError(f"Inconsistent gold for {source_id}")
                selected[item["category"]].append((item, row["answer"]))
            else:
                eligible_test[item["category"]].append(item["uid"])
        audit["sha256"] = digest
        counts[split] = dict(audit)
    if len(selected) != 14 or any(
        len(rows) < per_category for rows in selected.values()
    ):
        raise ValueError("Insufficient distinct validation items for stratified pilot")
    pilot = [
        pair for _, rows in sorted(selected.items()) for pair in rows[:per_category]
    ]
    (out / "manifest").mkdir(parents=True)
    (out / "labels").mkdir()
    write_rows(out / "manifest/dev.jsonl", (item for item, _ in pilot))
    write_rows(
        out / "labels/dev.jsonl",
        ({"uid": item["uid"], "gold": gold} for item, gold in pilot),
    )
    metadata = {
        "dataset": REPOSITORY,
        "revision": REVISION,
        "data": counts,
        "prior_manifest_checksums": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in legacy
        },
        "pilot_n": len(pilot),
        "pilot_split": "validation",
        "per_category": per_category,
        "dev_uids": [item["uid"] for item, _ in pilot],
        "test_by_category": {k: len(v) for k, v in sorted(eligible_test.items())},
        "test_pool_digest": identity(eligible_test),
        "test_gold_loaded": False,
        "test_manifest_frozen": False,
    }
    (out / "dataset-audit.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "pilot_n": len(pilot),
                "data": counts,
                "test_by_category": metadata["test_by_category"],
            }
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--legacy", type=Path, nargs="+", required=True)
    cli.add_argument("--per-category", type=int, default=4)
    args = cli.parse_args()
    prepare(args.datasets, args.out, args.legacy, args.per_category)
