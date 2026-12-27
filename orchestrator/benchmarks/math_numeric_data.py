"""Audit the official MATH test source for a development-only numeric pilot."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from .llm import identity
from .llm_feedback_data import group, legacy_groups, write_rows

DATASET = "EleutherAI/hendrycks_math"
REVISION = "fe39eaeb3783a7dd5d7e305da9a8db9b0c4e6b93"
SHARDS = {
    "algebra": ("Algebra", 1187, "0e04a850dac9cfc758eac0c80afd2d0cc65e29ea72f916c8ac1045b12af937f5"),
    "counting_and_probability": ("Counting & Probability", 474, "c324818949c75a6227c0328a8499d58023cbbf6757cfc1736f5ab24cc8d87966"),
    "geometry": ("Geometry", 479, "98720f3a8134ad9784fd8951195245264495df03ffc5c9485a9a54ff5ae2431a"),
    "intermediate_algebra": ("Intermediate Algebra", 903, "e859f72486c951c2017da880541ca729940eaa986b0364eb23e238983df9bfeb"),
    "number_theory": ("Number Theory", 540, "ba156c9c9fa2040836ba12135fd964e6e67d6bccd8c469ec4a3ad941f8f6fbe9"),
    "prealgebra": ("Prealgebra", 871, "301e5d8ade5c7b5038032532e498bdc9dca799e7f1061a63f2e7d980803240cc"),
    "precalculus": ("Precalculus", 546, "da37474ba3761ae5727af3844a7ba963a735bd6a14c65e6137593669a4fe3b9c"),
}
TEX_TOKEN = re.compile(r"\\(?:[a-zA-Z]+|[^a-zA-Z])|%[^\r\n]*|[{}]")
INTEGER = r"[+-]?[0-9]+"
PLAIN = re.compile(rf"(?:{INTEGER}|[+-]?(?:[0-9]*\.[0-9]+))")
SLASH = re.compile(rf"({INTEGER})[ \t]*/[ \t]*({INTEGER})")
LATEX = re.compile(rf"([+-]?)\\(?:[dt]?frac)\s*\{{\s*({INTEGER})\s*\}}\s*\{{\s*({INTEGER})\s*\}}")
DEV_SEED = 252


def boxed_substrings(solution):
    """Return literal box contents in source order, with None for malformed boxes."""
    tokens = list(TEX_TOKEN.finditer(solution))
    contents = []
    i = 0
    while i < len(tokens):
        command = tokens[i]
        i += 1
        if command[0] != r"\boxed":
            continue
        if i == len(tokens) or tokens[i][0] != "{":
            contents.append(None)
            continue
        opener = tokens[i]
        if solution[command.end():opener.start()].strip():
            contents.append(None)
            continue
        i += 1
        # Skip nested commands so an inner box cannot override an enclosing answer.
        depth = 1
        while i < len(tokens):
            token = tokens[i]
            i += 1
            depth += (token[0] == "{") - (token[0] == "}")
            if depth == 0:
                contents.append(solution[opener.end():token.start()])
                break
        else:
            contents.append(None)
    return contents


def last_boxed(solution):
    boxes = boxed_substrings(solution)
    return boxes[-1] if boxes else None


def parse_numeric(text):
    """Parse a single exact number; never evaluate expressions."""
    text = text.strip()
    if len(text) > 128:
        return None
    if PLAIN.fullmatch(text):
        return Fraction(text)
    if match := SLASH.fullmatch(text):
        numerator, denominator = map(int, match.groups())
    elif match := LATEX.fullmatch(text):
        sign, numerator, denominator = match.groups()
        numerator = int(numerator) * (-1 if sign == "-" else 1)
        denominator = int(denominator)
    else:
        return None
    return Fraction(numerator, denominator) if denominator else None


def numeric_gold(solution):
    boxes = boxed_substrings(solution)
    if not boxes:
        return None, "missing_box"
    if boxes[-1] is None:
        return None, "malformed_box"
    gold = parse_numeric(boxes[-1])
    if gold is None:
        return None, "unsupported_box_value"
    if any(box is None or parse_numeric(box) != gold for box in boxes[:-1]):
        return None, "ambiguous_multiple_boxes"
    return str(gold), "eligible"


def disjoint_candidates(records, previous):
    """Assign one status per item in stable source order."""
    groups = defaultdict(list)
    for status, stem, gold in records:
        key = status["group"]
        if key in previous:
            status["status"] = "excluded_prior_stem"
        elif status["status"] == "eligible":
            groups[key].append((status, stem, gold))

    eligible = []
    for rows in groups.values():
        if len({gold for _, _, gold in rows}) > 1:
            for status, _, _ in rows:
                status["status"] = "excluded_conflicting_numeric_duplicate"
            continue
        eligible.append(rows[0])
        for status, _, _ in rows[1:]:
            status["status"] = "excluded_duplicate_stem"
    return eligible


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(datasets, out, legacy, dev_per_category=1):
    import pyarrow as pa
    from pyarrow.parquet import ParquetFile

    if dev_per_category < 0 or not legacy:
        raise ValueError("Expected nonnegative development size and prior manifests")
    if out.exists():
        raise FileExistsError(out)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    previous = legacy_groups(legacy)
    records = []
    sources = {}
    for shard, (category, expected_rows, expected_digest) in SHARDS.items():
        path = datasets / f"math-{shard}-test.parquet"
        digest = sha256(path)
        if digest != expected_digest:
            raise ValueError(f"Pinned MATH checksum mismatch: {path}")
        table = ParquetFile(path).read(columns=["problem", "type", "level", "solution"], use_threads=False)
        if len(table) != expected_rows:
            raise ValueError(f"Unexpected MATH row count: {path}")
        sources[path.name] = dict(rows=len(table), sha256=digest)
        for row_number, row in enumerate(table.to_pylist()):
            stem = row["problem"].strip()
            level = row["level"]
            if not stem or row["type"] != category or not re.fullmatch(r"Level [1-5]", level):
                raise ValueError(f"Invalid MATH metadata: {path}:{row_number}")
            uid = identity([DATASET, REVISION, "test", shard, row_number])
            gold, status = numeric_gold(row["solution"])
            annotation = dict(uid=uid, group=group(stem), shard=shard, source_row=row_number,
                              category=category, level=level, status=status)
            records.append((annotation, stem, gold))

    eligible = disjoint_candidates(records, previous)
    by_category = defaultdict(list)
    for item in eligible:
        by_category[item[0]["category"]].append(item)
    if dev_per_category and any(len(by_category[category]) < dev_per_category
                                for category, _, _ in SHARDS.values()):
        raise ValueError("Not enough eligible items for a stratified development sample")
    dev = [pair for _, rows in sorted(by_category.items())
           for pair in sorted(rows, key=lambda row: identity([DEV_SEED, row[0]["uid"]]))[:dev_per_category]]
    dev_uids = [item["uid"] for item, _, _ in dev]
    dev_ids = set(dev_uids)
    counts = Counter()
    breakdown = defaultdict(lambda: defaultdict(Counter))
    for item, _, _ in records:
        counts[item["status"]] += 1
        breakdown[item["category"]][item["level"]][item["status"]] += 1

    out.mkdir(parents=True)
    item_path = out / "items.jsonl"
    write_rows(item_path, (item for item, _, _ in records))
    outputs = {item_path.name: sha256(item_path)}
    if dev:
        (out / "manifest").mkdir()
        (out / "labels").mkdir()
        manifest, labels = out / "manifest/dev.jsonl", out / "labels/dev.jsonl"
        write_rows(manifest, (dict(uid=item["uid"], group=item["group"], task="math-numeric",
                                   category=item["category"], level=item["level"], stem=stem)
                              for item, stem, _ in dev))
        write_rows(labels, (dict(uid=item["uid"], gold=gold) for item, _, gold in dev))
        outputs.update({str(p.relative_to(out)): sha256(p) for p in (manifest, labels)})
    metadata = dict(dataset=DATASET, revision=REVISION, source_split="test", source_shards=sources,
                    source_rows_zero_based=True, raw_n=len(records), counts=counts,
                    by_category_and_level=breakdown, outputs_sha256=outputs,
                    prior_manifest_checksums={str(p): sha256(p) for p in legacy},
                    eligible_uids_digest=identity([item["uid"] for item, _, _ in eligible]),
                    dev_seed=DEV_SEED, dev_per_category=dev_per_category, dev_n=len(dev),
                    dev_uids=dev_uids,
                    unallocated_eligible_n=len(eligible) - len(dev),
                    unallocated_eligible_uids_digest=identity(
                        [item["uid"] for item, _, _ in eligible if item["uid"] not in dev_ids]),
                    source_solutions_read_for_eligibility=True, formal_eval_frozen=False)
    (out / "dataset-audit.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
    print(json.dumps({k: metadata[k] for k in ("raw_n", "counts", "eligible_uids_digest",
                                                "dev_n", "unallocated_eligible_n")}, sort_keys=True))
    return metadata


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("datasets", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--legacy", type=Path, nargs="+", required=True)
    cli.add_argument("--dev-per-category", type=int, default=1)
    args = cli.parse_args()
    prepare(args.datasets, args.out, args.legacy, args.dev_per_category)
