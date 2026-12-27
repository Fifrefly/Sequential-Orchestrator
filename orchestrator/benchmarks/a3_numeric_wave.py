"""Prepare, run, and score a disjoint A3 development replication."""

import argparse
import json
import os
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from . import a3_numeric_handoffs as a3
from . import math_numeric_data as math_data
from .llm_feedback_data import group, write_rows

PROTOCOL = "a3-number-aware-development-wave-v1"
SEED = 25203
LEVELS = ("Level 3", "Level 4", "Level 5")
ITEMS_SHA = "514c942824d098950bfaaae7feba8be1b84a5ef72f52c024f44fce1cb8ef1500"
REVISIONS = {
    "A": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "B": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "C": "fcdab600285a1a9288ed2b08a38e2499bb9cca79",
}
CELLS = tuple(product(sorted(x[0] for x in math_data.SHARDS.values()), LEVELS))


def select(index, original):
    used = {row["group"] for row in original}
    by_cell = defaultdict(list)
    for row in index:
        if row["status"] == "eligible" and row["group"] not in used:
            by_cell[row["category"], row["level"]].append(row)
    selected = [
        min(by_cell[cell], key=lambda row: a3.identity([SEED, row["uid"]]))
        for cell in CELLS
    ]
    if len({row["group"] for row in selected}) != len(CELLS):
        raise ValueError("New development items must have distinct normalized stems")
    return selected


def selected_source_rows(datasets, selected, columns):
    import pyarrow as pa
    from pyarrow.parquet import ParquetFile

    by_shard = defaultdict(dict)
    for row in selected:
        by_shard[row["shard"]][row["source_row"]] = row["uid"]
    result = {}
    for shard, wanted in by_shard.items():
        path = datasets / f"math-{shard}-test.parquet"
        _, expected_count, digest = math_data.SHARDS[shard]
        if math_data.sha256(path) != digest:
            raise ValueError(f"Wrong pinned MATH edition: {path}")
        parquet = ParquetFile(path)
        if parquet.metadata.num_rows != expected_count:
            raise ValueError(f"Wrong pinned MATH row count: {path}")
        offset = 0
        for i in range(parquet.num_row_groups):
            end = offset + parquet.metadata.row_group(i).num_rows
            indices = sorted(r for r in wanted if offset <= r < end)
            if indices:
                table = parquet.read_row_group(i, columns=columns, use_threads=False)
                subset = table.take(
                    pa.array([r - offset for r in indices], type=pa.int64())
                )
                result.update(
                    zip((wanted[r] for r in indices), subset.to_pylist(), strict=True)
                )
            offset = end
    if result.keys() != {r["uid"] for r in selected}:
        raise ValueError("Source projection does not match the locked development IDs")
    return result


def prepare(datasets, prior, out):
    index = a3.locked_rows(prior / "items.jsonl", ITEMS_SHA)
    original = a3.dev_items(prior)
    selected = select(index, original)
    heads = selected_source_rows(datasets, selected, ["problem", "type", "level"])
    manifest = []
    for row in selected:
        source = heads[row["uid"]]
        stem = source["problem"].strip()
        if (row["group"], row["category"], row["level"]) != (
            group(stem),
            source["type"],
            source["level"],
        ):
            raise ValueError("MATH metadata changed since the eligibility audit")
        manifest.append(
            {
                **{k: row[k] for k in ("uid", "group", "category", "level")},
                "task": "math-numeric",
                "stem": stem,
            }
        )
    out.mkdir(parents=True)
    (out / "manifest").mkdir()
    manifest_path = out / "manifest/dev.jsonl"
    write_rows(manifest_path, manifest)
    assignment_path = out / "assignment.json"
    assignment = {
        "seed": SEED,
        "dataset": math_data.DATASET,
        "revision": math_data.REVISION,
        "prior_index_sha256": ITEMS_SHA,
        "prior_manifest_sha256": a3.MANIFEST,
        "remaining_unallocated_eligible": sum(r["status"] == "eligible" for r in index)
        - len(original)
        - len(selected),
        "manifest_sha256": math_data.sha256(manifest_path),
        "selected": [
            {
                k: row[k]
                for k in ("uid", "group", "shard", "source_row", "category", "level")
            }
            for row in selected
        ],
    }
    assignment_path.write_text(
        json.dumps(assignment, indent=2) + "\n", encoding="utf-8"
    )
    solutions = selected_source_rows(datasets, selected, ["solution"])
    labels = []
    for row in selected:
        uid = row["uid"]
        gold, status = math_data.numeric_gold(solutions[uid]["solution"])
        if status != "eligible" or gold is None:
            raise ValueError(f"Eligibility audit disagrees for a selected item: {uid}")
        labels.append({"uid": uid, "gold": gold})
    (out / "labels").mkdir()
    label_path = out / "labels/dev.jsonl"
    write_rows(label_path, labels)
    (out / "labels.sha256").write_text(
        math_data.sha256(label_path) + "\n", encoding="ascii"
    )


def inputs(root):
    assignment = json.loads((root / "assignment.json").read_text(encoding="utf-8"))
    items = a3.locked_rows(root / "manifest/dev.jsonl", assignment["manifest_sha256"])
    keys = ("uid", "group", "category", "level")
    if (
        (assignment["seed"], assignment["revision"], assignment["prior_index_sha256"])
        != (SEED, math_data.REVISION, ITEMS_SHA)
        or [(r["category"], r["level"]) for r in items] != list(CELLS)
        or [[r[k] for k in keys] for r in items]
        != [[r[k] for k in keys] for r in assignment["selected"]]
        or any(
            r["task"] != "math-numeric" or r["group"] != group(r["stem"]) for r in items
        )
        or len({r["group"] for r in items}) != len(CELLS)
    ):
        raise ValueError("Expected the locked A3 development wave")
    return items, assignment["manifest_sha256"]


def collect(root, out):
    import torch

    items, digest = inputs(root)
    if (
        torch.cuda.device_count() != 1
        or "L40" not in torch.cuda.get_device_name(0).split()
    ):
        raise RuntimeError("Expected one NVIDIA L40")
    models = {}
    for role, revision in REVISIONS.items():
        path = Path(os.environ[f"MODEL_{role}"]).resolve(strict=True)
        if os.environ[f"REV_{role}"] != revision or not path.is_dir():
            raise ValueError(f"Incorrect A3 model snapshot: {role}")
        models[role] = {"path": str(path), "revision": revision}
    if len({m["path"] for m in models.values()}) != len(REVISIONS):
        raise ValueError("Use a distinct model path per role")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg = a3.run_config(
        out,
        {
            "protocol": PROTOCOL,
            "sender_json_number": True,
            "manifest_sha256": digest,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "precision": "bf16",
            "limit": a3.LIMIT,
            "models": models,
        },
        protocol=PROTOCOL,
    )

    def factory(role):
        torch.cuda.empty_cache()
        return a3.GPU(models[role]["path"], "bf16")

    a3.process(items, out, cfg, factory)


def count_pair(rows, reference, target):
    outcomes = [
        (r["cells"][reference]["correct"], r["cells"][target]["correct"]) for r in rows
    ]
    corrected = sum(y and not x for x, y in outcomes)
    harmed = sum(x and not y for x, y in outcomes)
    return {
        "n": len(rows),
        "reference_correct": sum(x for x, _ in outcomes),
        "target_correct": sum(y for _, y in outcomes),
        "corrected": corrected,
        "harmed": harmed,
        "net": corrected - harmed,
    }


def report(items, labels, rows):
    paired, summary = a3.score_records(items, labels, rows, accept_json_number=True)
    usable = [r for r in paired if r["cells"]["A_blind"]["answer"] is not None]
    summary.update(
        protocol=PROTOCOL,
        scope="Disjoint development wave, not a formal evaluation",
        primary={
            name: {
                role: count_pair(subset, f"{role}_answer", f"{role}_answer_explanation")
                for role in "BC"
            }
            for name, subset in (
                ("all_items", paired),
                ("sender_answer_available", usable),
            )
        },
        strict_sensitivity={
            cell: {k: stats[k] for k in ("strict_valid", "strict_correct")}
            for cell, stats in summary["cells"].items()
            if cell != "no_call_extraction"
        },
        literal_gold_absent={
            role: count_pair(
                [r for r in paired if not r["residual_clue_audit"]["contains_gold"]],
                "no_call_extraction",
                f"{role}_explanation",
            )
            for role in "BC"
        },
    )
    return paired, summary


def score(root, out):
    items, digest = inputs(root)
    cfg = a3.run_config(out, protocol=PROTOCOL)
    if cfg["manifest_sha256"] != digest or cfg["sender_json_number"] is not True:
        raise ValueError("Cache is not bound to the number-aware development wave")
    label_path = root / "labels/dev.jsonl"
    labels = {
        r["uid"]: a3.exact(r["gold"])
        for r in a3.locked_rows(
            label_path, (root / "labels.sha256").read_text(encoding="ascii").strip()
        )
    }
    if labels.keys() != {r["uid"] for r in items} or None in labels.values():
        raise ValueError("Development labels do not match the locked wave")
    rows = a3.process(items, out, cfg)
    if Counter(r for r, _, _ in rows) != {
        "A": len(CELLS),
        "B": 4 * len(CELLS),
        "C": 4 * len(CELLS),
    }:
        raise ValueError("Incomplete nine-path experiment")
    paired, summary = report(items, labels, rows)
    a3.write_score(out, paired, summary)
    print(
        json.dumps(
            {k: summary[k] for k in ("n", "generation_records", "primary")}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prepare_cli = commands.add_parser("prepare")
    for arg in ("datasets", "prior", "out"):
        prepare_cli.add_argument(arg, type=Path)
    for action in ("collect", "score"):
        entry = commands.add_parser(action)
        entry.add_argument("root", type=Path)
        entry.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.datasets, args.prior, args.out)
    elif args.action == "collect":
        collect(args.root, args.out)
    else:
        score(args.root, args.out)


if __name__ == "__main__":
    main()
