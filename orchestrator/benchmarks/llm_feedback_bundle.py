"""Join complete, disjoint development caches without changing generation keys."""

import argparse
import json
from pathlib import Path

from .llm import identity, read
from .llm_feedback_data import write_rows
from .llm_formal import LIMIT, query


def unique(path, field="uid"):
    rows = list(read(path))
    keyed = {row[field]: row for row in rows}
    if not rows or len(rows) != len(keyed):
        raise ValueError(f"Missing or duplicate records in {path}")
    return keyed


def merge(roots, out, roles):
    if (
        not roots
        or set(roles) - set("ABCLM")
        or len(set(roles)) != len(roles)
        or not roles
    ):
        raise ValueError("Expected complete development roots and unique expert roles")
    items, labels = {}, {}
    seen_groups, global_keys = set(), set()
    combined = {role: {} for role in roles}
    for root in roots:
        questions = unique(root / "manifest/dev.jsonl")
        gold = unique(root / "labels/dev.jsonl")
        if questions.keys() != gold.keys() or questions.keys() & items.keys():
            raise ValueError(f"Mismatched labels or overlapping question IDs in {root}")
        for uid, item in questions.items():
            if (
                item["group"] in seen_groups
                or item["task"] != "mmlu-pro"
                or gold[uid]["gold"] not in item["choices"]
            ):
                raise ValueError(f"Duplicate stem or invalid development row: {uid}")
            seen_groups.add(item["group"])
        prompts = {uid: query(item) for uid, item in questions.items()}
        for role in roles:
            records = unique(root / f"records/dev/{role}.jsonl")
            if records.keys() != questions.keys():
                raise ValueError(f"Incomplete {role} generation cache at {root}")
            for uid, row in records.items():
                prompt = prompts[uid]
                key = identity(
                    [uid, role, row["revision"], "bf16", LIMIT, "blind", prompt, None]
                )
                if (
                    (row["role"], row["task"], row["mode"], row["parent"])
                    != (role, "mmlu-pro", "blind", None)
                    or row["limit"] != LIMIT
                    or row["prompt_hash"] != identity(prompt)
                    or row["key"] != key
                    or key in global_keys
                    or row["transmitted_bytes"] != 0
                    or (
                        row["answer"] is not None
                        and row["answer"] not in questions[uid]["choices"]
                    )
                ):
                    raise ValueError(f"Invalid generation provenance for {role}/{uid}")
                global_keys.add(key)
            combined[role].update(records)
        items.update(questions)
        labels.update(gold)
    revisions = {}
    for role, rows in combined.items():
        distinct = {row["revision"] for row in rows.values()}
        if len(distinct) != 1:
            raise ValueError(f"Mixed model revisions across waves for {role}")
        revisions[role] = distinct.pop()
    if out.exists():
        raise FileExistsError(out)
    for rel in ("manifest", "labels", "records/dev"):
        (out / rel).mkdir(parents=True)
    write_rows(out / "manifest/dev.jsonl", items.values())
    write_rows(out / "labels/dev.jsonl", labels.values())
    for role, rows in combined.items():
        write_rows(out / f"records/dev/{role}.jsonl", (rows[uid] for uid in items))
    record = {
        "n": len(items),
        "records": len(global_keys),
        "revisions": revisions,
        "inputs": [str(root) for root in roots],
        "scope": "development-only",
    }
    (out / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"Verified {len(global_keys)} prompt and revision keys over {len(items)} disjoint questions"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--roles", default="ABCL")
    args = parser.parse_args()
    merge(args.roots, args.out, args.roles)
