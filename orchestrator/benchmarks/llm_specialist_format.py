"""Isolate the math specialist's default system-template format conflict."""

import argparse
import json
import os
import re
from pathlib import Path

from .llm import GPU, dump, identity
from .llm_feedback_bundle import unique
from .llm_formal import LIMIT, cached_rows, parse_reply, query

SYSTEM = (
    "Follow the user's exact response format. Return a single JSON object, "
    "with no LaTeX boxes, Markdown, or text outside the object."
)
MODE = "explicit-json-system-v1"


def spec(item, revision):
    user = query(item)
    return user, identity(
        [item["uid"], "M", revision, "bf16", LIMIT, MODE, SYSTEM, user]
    )


def collect(manifest, out, path, revision, engine_factory=GPU):
    items = unique(manifest)
    if any(row["task"] != "mmlu-pro" for row in items.values()):
        raise ValueError("Expected MMLU-Pro development questions")
    expected = {uid: spec(item, revision) for uid, item in items.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    for row in cached_rows(out):
        uid = row["uid"]
        if uid in seen or uid not in expected or row["key"] != expected[uid][1]:
            raise ValueError("Cache does not match the fixed format experiment")
        seen.add(uid)
    pending = [uid for uid in items if uid not in seen]
    if not pending:
        return
    gpu = engine_factory(str(path))
    for uid in pending:
        prompt, key = expected[uid]
        generated = gpu.generate(prompt, LIMIT, system_prompt=SYSTEM)
        dump(
            out,
            {
                "uid": uid,
                "key": key,
                "revision": revision,
                "role": "M",
                "mode": MODE,
                "limit": LIMIT,
                "prompt_hash": identity(prompt),
                "system_hash": identity(SYSTEM),
                **generated,
                **parse_reply(generated["raw"], items[uid]["choices"]),
            },
        )


def score(root, baseline, revised):
    items = unique(root / "manifest/dev.jsonl")
    labels = unique(root / "labels/dev.jsonl")
    old, new = unique(baseline), unique(revised)
    if not items.keys() == labels.keys() == old.keys() == new.keys():
        raise ValueError(
            "Format comparison requires the identical complete development set"
        )
    revision = {row["revision"] for row in old.values()}
    if len(revision) != 1:
        raise ValueError("Expected a single math specialist revision")
    revision = revision.pop()
    diagnostics = {}
    for name, rows in (("default_system", old), ("explicit_json_system", new)):
        parsed = strict = limited = correct = boxed = 0
        for uid, row in rows.items():
            item = items[uid]
            user, explicit_key = spec(item, revision)
            key = (
                identity([uid, "M", revision, "bf16", LIMIT, "blind", user, None])
                if name == "default_system"
                else explicit_key
            )
            if (row["prompt_hash"], row["key"], row["revision"], row["limit"]) != (
                identity(user),
                key,
                revision,
                LIMIT,
            ):
                raise ValueError(f"Unexpected generation provenance in {name}")
            parsed_fields = parse_reply(row["raw"], item["choices"])
            if any(row[key] != value for key, value in parsed_fields.items()):
                raise ValueError(
                    f"Cached parser fields differ from fresh parse in {name}"
                )
            parsed += row["answer"] is not None
            strict += row["strict_valid"]
            correct += row["answer"] == labels[uid]["gold"]
            limited += row["output_tokens"] >= LIMIT
            boxed += bool(re.search(r"\\boxed\s*\{", row["raw"]))
        diagnostics[name] = {
            "parsed": parsed,
            "strict": strict,
            "correct": correct,
            "at_token_limit": limited,
            "contains_box": boxed,
        }
    return {
        "scope": "same-item development format diagnosis, not candidate selection",
        "n": len(items),
        "revision": revision,
        "limit": LIMIT,
        "protocols": diagnostics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    c = commands.add_parser("collect")
    c.add_argument("manifest", type=Path)
    c.add_argument("out", type=Path)
    s = commands.add_parser("score")
    s.add_argument("root", type=Path)
    s.add_argument("baseline", type=Path)
    s.add_argument("revised", type=Path)
    s.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "collect":
        collect(
            args.manifest, args.out, Path(os.environ["MODEL_M"]), os.environ["REV_M"]
        )
    else:
        result = score(args.root, args.baseline, args.revised)
        with args.out.open("x") as f:
            f.write(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
