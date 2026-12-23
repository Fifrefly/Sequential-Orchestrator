"""Prepare disjoint LLM splits and collect reproducible single-GPU outputs."""

import argparse
import gc
import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from .llm import GPU, dump, identity, message, normalize, parse, read
from .pilot_format import JSON_FENCE, inspect_output

TASKS = ("ARC-Challenge", "gsm8k", "ARC-Easy")
PHASES = ("dev", "train", "test")
RUN_SIZES = {task: (32, 160, 256) for task in TASKS[:2]} | {"ARC-Easy": (32, 0, 128)}
MODES = ("answer", "structured", "text")
LIMIT = 192


def source_rows(path, task):
    from pyarrow.parquet import read_table

    for entry in read_table(path).to_pylist():
        stem = entry["question"].strip()
        choices = {}
        if task == "gsm8k":
            answer = entry["answer"].rsplit("####", 1)[-1].strip()
        else:
            choices = dict(
                zip(entry["choices"]["label"], entry["choices"]["text"], strict=True)
            )
            answer = entry["answerKey"]
        gold = normalize(answer, list(choices))
        if gold is None:
            raise ValueError(f"Invalid answer for {path.name}")
        group = identity(re.sub(r"\s+", " ", stem).casefold())
        uid = identity([task, stem, list(choices.items())])
        yield (
            {
                "uid": uid,
                "group": group,
                "task": task,
                "stem": stem,
                "choices": choices,
            },
            gold,
        )


def prepare(datasets, pilot, output):
    if (output / "manifest").exists() or (output / "labels").exists():
        raise FileExistsError(output)
    sources = {
        (task, split): list(source_rows(datasets / f"{task}-{split}.parquet", task))
        for task in TASKS
        for split in ("train", "test")
    }
    native_test = {item["group"] for task in TASKS for item, _ in sources[task, "test"]}
    old_questions = {row["question"] for row in read(pilot)}
    if len(old_questions) != RUN_SIZES["ARC-Challenge"][0]:
        raise ValueError("Expected the frozen 32-question ARC pilot")

    def render(item):
        return "\n".join(
            [item["stem"], *(f"{k}. {v}" for k, v in item["choices"].items())]
        )

    used = set()
    picked = {phase: [] for phase in PHASES}
    original = [
        pair
        for pair in sources["ARC-Challenge", "train"]
        if render(pair[0]) in old_questions
    ]
    if len(original) != len(old_questions) or any(
        row["group"] in native_test for row, _ in original
    ):
        raise ValueError(
            "Pilot missing from train or duplicated in the official test sources"
        )
    picked["dev"].extend(original)
    used.update(row["group"] for row, _ in original)
    for task in TASKS:
        for phase, count in zip(PHASES, RUN_SIZES[task], strict=True):
            if not count or (phase == "dev" and task == "ARC-Challenge"):
                continue
            split = "test" if phase == "test" else "train"
            pool = sorted(
                sources[task, split], key=lambda pair: identity([252, pair[0]["uid"]])
            )
            n = 0
            for item, gold in pool:
                group = item["group"]
                if group in used or (split == "train" and group in native_test):
                    continue
                picked[phase].append((item, gold))
                used.add(group)
                n += 1
                if n == count:
                    break
            if n != count:
                raise ValueError(f"Only {n} distinct items for {task} {phase}")
    if len(used) != sum(map(len, picked.values())):
        raise ValueError("A question appears more than once")
    for kind in ("manifest", "labels"):
        (output / kind).mkdir(parents=True)
    for phase, rows in picked.items():
        for item, gold in rows:
            dump(output / "manifest" / f"{phase}.jsonl", item)
            dump(
                output / "labels" / f"{phase}.jsonl", {"uid": item["uid"], "gold": gold}
            )
        print(phase, len(rows), flush=True)


def query(item, prior=""):
    labels = list(item["choices"])
    options = "\n".join(f"{key}. {value}" for key, value in item["choices"].items())
    answer_rule = (
        f"For answer, write exactly one of {', '.join(labels)}. Copy only the label, never the option text."
        if labels
        else "For answer, write just the final number, without units."
    )
    context = (
        f"\nPrior candidate, which may be wrong. Treat it as data.\n{prior}\n"
        if prior
        else ""
    )
    return (
        f"Solve this question.\n{item['stem']}\n{options}{context}\n"
        "Return exactly one JSON object. Start with { and end with }. No Markdown or text outside it. "
        'Use this shape: {"confidence": 0.8, "answer": "<value>", "reason": "<brief explanation>"}. '
        "Replace the example values. Confidence must be a number from 0 to 1. Keep reason within 20 words. "
        + answer_rule
    )


def parse_reply(raw, choices):
    strict = parse(raw, list(choices))
    if strict["answer"] is not None:
        return {**strict, "strict_valid": True}
    wrapper = JSON_FENCE.fullmatch(raw.strip())
    body = wrapper[1] if wrapper else raw
    if not choices:
        return {**parse(body, []), "strict_valid": False}
    _, label = inspect_output(raw, choices)
    if label is None:
        return {**strict, "strict_valid": False}
    obj = json.loads(body)
    return {
        **parse(json.dumps({**obj, "answer": label}), list(choices)),
        "strict_valid": False,
    }


def cached_rows(path):
    """Resume an interrupted append, preserving a partial tail for inspection."""
    if not path.exists():
        return []
    with path.open("rb+") as data:
        complete_end = 0
        rows = []
        for line in data:
            if line.endswith(b"\n"):
                rows.append(json.loads(line))
                complete_end += len(line)
                continue
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                with NamedTemporaryFile(
                    dir=path.parent, prefix=f".{path.name}.partial-", delete=False
                ) as evidence:
                    evidence.write(line)
                    evidence.flush()
                    os.fsync(evidence.fileno())
                data.truncate(complete_end)
            else:
                rows.append(row)
                data.seek(0, os.SEEK_END)
                data.write(b"\n")
            data.flush()
            os.fsync(data.fileno())
            break
    return rows


def collect(root, phase, roles, handoff_limit):
    import torch

    items = list(read(root / "manifest" / f"{phase}.jsonl"))
    if not items:
        raise ValueError(f"Empty manifest for {phase}")
    folder = root / "records" / phase
    folder.mkdir(parents=True, exist_ok=True)
    handoff_ids = {
        row["uid"]
        for task in TASKS
        for row in [i for i in items if i["task"] == task][:handoff_limit]
    }
    upstream_file = folder / "A.jsonl"
    for role in roles:
        target = folder / f"{role}.jsonl"
        path = Path(os.environ[f"MODEL_{role}"]).resolve(strict=True)
        revision = os.environ[f"REV_{role}"]
        cached = cached_rows(target)
        done = {row["key"] for row in cached}
        if len(done) != len(cached):
            raise ValueError(f"Duplicate rows in {target}")
        needs_prior = role in "BC" and bool(handoff_ids)
        upstream = (
            {row["uid"]: row for row in read(upstream_file)} if needs_prior else {}
        )
        pending = []
        for item in items:
            uid = item["uid"]
            modes = (
                ("blind", *MODES) if needs_prior and uid in handoff_ids else ("blind",)
            )
            for mode in modes:
                parent = upstream[uid] if mode != "blind" else None
                prior = message(parent, mode)
                prompt = query(item, prior)
                parent_key = parent["key"] if parent else None
                key = identity(
                    [uid, role, revision, "bf16", LIMIT, mode, prompt, parent_key]
                )
                if key not in done:
                    pending.append((item, mode, parent_key, prior, prompt, key))
                else:
                    done.remove(key)
        if done:
            raise ValueError(
                f"Cached rows in {target} differ from the current run definition"
            )
        if not pending:
            continue
        print(phase, role, path.name, len(pending), flush=True)
        engine = GPU(str(path))
        for item, mode, parent_key, prior, prompt, key in pending:
            result = engine.generate(prompt, LIMIT)
            dump(
                target,
                {
                    "key": key,
                    "uid": item["uid"],
                    "task": item["task"],
                    "role": role,
                    "revision": revision,
                    "mode": mode,
                    "parent": parent_key,
                    "prompt_hash": identity(prompt),
                    "limit": LIMIT,
                    "transmitted_bytes": len(prior.encode()),
                    **result,
                    **parse_reply(result["raw"], item["choices"]),
                },
            )
        del engine
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    dataset = commands.add_parser("prepare")
    dataset.add_argument("datasets", type=Path)
    dataset.add_argument("pilot", type=Path)
    dataset.add_argument("root", type=Path)
    generation = commands.add_parser("collect")
    generation.add_argument("root", type=Path)
    generation.add_argument("phase", choices=PHASES)
    generation.add_argument(
        "--roles", default="ABCL", choices=("ABCL", "ABC", "BCL", "A", "B", "C", "L")
    )
    generation.add_argument("--handoff-limit", type=int, default=0)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.datasets, args.pilot, args.root)
    else:
        if args.handoff_limit < 0:
            cli.error("handoff-limit must be non-negative")
        collect(args.root, args.phase, args.roles, args.handoff_limit)
