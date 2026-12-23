"""Paired GSM8K output-order, answer extraction and text handoff experiment."""

import argparse
import csv
import gc
import hashlib
import json
import os
import re
from pathlib import Path
from statistics import mean

from .llm import GPU, dump, identity, message, normalize, read
from .llm_formal import LIMIT, cached_rows, parse_reply, query, source_rows

ORDERS = ("answer-first", "reason-first")
ROLES = "ALC"
N_TEST = 64
N_DEV = 3
MAX_PRIOR_BYTES = 192 - 48
NUMBER = re.compile(r"(?<![\d.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def extracted(reason):
    tokens = NUMBER.findall(reason)
    return normalize(tokens[-1], []) if tokens else None


def prepare(root, formal, dataset):
    dev = [q for q in read(formal / "manifest/dev.jsonl") if q["task"] == "gsm8k"]
    dev_gold = {r["uid"]: r["gold"] for r in read(formal / "labels/dev.jsonl")}
    used = {
        q["group"]
        for phase in ("dev", "train", "test")
        for q in read(formal / "manifest" / f"{phase}.jsonl")
    }
    fresh = []
    for item, gold in sorted(
        source_rows(dataset, "gsm8k"), key=lambda pair: identity([7101, pair[0]["uid"]])
    ):
        if item["group"] not in used:
            used.add(item["group"])
            fresh.append((item, gold))
        if len(fresh) == N_TEST:
            break
    if len(fresh) != N_TEST or len(dev) < N_DEV:
        raise ValueError("Insufficient disjoint items")
    payload = {
        "data_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "dev": [{"item": q, "gold": dev_gold[q["uid"]]} for q in dev[:N_DEV]],
        "test": [{"item": q, "gold": gold} for q, gold in fresh],
    }
    with (root / "gsm-manifest.json").open("x") as output:
        json.dump(payload, output, indent=2)
        output.write("\n")


def ordered_query(item, order, prior=""):
    base = query(item, prior)
    if order == "reason-first":
        base = base.replace(
            '"answer": "<value>", "reason": "<brief explanation>"',
            '"reason": "<brief explanation>", "answer": "<value>"',
        )
    fields = (
        "confidence, answer, reason"
        if order == "answer-first"
        else "confidence, reason, answer"
    )
    return base + f" Output the keys in this exact order: {fields}."


def collect(root):
    import torch

    manifest = json.loads((root / "gsm-manifest.json").read_text())
    for split in ("dev", "test"):
        for role in ROLES:
            target = root / f"{split}-{role}.jsonl"
            existing = {r["key"]: r for r in cached_rows(target)}
            upstream = (
                {(r["uid"], r["order"]): r for r in read(root / f"{split}-A.jsonl")}
                if role == "C"
                else {}
            )
            pending = []
            rev = os.environ[f"REV_{role}"]
            for example in manifest[split]:
                item = example["item"]
                uid = item["uid"]
                for order in ORDERS:
                    parent = upstream.get((uid, order))
                    prior = message(parent, "text") if role == "C" else ""
                    sent = len(prior.encode("utf8"))
                    if role == "C" and (sent > MAX_PRIOR_BYTES or not parent["reason"]):
                        continue
                    prompt = ordered_query(item, order, prior)
                    parent_key = parent["key"] if parent else None
                    key = identity(
                        [uid, rev, role, order, LIMIT, "bf16", prompt, parent_key]
                    )
                    if existing.pop(key, None) is None:
                        pending.append((uid, order, key, sent, prompt, parent_key))
            if existing:
                raise ValueError("Previous records conflict with this run")
            if not pending:
                continue
            engine = GPU(os.environ[f"MODEL_{role}"])
            print(split, role, len(pending), flush=True)
            for uid, order, key, sent, prompt, parent_key in pending:
                result = engine.generate(prompt, LIMIT)
                parsed = parse_reply(result["raw"], {})
                output_keys = []
                try:
                    obj = json.loads(result["raw"])
                    if isinstance(obj, dict):
                        output_keys = list(obj)
                except ValueError:
                    pass
                expected = (
                    ["confidence", "answer", "reason"]
                    if order == "answer-first"
                    else ["confidence", "reason", "answer"]
                )
                dump(
                    target,
                    dict(
                        uid=uid,
                        order=order,
                        key=key,
                        revision=rev,
                        prior_bytes=sent,
                        parent=parent_key,
                        ordered=output_keys == expected,
                        **result,
                        **parsed,
                    ),
                )
            del engine
            gc.collect()
            torch.cuda.empty_cache()


def metrics(root, output):
    import numpy as np

    from orchestrator.selection.core import interval

    manifest = json.loads((root / "gsm-manifest.json").read_text())
    test = manifest["test"]
    ref = {
        a: {(r["uid"], r["order"]): r for r in read(root / f"test-{a}.jsonl")}
        for a in ROLES
    }
    scores = {}
    items = []
    for order in ORDERS:
        per = []
        for example in test:
            uid, gold = example["item"]["uid"], example["gold"]
            key = uid, order
            a, large = (ref[role][key] for role in "AL")
            c = ref["C"].get(key)
            sent = len(message(a, "text").encode("utf8"))
            assert (c is not None) == (sent <= MAX_PRIOR_BYTES and bool(a["reason"]))
            if c:
                assert c["parent"] == a["key"] and c["prior_bytes"] == sent
            per.append(
                {
                    "uid": uid,
                    "order": order,
                    "A": int(a["answer"] == gold),
                    "L": int(large["answer"] == gold),
                    "A_extract": int(extracted(a["reason"]) == gold),
                    "L_extract": int(extracted(large["reason"]) == gold),
                    "A_to_C": int((c or a)["answer"] == gold),
                    "A_valid": a["answer"] is not None,
                    "L_valid": large["answer"] is not None,
                    "A_ordered": a["ordered"],
                    "L_ordered": large["ordered"],
                    "A_limited": a["output_tokens"] >= LIMIT,
                    "L_limited": large["output_tokens"] >= LIMIT,
                    "C_valid": bool(c and c["answer"] is not None),
                    "called_C": bool(c),
                    "over_budget": sent > MAX_PRIOR_BYTES,
                    "wire_bytes": c["prior_bytes"] if c else 0,
                    "seconds_A": a["seconds"],
                    "seconds_L": large["seconds"],
                    "seconds_A_C": a["seconds"] + (c["seconds"] if c else 0),
                }
            )
        items.extend(per)
        scores[order] = {
            key: np.array([int(r[key]) for r in per])
            for key in ("A", "L", "A_extract", "L_extract", "A_to_C")
        }
    summary = []
    pairs = [
        (f"{a} order", scores[ORDERS[1]][a], scores[ORDERS[0]][a])
        for a in scores[ORDERS[0]]
    ]
    for order in ORDERS:
        for high, low in (
            ("A_extract", "A"),
            ("L_extract", "L"),
            ("A_to_C", "A"),
            ("A_to_C", "A_extract"),
            ("A_to_C", "L"),
        ):
            pairs.append(
                (f"{order} {high}-{low}", scores[order][high], scores[order][low])
            )
    for name, high, low in pairs:
        diff = high - low
        change, ci_low, ci_high = interval(diff)
        summary.append(
            {
                "contrast": name,
                "correct": int(high.sum()),
                "baseline": int(low.sum()),
                "n": len(diff),
                "delta": change,
                "lower": ci_low,
                "upper": ci_high,
                "wins": int((diff > 0).sum()),
                "losses": int((diff < 0).sum()),
            }
        )
    for file, rows in (("gsm-items.csv", items), ("gsm-paired.csv", summary)):
        with (output / file).open("x", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for order in ORDERS:
        per = [r for r in items if r["order"] == order]
        print(
            order, sum(r["called_C"] for r in per), mean(r["seconds_A_C"] for r in per)
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    prepare_cli = actions.add_parser("prepare")
    prepare_cli.add_argument("root", type=Path)
    prepare_cli.add_argument("formal", type=Path)
    prepare_cli.add_argument("dataset", type=Path)
    collect_cli = actions.add_parser("collect")
    collect_cli.add_argument("root", type=Path)
    score_cli = actions.add_parser("score")
    score_cli.add_argument("root", type=Path)
    score_cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.formal, args.dataset)
    elif args.action == "collect":
        collect(args.root)
    else:
        metrics(args.root, args.output)
