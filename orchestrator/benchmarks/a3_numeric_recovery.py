"""Regenerate only A3 handoffs whose payload changes after sender number recovery."""

import argparse
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path

from . import a3_numeric_handoffs as a3

PROTOCOL = "a3-sender-number-recovery-v1"
L40_PROTOCOL = "a3-sender-number-recovery-l40-paired-v1"
BASELINE = {
    "A.jsonl": "849f69c920604881783d2483aba8e788cd757fe92e8c6bc67e4a40292c6f08fc",
    "B.jsonl": "fee9b246c035bf0f21cfefa56c25a939b50f104c9da47b9cdb021f5f5d152c34",
    "C.jsonl": "f5e84ae82cae7814a576fbb30eb6374e3e7c2164631e6dc33ce8e9539da1bd79",
    "run.json": "5e459400748a603a0198e77a88773571fc482f21fdc01bce5dca009239a43884",
}
MODES = ("answer", "answer_explanation")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def changes(items, before):
    pending = {}
    for item in items:
        uid = item["uid"]
        parent = before["A", "blind", uid]
        original = a3.reply(parent["raw"])
        updated = a3.reply(parent["raw"], accept_json_number=True)
        if original["explanation"] != updated["explanation"] or (
            original["answer"] is not None and original["answer"] != updated["answer"]
        ):
            raise ValueError("Only a previously missing sender answer can change")
        if original["answer"] == updated["answer"]:
            continue
        for role in "BC":
            for mode in MODES:
                slot = role, mode, uid
                row = before[slot]
                prior = a3.message(updated, mode)
                query = a3.prompt(item, prior)
                wire = prior.encode("utf-8")
                pending[slot] = (
                    query,
                    {
                        **{
                            k: row[k]
                            for k in (
                                "uid",
                                "role",
                                "mode",
                                "parent",
                                "model",
                                "precision",
                                "limit",
                            )
                        },
                        "protocol": PROTOCOL,
                        "original_key": row["key"],
                        "sender_raw_sha256": sha(parent["raw"].encode("utf-8")),
                        "key": a3.identity(
                            [PROTOCOL, row["key"], parent["raw"], wire.hex(), query]
                        ),
                        "message": prior,
                        "message_sha256": sha(wire),
                        "prompt_sha256": sha(query.encode("utf-8")),
                        "transmitted_bytes": len(wire),
                    },
                )
    return pending


def load(dev, baseline):
    for name, digest in BASELINE.items():
        if sha((baseline / name).read_bytes()) != digest:
            raise ValueError(f"Baseline file differs from verified job 1171513: {name}")
    cfg = a3.run_config(baseline)
    items = a3.dev_items(dev)
    before = a3.process(items, baseline, cfg)
    planned = changes(items, before)
    if len(before) != 63 or Counter((r, m) for r, m, _ in planned) != {
        (r, m): 5 for r in "BC" for m in MODES
    }:
        raise ValueError("Baseline does not produce the registered 20 changed handoffs")
    return items, cfg, before, planned


def l40_plan(items, before, changed):
    by_uid = {item["uid"]: item for item in items}
    plan = {}
    for index, (slot, new) in enumerate(changed.items()):
        old = before[slot]
        old_query = a3.prompt(by_uid[slot[2]], old["message"])
        if sha(old_query.encode("utf-8")) != old["prompt_sha256"]:
            raise ValueError("Reconstructed old prompt disagrees with archived prompt")
        pair = (("control", (old_query, old)), ("recovered", new))
        if index // (2 * len(MODES)) % 2:
            pair = pair[::-1]
        for arm, (query, record) in pair:
            metadata = {
                **{
                    k: record[k]
                    for k in (
                        "uid",
                        "role",
                        "mode",
                        "parent",
                        "model",
                        "precision",
                        "limit",
                        "message",
                        "message_sha256",
                        "prompt_sha256",
                        "transmitted_bytes",
                    )
                },
                "protocol": L40_PROTOCOL,
                "arm": arm,
                "original_key": old["key"],
                "key": a3.identity([L40_PROTOCOL, arm, record["key"], query]),
            }
            plan[(*slot, arm)] = query, metadata
    return plan


def regenerated(plan, out, factory=None):
    result = {}
    for role in "BC":
        path = out / f"{role}.jsonl"
        old = (
            list(a3.cached_rows(path))
            if factory is not None
            else [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        )
        by_key = {r["key"]: r for r in old}
        if len(by_key) != len(old):
            raise ValueError(f"Duplicate generation keys: {path}")
        todo = []
        for slot, (query, metadata) in plan.items():
            if slot[0] != role:
                continue
            if (row := by_key.pop(metadata["key"], None)) is None:
                todo.append((slot, query, metadata))
            elif any(row.get(k) != v for k, v in metadata.items()):
                raise ValueError(f"Cache metadata differs: {path}")
            else:
                result[slot] = row
        if by_key or (todo and factory is None):
            raise ValueError(f"Unexpected or missing generation records: {path}")
        if not todo:
            continue
        print(f"A3 numeric recovery {role}: {len(todo)} pending prompts", flush=True)
        engine = factory(role)
        try:
            for slot, query, metadata in todo:
                row = {**engine.generate(query, metadata["limit"]), **metadata}
                a3.dump(path, row)
                result[slot] = row
        finally:
            del engine
            gc.collect()
    return result


def paired(reference, revised):
    outcomes = list(zip(reference, revised, strict=True))
    corrected = sum(not a and b for a, b in outcomes)
    harmed = sum(a and not b for a, b in outcomes)
    return {
        "n": len(outcomes),
        "before_correct": sum(a for a, _ in outcomes),
        "after_correct": sum(b for _, b in outcomes),
        "corrected": corrected,
        "harmed": harmed,
        "net": corrected - harmed,
    }


def score(items, labels, before, revised):
    rows = []
    for item in items:
        uid = item["uid"]
        gold = labels[uid]
        sender = before["A", "blind", uid]
        old_a = a3.reply(sender["raw"])
        new_a = a3.reply(sender["raw"], accept_json_number=True)
        extraction = a3.explanation_audit(new_a["explanation"], new_a["answer"], gold)
        cells = {}
        for role in "BC":
            for mode in ("blind", *a3.HANDOFFS):
                slot = role, mode, uid
                old = before[slot]
                new = revised.get(slot, old)
                cells[f"{role}_{mode}"] = {
                    "regenerated": slot in revised,
                    **{
                        version: {
                            **{
                                k: record[k]
                                for k in ("key", "message", "transmitted_bytes")
                            },
                            "answer": (answer := a3.reply(record["raw"])["answer"]),
                            "correct": answer == gold,
                        }
                        for version, record in (("before", old), ("after", new))
                    },
                }
        rows.append(
            {
                "uid": uid,
                "sender_before": old_a["answer"],
                "sender_after": new_a["answer"],
                "sender_after_correct": new_a["answer"] == gold,
                "sender_recovered": old_a["answer"] != new_a["answer"],
                "no_call_correct": extraction["extracted_answer"] == gold,
                "cells": cells,
            }
        )

    def accuracy(group, slot, version):
        return [r["cells"][slot][version]["correct"] for r in group]

    contrasts, explanations = {}, {}
    for group_name, group in (
        ("all_items", rows),
        ("changed_items", [r for r in rows if r["sender_recovered"]]),
    ):
        contrasts[group_name] = {
            name: paired(
                accuracy(group, name, "before"), accuracy(group, name, "after")
            )
            for name in rows[0]["cells"]
        }
        explanations[group_name] = {
            role: paired(
                accuracy(group, f"{role}_answer", "after"),
                accuracy(group, f"{role}_answer_explanation", "after"),
            )
            for role in "BC"
        }
    return rows, {
        "protocol": PROTOCOL,
        "scope": "Seven locked development questions; only changed prompts regenerated; no latency comparison",
        "n": len(rows),
        "new_generations": len(revised),
        "reused_generations": len(before) - len(revised),
        "sender_recovered": sum(r["sender_recovered"] for r in rows),
        "sender_recovered_correct": sum(
            r["sender_recovered"] and r["sender_after_correct"] for r in rows
        ),
        "no_call_correct": sum(r["no_call_correct"] for r in rows),
        "recovered_vs_original": contrasts,
        "answer_plus_explanation_vs_answer_after_recovery": explanations,
    }


def l40_score(items, labels, before, plan, collected, device):
    controls = {slot[:3]: r for slot, r in collected.items() if slot[3] == "control"}
    revised = {slot[:3]: r for slot, r in collected.items() if slot[3] == "recovered"}
    if controls.keys() != plan.keys() or revised.keys() != plan.keys():
        raise ValueError("Expected fresh old and new messages for every changed path")
    rows, summary = score(items, labels, before | controls, revised)
    _, old_control_summary = score(items, labels, before, controls)
    summary.update(
        protocol=L40_PROTOCOL,
        scope="Seven locked development questions; changed paths compared within one L40",
        device=device,
        new_generations=len(collected),
        control_generations=len(controls),
        recovered_generations=len(revised),
        l40_control_vs_archived_a40=old_control_summary["recovered_vs_original"],
    )
    return rows, summary


def write_results(out, rows, summary):
    with (out / "paired.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "plan-l40", "collect", "score"))
    parser.add_argument("dev", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action in ("collect", "score") and args.out is None:
        parser.error("collect and score require an output directory")
    items, cfg, before, plan = load(args.dev, args.baseline)
    if args.action in ("plan", "plan-l40"):
        if args.action == "plan-l40":
            plan = l40_plan(items, before, plan)
        print(json.dumps([metadata for _, metadata in plan.values()], indent=2))
    elif args.action == "collect":
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("Use exactly one visible CUDA device")
        name = torch.cuda.get_device_name(0)
        if not ({"A40", "L40"} & set(name.split())):
            raise RuntimeError(f"Unexpected GPU: {name}; expected A40 or L40")
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if args.out.resolve() == args.baseline.resolve():
            parser.error("output cannot be the original cache")
        args.out.mkdir(parents=True, exist_ok=True)
        if "L40" in name.split():
            plan = l40_plan(items, before, plan)
            device = {
                "device": name,
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "protocol": L40_PROTOCOL,
            }
            path = args.out / "device.json"
            try:
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(device, stream)
            except FileExistsError:
                if device != json.loads(path.read_text(encoding="utf-8")):
                    raise ValueError("L40 cache device provenance differs")
        elif (args.out / "device.json").exists():
            raise ValueError("Cannot use the L40 paired cache on A40")

        def factory(role):
            torch.cuda.empty_cache()
            return a3.GPU(cfg["models"][role]["path"], cfg["precision"])

        regenerated(plan, args.out, factory)
    else:
        labels = a3.dev_labels(args.dev, items)
        device_path = args.out / "device.json"
        if device_path.exists():
            device = json.loads(device_path.read_text(encoding="utf-8"))
            if (
                device["protocol"] != L40_PROTOCOL
                or "L40" not in device["device"].split()
            ):
                raise ValueError("Unexpected same-card cache provenance")
            collected = regenerated(l40_plan(items, before, plan), args.out)
            rows, summary = l40_score(items, labels, before, plan, collected, device)
        else:
            rows, summary = score(items, labels, before, regenerated(plan, args.out))
        write_results(args.out, rows, summary)


if __name__ == "__main__":
    main()
