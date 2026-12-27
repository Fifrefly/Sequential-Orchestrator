"""Compare literal-masked A3 messages without using gold during generation."""

import argparse
import json
from collections import Counter
from pathlib import Path

from . import a3_numeric_handoffs as a3
from . import a3_numeric_recovery as recovery
from . import a3_numeric_wave as wave

PROTOCOL = "a3-numeric-explanation-masking-v1"
MANIFEST = "827f3d4d4e72c64fe33758800910b11cb7f05ba1b53d7ffd0ec4e2bde28ff606"
LABELS = "48bbd3515731b3eeb2de38e3783a180a90fbbb133b186378acbd618e832a0c08"
BASELINE = {
    "A.jsonl": "82e686910dffb0d7a73f266ad7d4b2cf3d58744913f19bc89c876821f22b0be6",
    "B.jsonl": "454448f845e245faf1825e7fd4f032ad6ba965e753d7dc1cbef2f9bce49fe94d",
    "C.jsonl": "fb4dda4c3b9460492215782665cb2e72adba566d9a17f859659662dfd785781f",
    "run.json": "9738a08f379694c39b1fbd851869fa9a74c6168bcc5611d5e3752250c6a9ec0f",
}
ARMS = ("answer", "full", "mask-sender", "mask-all")
MASK = "[number]"
CONTRASTS = (
    ("full", "mask-all"),
    ("answer", "mask-all"),
    ("full", "mask-sender"),
    ("answer", "full"),
)


def masked(explanation, *, all_literals=False, sender=None):
    if explanation is None or (not all_literals and sender is None):
        return explanation

    def replace(match):
        value = a3.exact(match[0])
        return (
            MASK
            if value is not None and (all_literals or value == sender)
            else match[0]
        )

    return a3.NUMERIC_LITERAL.sub(replace, explanation)


def messages(sender):
    original = sender["explanation"]
    return {
        "answer": a3.message(sender, "answer"),
        "full": a3.message(sender, "answer_explanation"),
        "mask-sender": a3.message(
            {**sender, "explanation": masked(original, sender=sender["answer"])},
            "answer_explanation",
        ),
        "mask-all": a3.message(
            {**sender, "explanation": masked(original, all_literals=True)},
            "answer_explanation",
        ),
    }


def load(root, baseline):
    for name, digest in BASELINE.items():
        if recovery.sha((baseline / name).read_bytes()) != digest:
            raise ValueError(f"Archive differs from certified development wave: {name}")
    items, digest = wave.inputs(root)
    cfg = a3.run_config(baseline, protocol=wave.PROTOCOL)
    if digest != MANIFEST or digest != cfg["manifest_sha256"]:
        raise ValueError("Masking applies only to the earlier 21-item development wave")
    return items, cfg, a3.process(items, baseline, cfg)


def plans(items, cfg, prior):
    plan, aliases = {}, {}
    for role_index, role in enumerate("BC"):
        for index, item in enumerate(items):
            uid = item["uid"]
            parent = prior["A", "blind", uid]
            inputs = messages(a3.reply(parent["raw"], accept_json_number=True))
            for arm, mode in (("answer", "answer"), ("full", "answer_explanation")):
                if inputs[arm] != prior[role, mode, uid]["message"]:
                    raise ValueError(
                        f"Old message does not match reconstruction: {role}/{mode}"
                    )
            offset = (index + role_index) % len(ARMS)
            groups = {}
            for arm in ARMS[offset:] + ARMS[:offset]:
                groups.setdefault(inputs[arm], []).append(arm)
            for message, arms in groups.items():
                wire = message.encode("utf-8")
                query = a3.prompt(item, message)
                model = cfg["models"][role]
                key = a3.identity(
                    [
                        PROTOCOL,
                        role,
                        uid,
                        model,
                        parent["key"],
                        wire.hex(),
                        query,
                        cfg["precision"],
                        cfg["limit"],
                    ]
                )
                slot = role, uid, key
                plan[slot] = (
                    query,
                    {
                        "key": key,
                        "uid": uid,
                        "role": role,
                        "arms": sorted(arms),
                        "parent": parent["key"],
                        "model": model,
                        "precision": cfg["precision"],
                        "limit": cfg["limit"],
                        "protocol": PROTOCOL,
                        "message": message,
                        "message_sha256": recovery.sha(wire),
                        "prompt_sha256": recovery.sha(query.encode("utf-8")),
                        "transmitted_bytes": len(wire),
                    },
                )
                for arm in arms:
                    aliases[role, uid, arm] = slot
    return plan, aliases


def score(items, labels, aliases, collected):
    paired = []
    for item in items:
        uid = item["uid"]
        gold = labels[uid]
        cells = {}
        for role in "BC":
            for arm in ARMS:
                row = collected[aliases[role, uid, arm]]
                reply = a3.reply(row["raw"], accept_json_number=True)
                message = json.loads(row["message"])
                lexical = a3.explanation_audit(
                    message.get("explanation"), message["answer"], gold
                )
                cells[f"{role}_{arm}"] = {
                    "key": row["key"],
                    "correct": reply["answer"] == gold,
                    "valid": reply["answer"] is not None,
                    "answer_explicitly_correct": message["answer"] == gold,
                    "literal_gold_in_explanation": lexical["contains_gold"],
                    "transmitted_bytes": row["transmitted_bytes"],
                }
        paired.append({"uid": uid, "category": item["category"], "cells": cells})

    def contrast(role, before, after):
        ref, target = f"{role}_{before}", f"{role}_{after}"

        def summarize(rows):
            return recovery.paired(
                (r["cells"][ref]["correct"] for r in rows),
                (r["cells"][target]["correct"] for r in rows),
            )

        changed = [
            r for r in paired if r["cells"][ref]["key"] != r["cells"][target]["key"]
        ]
        return {"all_items": summarize(paired), "prompt_changed": summarize(changed)}

    summary = {
        "protocol": PROTOCOL,
        "scope": "Same 21 development items; same-job L40 recipient comparisons",
        "n": len(paired),
        "generation_records": len(collected),
        "aliased_calls_avoided": len(aliases) - len(collected),
        "cells": {
            name: {
                field: sum(r["cells"][name][field] for r in paired)
                for field in (
                    "correct",
                    "valid",
                    "answer_explicitly_correct",
                    "literal_gold_in_explanation",
                    "transmitted_bytes",
                )
            }
            for name in paired[0]["cells"]
        },
        "contrasts": {
            role: {
                f"{after}_vs_{before}": contrast(role, before, after)
                for before, after in CONTRASTS
            }
            for role in "BC"
        },
    }
    return paired, summary


def collect(out, cfg, plan):
    import torch

    if (
        torch.cuda.device_count() != 1
        or "L40" not in torch.cuda.get_device_name(0).split()
    ):
        raise RuntimeError("Expected one NVIDIA L40")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    a3.run_config(
        out,
        {
            "protocol": PROTOCOL,
            "manifest_sha256": MANIFEST,
            "archive_sha256": BASELINE,
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
        },
        protocol=PROTOCOL,
    )

    def factory(role):
        torch.cuda.empty_cache()
        return a3.GPU(cfg["models"][role]["path"], cfg["precision"])

    recovery.regenerated(plan, out, factory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "collect", "score"))
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    args = parser.parse_args()
    if args.action != "plan" and args.out is None:
        parser.error("collect and score require a result directory")
    items, cfg, prior = load(args.root, args.baseline)
    plan, aliases = plans(items, cfg, prior)
    if args.action == "plan":
        print(json.dumps([meta for _, meta in plan.values()], indent=2))
    elif args.action == "collect":
        collect(args.out, cfg, plan)
    else:
        generation = a3.run_config(args.out, protocol=PROTOCOL)
        if (
            generation["manifest_sha256"] != MANIFEST
            or generation["archive_sha256"] != BASELINE
        ):
            raise ValueError("Unexpected masking run provenance")
        labels = {
            r["uid"]: a3.exact(r["gold"])
            for r in a3.locked_rows(
                args.root / "labels/dev.jsonl",
                LABELS,
            )
        }
        if labels.keys() != {r["uid"] for r in items} or None in labels.values():
            raise ValueError("Unexpected development labels")
        rows, summary = score(
            items, labels, aliases, recovery.regenerated(plan, args.out)
        )
        summary["generations_by_role"] = Counter(slot[0] for slot in plan)
        a3.write_score(args.out, rows, summary)
        print(json.dumps(summary["contrasts"], indent=2))


if __name__ == "__main__":
    main()
