"""A4: measure fixed, in-process paths on the original MMLU-Pro development slice.

Report descriptive medians and item-paired differences, not tail percentiles.
A/B/C share one residency regime; L runs alone afterward. Comparisons with L
therefore also reflect different residency and block order. Handoff bytes
count compact UTF-8 application payload only, not network traffic. Neither the
handoff nor the fixed output rule represents A2 or adaptive S2/S3.
"""

import argparse
import gc
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from statistics import median

from .llm import GPU
from .llm_formal import LIMIT, parse_reply, query

DEV_ROOT = Path(__file__).resolve().parents[2] / "runs/two-week-a-dev-20261225/mmlu"
LOCK = {
    "manifest": (
        45282,
        "a85395df9e71bcba2eb7fb1251d8c07653f8752da46fc68e5e2dfbfbcf882162",
    ),
    "labels": (
        4984,
        "f9b480075e724ab4ae553aa29c1966ab69ff3221a2cc49962e3ca501c70a455e",
    ),
}
REVISIONS = {
    "A": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "B": "c170c708c41dac9275d15a8fff4eca08d52bab71",
    "C": "fcdab600285a1a9288ed2b08a38e2499bb9cca79",
    "L": "40c069824f4251a91eefaf281ebe4c544efd3e18",
}
PATHS = {"A": ("A",), "A->B": ("A", "B"), "A->C": ("A", "C"), "L": ("L",)}
ABC = ("A", "A->B", "A->C")
MEASURES = ("end_to_end_seconds", "gpu_generation_seconds")


def locked_rows(dev_root, kind):
    path = dev_root / kind / "dev.jsonl"
    size, digest = LOCK[kind]
    if path.stat().st_size != size:
        raise ValueError(f"Not the original 56-item development {kind}: {path}")
    with path.open("rb") as stream:
        data = stream.read(size + 1)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Development {kind} SHA-256 mismatch: {path}")
    return [json.loads(line) for line in data.splitlines()]


def select_items(dev_root):
    fields = ("uid", "category", "source_id", "stem", "choices")
    items = [
        {key: row[key] for key in fields} for row in locked_rows(dev_root, "manifest")
    ]
    counts = Counter(item["category"] for item in items)
    if (
        len(counts) != 14
        or set(counts.values()) != {4}
        or len({item["source_id"] for item in items}) != 56
        or len({item["uid"] for item in items}) != 56
    ):
        raise ValueError("Expected 56 distinct development items in 14 categories")
    ordered = sorted(items, key=lambda item: (item["category"], item["source_id"]))
    return ordered[::4], ordered[1]


def measure_path(item, arm, engines, synchronize, clock=time.perf_counter):
    synchronize()
    start = clock()
    calls = []
    handoff = ""
    for role in PATHS[arm]:
        if calls:
            handoff = json.dumps(
                {key: calls[0][key] for key in ("answer", "confidence")},
                separators=(",", ":"),
            )
        prompt = query(item, handoff)
        generated = engines[role].generate(prompt, LIMIT)
        parsed = parse_reply(generated["raw"], item["choices"])
        calls.append(
            {
                "role": role,
                "gpu_generation_seconds": generated["seconds"],
                "input_tokens": generated["input_tokens"],
                "output_tokens": generated["output_tokens"],
                "peak_allocated_bytes": generated["peak_bytes"],
                "answer": parsed["answer"],
                "confidence": parsed["confidence"],
                "valid": parsed["answer"] is not None,
                "strict_valid": parsed["strict_valid"],
            }
        )
    selected = calls[-1] if calls[-1]["valid"] else calls[0]
    handoff_bytes = len(handoff.encode("utf-8"))
    synchronize()
    elapsed = clock() - start
    return {
        **{key: item[key] for key in ("uid", "category", "source_id")},
        "arm": arm,
        "answer": selected["answer"],
        "valid": selected["valid"],
        "selected_role": selected["role"] if selected["valid"] else None,
        "end_to_end_seconds": elapsed,
        **{
            key: sum(call[key] for call in calls)
            for key in ("gpu_generation_seconds", "input_tokens", "output_tokens")
        },
        "peak_allocated_bytes": max(call["peak_allocated_bytes"] for call in calls),
        "handoff_payload": handoff or None,
        "handoff_payload_bytes": handoff_bytes,
        "path_calls": len(calls),
        "calls": calls,
    }


def collect(
    items, warmup, load, synchronize, release, allocated, clock=time.perf_counter
):
    """Collect fully regenerated paths; the runner never receives labels."""

    def run(item, arm, position, engines, residency):
        try:
            row = measure_path(item, arm, engines, synchronize, clock)
        except Exception as exc:
            raise RuntimeError(
                f"{residency} arm {arm} failed on source_id={item['source_id']}"
            ) from exc
        return {**row, "residency": residency, "position_in_item": position}

    measurement, regimes = [], []
    for roles, arms in (("ABC", ABC), ("L", ("L",))):
        engines = {}
        loads = {}
        for role in roles:
            synchronize()
            start = clock()
            engines[role] = load(role)
            synchronize()
            loads[role] = clock() - start
        resident = allocated()

        warmups = [
            run(warmup, arm, position, engines, roles)
            for position, arm in enumerate(arms, 1)
        ]
        for i, item in enumerate(items):
            offset = i % len(arms)
            order = arms[offset:] + arms[:offset]
            for position, arm in enumerate(order, 1):
                measurement.append(run(item, arm, position, engines, roles))
        regimes.append(
            {
                "residency": roles,
                "live_roles": list(roles),
                "load_seconds_by_role": loads,
                "allocated_after_load_bytes": resident,
                "warmups": warmups,
            }
        )
        engines.clear()
        release()
    return measurement, regimes


def score(dev_root, items, rows):
    gold = {row["uid"]: row["gold"] for row in locked_rows(dev_root, "labels")}
    by = {(row["uid"], row["arm"]): row for row in rows}
    if len(by) != len(rows) or set(by) != {
        (item["uid"], arm) for item in items for arm in PATHS
    }:
        raise ValueError("Expected exactly one measurement per item and arm")
    correctness = {
        (uid, arm): row["answer"] == gold[uid] for (uid, arm), row in by.items()
    }
    arm_stats = {}
    for arm in PATHS:
        group = [by[item["uid"], arm] for item in items]
        arm_stats[arm] = {
            "n": len(group),
            "valid": sum(row["valid"] for row in group),
            "correct": sum(correctness[row["uid"], arm] for row in group),
            "max_peak_allocated_bytes": max(
                row["peak_allocated_bytes"] for row in group
            ),
            **{f"median_{key}": median(row[key] for row in group) for key in MEASURES},
        }
    paired = {}
    for arm, baseline in (
        ("A->B", "A"),
        ("A->C", "A"),
        ("L", "A"),
        ("A->B", "L"),
        ("A->C", "L"),
    ):
        differences = []
        for item in items:
            uid = item["uid"]
            differences.append(
                {
                    "source_id": item["source_id"],
                    "uid": uid,
                    **{
                        key: by[uid, arm][key] - by[uid, baseline][key]
                        for key in MEASURES
                    },
                }
            )
        paired[f"{arm} minus {baseline}"] = {
            "same_residency": "L" not in (arm, baseline),
            **{
                f"median_delta_{key}": median(row[key] for row in differences)
                for key in MEASURES
            },
            "item_deltas": differences,
        }
    return {
        "method": "Descriptive only: 14 paired items; medians, no tail-percentile inference",
        "arms": arm_stats,
        "item_correctness": [
            {
                "uid": item["uid"],
                "source_id": item["source_id"],
                "correct": {arm: correctness[item["uid"], arm] for arm in PATHS},
            }
            for item in items
        ],
        "paired_arm_minus_baseline": paired,
    }


def launch(dev_root, output):
    import torch
    import transformers

    items, warmup = select_items(dev_root)
    if torch.cuda.device_count() != 1 or "A40" not in torch.cuda.get_device_name(0):
        raise RuntimeError("A4 requires exactly one visible NVIDIA A40")
    paths = {}
    for role, revision in REVISIONS.items():
        if os.environ[f"REV_{role}"] != revision:
            raise ValueError(
                f"Unexpected revision for role {role}; expected {revision}"
            )
        paths[role] = Path(os.environ[f"MODEL_{role}"]).resolve(strict=True)
        if not paths[role].is_dir():
            raise ValueError(f"Expected a local model directory for role {role}")
    if len(set(paths.values())) != len(paths):
        raise ValueError("Expected four distinct local model directories")
    output.mkdir(parents=True, exist_ok=False)

    def load(role):
        engine = GPU(str(paths[role]), precision="bf16")
        # No persistent static KV cache; each generate call starts with no past state.
        engine.model.generation_config.cache_implementation = None
        return engine

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    try:
        rows, regimes = collect(
            items,
            warmup,
            load,
            torch.cuda.synchronize,
            release,
            torch.cuda.memory_allocated,
        )
        metadata = {
            "dev_sha256": {kind: digest for kind, (_, digest) in LOCK.items()},
            "model_revisions": REVISIONS,
            "model_directories": {role: str(path) for role, path in paths.items()},
            "precision": "bf16",
            "max_new_tokens": LIMIT,
            "sampling": False,
            "device": torch.cuda.get_device_name(0),
            "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "timing_scope": "Synchronized in-process wall time from prompt construction "
            "through final output selection; excludes model load, warmups, scoring and writes.",
            "memory_scope": "Maximum PyTorch allocated bytes over generation calls, "
            "including all live model weights in that regime; GPU.generate resets after "
            "moving encoded inputs to CUDA. Not allocator reservation or whole-device use.",
            "handoff_scope": "UTF-8 application payload only; no network",
            "selection_rule": "Use a valid second answer; otherwise use A if valid. "
            "Single-call arms use their own answer. No gating.",
            "block_order": "ABC joint first (cyclic A, A->B, A->C); L alone last",
            "regimes": regimes,
        }
        (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        with (output / "timings.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        summary = score(dev_root, items, rows)
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    except Exception as exc:
        (output / "failure.json").write_text(
            json.dumps({"error": str(exc)}, indent=2) + "\n"
        )
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument(
        "--dev-root", type=Path, default=DEV_ROOT, help="locked original dev copy"
    )
    args = parser.parse_args()
    launch(args.dev_root, args.output)
