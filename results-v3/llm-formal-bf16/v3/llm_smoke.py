"""Exercise the formal pipeline on an isolated subset of development questions."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
from unittest.mock import patch

from . import llm_formal, llm_online
from .llm import dump, read
from .llm_evaluation import bundle, evaluate, freeze, generation_report
from .llm_formal import TASKS, collect

SIZES = {task: (2, 4, 2) for task in TASKS[:2]} | {"ARC-Easy": (2, 0, 2)}
HANDOFF_LIMITS = {"dev": 1, "train": 0, "test": 1}


class FakeGPU:
    def __init__(self, path):
        self.path = path

    def generate(self, prompt, limit):
        labels = re.search(r"exactly one of ([^.]+)\.", prompt)
        answer = labels[1].split(",")[0] if labels else "42"
        return {
            "raw": json.dumps(
                {"answer": answer, "reason": "Smoke model", "confidence": 0.9}
            ),
            "seconds": 0.001,
            "input_tokens": 42,
            "output_tokens": 12,
            "peak_bytes": 1024,
        }


def development_subset(formal, scratch):
    items = list(read(formal / "manifest" / "dev.jsonl"))
    labels = {row["uid"]: row for row in read(formal / "labels" / "dev.jsonl")}
    phase_ids = {}
    combined = scratch / "combined"
    analysis = scratch / "analysis"
    for folder in (combined / "manifest", analysis / "manifest", analysis / "labels"):
        folder.mkdir(parents=True)
    for task in TASKS:
        task_items = [item for item in items if item["task"] == task]
        dev_count, train_count, test_count = SIZES[task]
        if len(task_items) < sum(SIZES[task]):
            raise ValueError(f"Insufficient development items for {task}")
        splits = {
            "dev": task_items[:dev_count],
            "test": task_items[dev_count : dev_count + test_count],
            "train": task_items[
                dev_count + test_count : dev_count + test_count + train_count
            ],
        }
        for phase, rows in splits.items():
            for row in rows:
                uid = row["uid"]
                if uid in phase_ids:
                    raise ValueError("Duplicate smoke input")
                phase_ids[uid] = phase
                dump(analysis / "manifest" / f"{phase}.jsonl", row)
                dump(analysis / "labels" / f"{phase}.jsonl", labels[uid])
        # The first two rows receive context: one for each evaluation phase.
        order = [
            splits["dev"][0],
            splits["test"][0],
            *splits["dev"][1:],
            *splits["test"][1:],
            *splits["train"],
        ]
        for row in order:
            dump(combined / "manifest" / "dev.jsonl", row)
    return combined, analysis, phase_ids


def run(formal, scratch, *, cpu):
    combined, analysis, membership = development_subset(formal, scratch)
    start = time.monotonic()
    collect(combined, "dev", "ABCL", 2)
    combined_counts = {}
    for role in "ABCL":
        path = combined / "records" / "dev" / f"{role}.jsonl"
        original = path.read_bytes()
        rows = list(read(path))
        combined_counts[role] = len(rows)
        expected = len(membership) + (len(TASKS) * 2 * 3 if role in "BC" else 0)
        if expected != len(rows) or len({row["key"] for row in rows}) != expected:
            raise ValueError(f"Wrong generation count for {role}")
        if cpu and role == "A":
            with path.open("ab") as data:
                data.write(b'{"incomplete\xe4')
        for row in rows:
            phase = membership[row["uid"]]
            if role != "L" or phase != "train":
                output = analysis / "records" / phase / f"{role}.jsonl"
                output.parent.mkdir(parents=True, exist_ok=True)
                dump(output, row)
        if cpu and role == "A":
            with patch.object(
                llm_formal, "GPU", side_effect=AssertionError("resume loaded a model")
            ):
                collect(combined, "dev", "A", 2)
            if (
                path.read_bytes() != original
                or len(list(path.parent.glob(".A.jsonl.partial-*"))) != 1
            ):
                raise ValueError("Partial-line recovery changed accepted rows")
    before = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (combined / "records" / "dev").glob("*.jsonl")
    }
    with patch.object(
        llm_formal, "GPU", side_effect=AssertionError("resume loaded a model")
    ):
        collect(combined, "dev", "ABCL", 2)
    after = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (combined / "records" / "dev").glob("*.jsonl")
    }
    if before != after:
        raise ValueError("Resume changed complete records")
    generation = generation_report(*bundle(analysis, "dev", SIZES, HANDOFF_LIMITS))
    test_generation = generation_report(
        *bundle(analysis, "test", SIZES, HANDOFF_LIMITS)
    )
    for task in TASKS:
        for role in "ABCL":
            if (
                generation[task][role]["accepted"]
                + test_generation[task][role]["accepted"]
                == 0
            ):
                raise ValueError(f"Smoke produced no parseable reply for {task} {role}")
    modes = generation[TASKS[0]]["handoff"]
    for mode in modes:
        accepted = sum(
            split[task]["handoff"][mode]["accepted"]
            for split in (generation, test_generation)
            for task in TASKS
        )
        if not accepted:
            raise ValueError(f"Smoke produced no parseable reply for {mode}")
    freeze(analysis, SIZES, HANDOFF_LIMITS, {"steps_per_budget": 4, "seeds": 1})
    evaluate(analysis, SIZES, HANDOFF_LIMITS)
    llm_online.launch(analysis, subset=1)
    result = {
        "mode": "simulated CPU" if cpu else "real BF16 GPU",
        "record_counts": combined_counts,
        "dev_generation": generation,
        "held_out_generation": test_generation,
        "online": json.loads((analysis / "online-summary.json").read_text()),
        "wall_seconds": time.monotonic() - start,
        "scratch": str(scratch),
    }
    (scratch / "passed.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: result[key]
                for key in ("mode", "record_counts", "wall_seconds", "scratch")
            }
        ),
        flush=True,
    )


def main(formal, scratch_parent, cpu):
    scratch = Path(mkdtemp(dir=scratch_parent, prefix="cpu-" if cpu else "gpu-"))
    print("smoke directory", scratch, flush=True)
    with ExitStack() as stack:
        if cpu:

            def noop():
                return None

            torch = SimpleNamespace(
                cuda=SimpleNamespace(synchronize=noop, empty_cache=noop)
            )
            env = {}
            for role in "ABCL":
                path = scratch / f"mock-{role}"
                path.mkdir()
                env[f"MODEL_{role}"] = str(path)
                env[f"REV_{role}"] = "simulated"
            stack.enter_context(patch.dict(os.environ, env))
            stack.enter_context(patch.dict(sys.modules, {"torch": torch}))
            stack.enter_context(patch.object(llm_formal, "GPU", FakeGPU))
            stack.enter_context(patch.object(llm_online, "GPU", FakeGPU))
        run(formal, scratch, cpu=cpu)
    return scratch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("formal", type=Path)
    parser.add_argument("scratch_parent", type=Path)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    main(args.formal, args.scratch_parent, args.cpu)
