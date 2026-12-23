"""Measure complete single-card S2, S3 and L paths on a frozen test subset."""

import argparse
import gc
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from statistics import median

from .llm import GPU, dump, read
from .llm_formal import LIMIT, TASKS, cached_rows, parse_reply, query
from .llm_policy import COMPUTE, EXPERTS, Policy, execute, reply

SUBSET = 12


def launch(root, subset=SUBSET):
    import torch

    state = json.loads((root / "frozen.json").read_text())
    policies = {
        (row["source"], row["level"]): Policy.from_dict(row["policy"])
        for row in state["policies"]
        if row["structured"] and row["budget"] == "main" and row["level"] in (2, 3)
    }
    candidates = list(read(root / "manifest" / "test.jsonl"))
    items = [
        item
        for task in TASKS
        for item in [q for q in candidates if q["task"] == task][:subset]
    ]
    warmup = next(read(root / "manifest" / "dev.jsonl"))
    output = root / "online.jsonl"
    cached = cached_rows(output)
    existing = {(row["uid"], row["strategy"]) for row in cached}
    expected = {(item["uid"], name) for item in items for name in ("S2", "S3", "L")}
    if len(existing) != len(cached) or not existing <= expected:
        raise ValueError("Online cache does not match this test subset")

    def measure(engine, item):
        result = engine.generate(query(item), LIMIT)
        return {**result, **parse_reply(result["raw"], item["choices"])}

    def load(roles):
        result = {}
        for role in roles:
            start = time.perf_counter()
            engine = GPU(os.environ[f"MODEL_{role}"])
            torch.cuda.synchronize()
            print("load", role, time.perf_counter() - start, flush=True)
            measure(engine, warmup)
            result[role] = engine
        return result

    if any(
        (item["uid"], f"S{level}") not in existing for item in items for level in (2, 3)
    ):
        engines = load(EXPERTS)
        for i, item in enumerate(items):
            source = "ARC-Challenge" if item["task"] == "ARC-Easy" else item["task"]
            for level in (2, 3) if i % 2 == 0 else (3, 2):
                name = f"S{level}"
                if (item["uid"], name) in existing:
                    continue
                peaks = []

                def fetch(role, item=item, peaks=peaks):
                    record = measure(engines[role], item)
                    peaks.append(record["peak_bytes"])
                    return record

                torch.cuda.synchronize()
                start = time.perf_counter()
                result = execute(policies[source, level], item, fetch)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                dump(
                    output,
                    {
                        "uid": item["uid"],
                        "task": item["task"],
                        "strategy": name,
                        "end_to_end_seconds": elapsed,
                        "resident_peak_bytes": max(peaks),
                        **result,
                    },
                )
        del engines
        gc.collect()
        torch.cuda.empty_cache()

    if any((item["uid"], "L") not in existing for item in items):
        engine = load("L")["L"]
        for item in items:
            if (item["uid"], "L") in existing:
                continue
            torch.cuda.synchronize()
            start = time.perf_counter()
            record = measure(engine, item)
            answer, _, width = reply(record, structured=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            dump(
                output,
                {
                    "uid": item["uid"],
                    "task": item["task"],
                    "strategy": "L",
                    "path": "L",
                    "answer": answer,
                    "end_to_end_seconds": elapsed,
                    "resident_peak_bytes": record["peak_bytes"],
                    "compute": COMPUTE["L"],
                    "wire_bytes": width,
                    "fallback": 0,
                    "opportunities": 0,
                    **{
                        key: record[key]
                        for key in ("input_tokens", "output_tokens", "seconds")
                    },
                },
            )
    labels = {row["uid"]: row["gold"] for row in read(root / "labels" / "test.jsonl")}
    groups = defaultdict(list)
    for row in read(output):
        groups[f"{row['task']}/{row['strategy']}"].append(row)
    if len(groups) != 9 or any(len(rows) != subset for rows in groups.values()):
        raise ValueError("Incomplete online timing sample")
    stats = {
        key: {
            "n": len(rows),
            "correct": sum(row["answer"] == labels[row["uid"]] for row in rows),
            "median_end_to_end_seconds": median(
                row["end_to_end_seconds"] for row in rows
            ),
            "resident_peak_bytes": max(row["resident_peak_bytes"] for row in rows),
        }
        for key, rows in groups.items()
    }
    (root / "online-summary.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    launch(parser.parse_args().root)
