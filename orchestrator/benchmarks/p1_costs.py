"""Rebuild formal path ledgers from paid calls; keep online timing separate."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from orchestrator import RESULTS
from orchestrator.selection.core import write
from .llm import read
from .llm_evaluation import bundle
from .llm_policy import CAPS, COMPUTE, cap_cost, reply
from .p1_baselines import NOMINAL_B


def ledger(row, records):
    path, uid = row["path"], row["uid"]
    calls = [records[role][uid] for role in path if role != "D"]
    c = int(row["compute"])
    wire = int(row["wire_bytes"])
    budget = CAPS[row["budget"]]
    structured = row["structured"] == "True"
    assert c == sum(COMPUTE[role] for role in path) <= budget[0]
    assert wire == path.count("D") + sum(reply(entry, structured)[2] for entry in calls)
    assert wire <= cap_cost(path)[1] <= budget[1] and len(path) <= budget[2]
    for key in ("input_tokens", "output_tokens", "seconds"):
        assert np.isclose(sum(entry[key] for entry in calls), float(row[key]), atol=1e-10, rtol=0)
    prefill = sum(2 * NOMINAL_B[entry["role"]] * entry["input_tokens"] for entry in calls)
    decode = sum(2 * NOMINAL_B[entry["role"]] * entry["output_tokens"] for entry in calls)
    return dict(uid=uid, correct=int(row["correct"]), path=path, compute=c, wire_bytes=wire,
                expert_calls=len(calls), input_tokens=int(row["input_tokens"]),
                output_tokens=int(row["output_tokens"]), prefill_proxy_g=prefill,
                decode_proxy_g=decode, dense_proxy_g=prefill + decode,
                generation_seconds=float(row["seconds"]),
                max_call_peak_gib=max(entry["peak_bytes"] for entry in calls) / 2**30)


def aggregate(items, fields):
    result = {}
    for key in fields:
        data = [r[key] for r in items]
        result[f"mean_{key}"] = np.mean(data)
        result[f"p50_{key}"] = np.quantile(data, .5)
        result[f"p95_{key}"] = np.quantile(data, .95)
        result[f"max_{key}"] = max(data)
    return result


def run(root, out):
    items, gold, records, _ = bundle(root, "test")
    groups = defaultdict(list)
    with (root / "evaluation" / "paths.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            groups[row["task"], row["budget"], row["structured"], row["strategy"]].append(
                ledger(row, records))
    fields = ("compute", "wire_bytes", "expert_calls", "input_tokens", "output_tokens",
              "prefill_proxy_g", "decode_proxy_g", "dense_proxy_g",
              "generation_seconds", "max_call_peak_gib")
    rows, contrast, main_items = [], [], []
    for (task, budget, structured, method), sample in groups.items():
        ids = {row["uid"] for row in sample}
        assert ids == {item["uid"] for item in items[task]} and len(ids) == len(sample)
        key = dict(task=task, budget=budget, structured=structured, method=method)
        ncorrect = sum(r["correct"] for r in sample)
        rows.append(dict(**key, n=len(sample), accuracy=ncorrect / len(sample),
                         **aggregate(sample, fields),
                         generation_seconds_per_correct=sum(r["generation_seconds"] for r in sample)
                         / ncorrect if ncorrect else ""))
        if structured != "True" or budget != "main":
            continue
        main_items.extend(dict(**key, **row) for row in sample)
        if method == "L":
            continue
        ref = {r["uid"]: r for r in groups[task, budget, structured, "L"]}
        for field in fields:
            own = np.array([r[field] for r in sample])
            large = np.array([ref[r["uid"]][field] for r in sample])
            contrast.append(dict(**key, n=len(own), field=field, ratio_of_means=own.mean()/large.mean(),
                                 mean_paired_delta=(own - large).mean(),
                                 less=int((own < large).sum()), equal=int((own == large).sum()),
                                 greater=int((own > large).sum())))
    assert len(main_items) == 640 * 5
    write(out / "llm-costs.csv", rows)
    write(out / "llm-cost-main-items.csv", main_items)
    write(out / "llm-cost-paired.csv", contrast)

    # The online job contains separate device measurements, not cached
    # generation sums. Reconcile raw medians before reporting new tails.
    summaries = json.loads((root / "online-summary.json").read_text())
    online = defaultdict(list)
    for row in read(root / "online.jsonl"):
        online[row["task"], row["strategy"]].append(row)
    results = []
    assert len(online) == len(summaries) == 9
    for (task, method), sample in online.items():
        official = summaries[f"{task}/{method}"]
        assert len(sample) == len({r["uid"] for r in sample}) == official["n"] == 12
        correct = sum(r["answer"] == gold[r["uid"]] for r in sample)
        assert official["correct"] == correct
        assert all(r["end_to_end_seconds"] >= r["seconds"] for r in sample)
        stats = aggregate(sample, ("end_to_end_seconds", "resident_peak_bytes"))
        assert abs(stats["p50_end_to_end_seconds"] - official["median_end_to_end_seconds"]) < 1e-12
        assert stats["max_resident_peak_bytes"] == official["resident_peak_bytes"]
        results.append(dict(task=task, method=method, n=len(sample), correct=correct, **stats))
    write(out / "llm-cost-online.csv", results)
    print(f"Reconciled {sum(map(len, groups.values()))} cached paths and 108 online timing records")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=RESULTS / "benchmarks" / "llm-formal-bf16")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.archive, args.out)
