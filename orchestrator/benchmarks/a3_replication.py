"""Run the label-isolated A3 development pilot and size the independent study."""

import argparse
import gc
import json
import math
import os
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import NormalDist, mean

from . import a3_numeric_handoffs as a3
from . import a3_numeric_masking as mask
from . import a3_numeric_wave as wave
from . import math_numeric_data as data
from .llm_feedback_data import group, write_rows

PROTOCOL = "a3-numeric-replication-pilot-v1"
SEED = 25231
PER_CELL = 4
ARMS = ("answer", "explanation", "full", "mask-all")
REVISIONS = {**wave.REVISIONS, "L": "40c069824f4251a91eefaf281ebe4c544efd3e18"}
ITEM_KEYS = ("uid", "group", "category", "level")
SAMPLE = {"temperature": 0.7, "top_p": 0.95}


def eligible(index, previous):
    used_ids = {r["uid"] for r in previous}
    used_groups = {r["group"] for r in previous}
    return [r for r in index if r["status"] == "eligible"
            and r["uid"] not in used_ids and r["group"] not in used_groups]


def prepare(datasets, day1, old_wave, root):
    index = a3.locked_rows(day1 / "items.jsonl", wave.ITEMS_SHA)
    previous = a3.dev_items(day1) + wave.inputs(old_wave)[0]
    pool = eligible(index, previous)
    cells = defaultdict(list)
    for row in pool:
        cells[row["category"], row["level"]].append(row)
    selected = []
    for cell in wave.CELLS:
        if len(cells[cell]) < PER_CELL:
            raise ValueError(f"Insufficient development items in {cell}")
        selected.extend(sorted(cells[cell], key=lambda r: a3.identity([SEED, r["uid"]]))
                        [:PER_CELL])
    heads = wave.selected_source_rows(datasets, selected, ["problem", "type", "level"])
    items = []
    for row in selected:
        source = heads[row["uid"]]
        stem = source["problem"].strip()
        if (group(stem), source["type"], source["level"]) != tuple(
            row[k] for k in ITEM_KEYS[1:]
        ):
            raise ValueError("Pinned metadata differs from the eligibility index")
        items.append({**{k: row[k] for k in ITEM_KEYS}, "stem": stem})
    root.mkdir(parents=True)
    (root / "manifest").mkdir()
    manifest = root / "manifest/dev.jsonl"
    write_rows(manifest, items)
    assignment = {
        "protocol": PROTOCOL, "seed": SEED, "revision": data.REVISION,
        "prior_index_sha256": wave.ITEMS_SHA,
        "prior_manifest_hashes": [a3.MANIFEST, data.sha256(old_wave / "manifest/dev.jsonl")],
        "remaining_unallocated": len(pool) - len(selected),
        "manifest_sha256": data.sha256(manifest),
        "remaining_by_cell": [[*cell, len(cells[cell]) - PER_CELL] for cell in wave.CELLS],
        "selected": [{k: r[k] for k in (*ITEM_KEYS, "shard", "source_row")} for r in selected],
    }
    (root / "assignment.json").write_text(json.dumps(assignment, indent=2) + "\n")
    solutions = wave.selected_source_rows(datasets, selected, ["solution"])
    labels = []
    for row in selected:
        uid = row["uid"]
        gold, status = data.numeric_gold(solutions[uid]["solution"])
        if status != "eligible":
            raise ValueError(f"Incorrect eligibility status: {uid}")
        labels.append({"uid": uid, "gold": gold})
    (root / "labels").mkdir()
    path = root / "labels/dev.jsonl"
    write_rows(path, labels)
    (root / "labels.sha256").write_text(data.sha256(path) + "\n")
    inputs(root)


def inputs(root):
    assignment = json.loads((root / "assignment.json").read_text())
    items = a3.locked_rows(root / "manifest/dev.jsonl", assignment["manifest_sha256"])
    if (assignment["protocol"], assignment["seed"], assignment["revision"],
        assignment["prior_index_sha256"]) != (PROTOCOL, SEED, data.REVISION, wave.ITEMS_SHA):
        raise ValueError("Not the pinned pilot assignment")
    if ([(r["category"], r["level"]) for r in items]
        != [cell for cell in wave.CELLS for _ in range(PER_CELL)]
        or any(r["group"] != group(r["stem"]) for r in items)
        or len({r["group"] for r in items}) != len(items)
        or len({r["uid"] for r in items}) != len(items)
        or [[r[k] for k in ITEM_KEYS] for r in items]
        != [[r[k] for k in ITEM_KEYS] for r in assignment["selected"]]):
        raise ValueError("Assignment does not match the stratified pilot manifest")
    return items, assignment


class PilotGPU(a3.GPU):
    def sample(self, query, limit, seed):
        import time

        t = self.torch
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": query}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        n = enc.input_ids.shape[1]
        with t.random.fork_rng(devices=[0]), t.inference_mode():
            t.manual_seed(seed)
            t.cuda.reset_peak_memory_stats()
            t.cuda.synchronize()
            start = time.perf_counter()
            out = self.model.generate(
                **enc, max_new_tokens=limit, do_sample=True, top_k=0,
                pad_token_id=self.tok.eos_token_id, **SAMPLE,
            )[0, n:]
            t.cuda.synchronize()
            elapsed = time.perf_counter() - start
        return dict(raw=self.tok.decode(out, skip_special_tokens=True), seconds=elapsed,
                    input_tokens=n, output_tokens=len(out), peak_bytes=t.cuda.max_memory_allocated())


def reply(raw):
    return a3.reply(raw, accept_json_number=True)


def plan(items, role, config, parents):
    for i, item in enumerate(items):
        uid = item["uid"]
        candidates = [(("blind",), "", None, None)]
        if role == "A":
            for j in (1, 2):
                seed = int(a3.identity([PROTOCOL, uid, j])[:15], 16)
                candidates.append(((f"sample-{j}",), "", None, seed))
        if role in "BC":
            parent = parents[uid]
            sender = reply(parent["raw"])
            messages = {**mask.messages(sender), "explanation": a3.message(sender, "explanation")}
            offset = (i + "BC".index(role)) % len(ARMS)
            groups = {}
            for arm in ARMS[offset:] + ARMS[:offset]:
                groups.setdefault(messages[arm], []).append(arm)
            candidates.extend((tuple(sorted(arms)), text, parent["key"], None)
                              for text, arms in groups.items())
        for arms, message, parent, seed in candidates:
            query = a3.prompt(item, message)
            meta = dict(uid=uid, role=role, arms=list(arms), parent=parent, message=message,
                        transmitted_bytes=len(message.encode("utf-8")), sample_seed=seed,
                        model=config["models"][role], limit=config["limit"],
                        precision=config["precision"], prompt_sha256=sha256(
                            query.encode("utf-8")).hexdigest())
            yield query, {**meta, "key": a3.identity([PROTOCOL, meta, SAMPLE if seed else None])}


def records(items, config, out, factory=None):
    found = {}
    for role in REVISIONS:
        path = out / f"{role}.jsonl"
        cached = a3.cached_rows(path)
        by_key = {r["key"]: r for r in cached}
        if len(cached) != len(by_key):
            raise ValueError(f"Duplicate call key in {path}")
        parents = {item["uid"]: found["A", "blind", item["uid"]] for item in items} if role != "A" else {}
        engine = None
        try:
            for query, meta in plan(items, role, config, parents):
                row = by_key.pop(meta["key"], None)
                if row is None:
                    if factory is None:
                        raise ValueError(f"Missing inference call: {role}/{meta['arms']}")
                    if engine is None:
                        engine = factory(role)
                        print(f"Starting A3 role {role}", flush=True)
                    seed = meta["sample_seed"]
                    result = (engine.generate(query, config["limit"]) if seed is None
                              else engine.sample(query, config["limit"], seed))
                    row = {**result, **meta}
                    a3.dump(path, row)
                if any(row.get(k) != v for k, v in meta.items()):
                    raise ValueError(f"Unexpected metadata in {path}")
                for arm in meta["arms"]:
                    found[role, arm, meta["uid"]] = row
            if by_key:
                raise ValueError(f"Unexpected calls in {path}")
        finally:
            if engine is not None:
                del engine
                gc.collect()
    return found


def gpu_models(revisions):
    import torch

    if torch.cuda.device_count() != 1 or "L40" not in torch.cuda.get_device_name(0).split():
        raise RuntimeError("Expected one NVIDIA L40")
    models = {}
    for role, revision in revisions.items():
        path = Path(os.environ[f"MODEL_{role}"]).resolve(strict=True)
        if os.environ[f"REV_{role}"] != revision or not path.is_dir():
            raise ValueError(f"Wrong pinned model for {role}")
        models[role] = {"path": str(path), "revision": revision}
    if len({v["path"] for v in models.values()}) != len(models):
        raise ValueError("Expected distinct pinned model paths")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch, models


def collect(root, out):
    if (root / "labels").exists() or (root / "labels.sha256").exists():
        raise ValueError("GPU inputs must not contain scoring labels")
    items, assignment = inputs(root)
    torch, models = gpu_models(REVISIONS)
    cfg = a3.run_config(out, dict(protocol=PROTOCOL, models=models, precision="bf16",
                                  limit=a3.LIMIT, manifest_sha256=assignment["manifest_sha256"],
                                  sampling={**SAMPLE, "top_k": 0}, torch=torch.__version__,
                                  device=torch.cuda.get_device_name(0)), protocol=PROTOCOL)

    def factory(role):
        torch.cuda.empty_cache()
        return PilotGPU(models[role]["path"], "bf16")

    records(items, cfg, out, factory)


def literal(parsed):
    return a3.explanation_audit(parsed["explanation"], None, None)["extracted_answer"]


def select_two(one, two):
    a, b = one["answer"], two["answer"]
    if a is None:
        return b
    if b is None or a == b:
        return a
    return b if literal(two) == b and literal(one) != a else a


def plurality(*parsed):
    counts = Counter(r["answer"] for r in parsed if r["answer"] is not None)
    return counts.most_common(1)[0][0] if counts else None


def cell(answer, calls, gold):
    return dict(answer=answer, correct=answer == gold, calls=len(calls),
                bytes=sum(r["transmitted_bytes"] for r in calls),
                input_tokens=sum(r["input_tokens"] for r in calls),
                output_tokens=sum(r["output_tokens"] for r in calls),
                generation_seconds=sum(r["seconds"] for r in calls))


def per_item(item, gold, records):
    uid = item["uid"]

    def call(role, arm="blind"):
        return records[role, arm, uid]

    a, b, c, l = (call(role) for role in REVISIONS)
    s1, s2 = call("A", "sample-1"), call("A", "sample-2")
    pa, pb, pc, pl, p1, p2 = (reply(r["raw"]) for r in (a, b, c, l, s1, s2))
    cells = {role: cell(p["answer"], [r], gold)
             for role, p, r in zip(REVISIONS, (pa, pb, pc, pl), (a, b, c, l), strict=True)}
    for role in "BC":
        for arm in ARMS:
            path = call(role, arm)
            cells[f"{role}-{arm}"] = cell(reply(path["raw"])["answer"], [a, path], gold)
    for name, answer, calls in (
        ("A-extract", literal(pa), [a]),
        ("AC-select", select_two(pa, pc), [a, c]),
        ("AB-select", select_two(pa, pb), [a, b]),
        ("ABC-vote", plurality(pa, pc, pb), [a, c, b]),
        ("A-sample1", p1["answer"], [s1]),
        ("A-sample2", p2["answer"], [s2]),
        ("A-sample2-select", select_two(p1, p2), [s1, s2]),
        ("A-greedy-plus2-vote", plurality(pa, p1, p2), [a, s1, s2]),
    ):
        cells[name] = cell(answer, calls, gold)
    return {**{k: item[k] for k in ITEM_KEYS}, "cells": cells,
            "abc_coverage": any(cells[r]["correct"] for r in "ABC"),
            "abc_all_valid": all(cells[r]["answer"] is not None for r in "ABC")}


def wilson(k, n, alpha=0.05):
    if not n:
        return None
    z = NormalDist().inv_cdf(1 - alpha / 2)
    p = k / n
    center = p + z**2 / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2))
    factor = 1 + z**2 / n
    return [max(0.0, (center - half) / factor), min(1.0, (center + half) / factor)]


def contrast(rows, base, arm):
    n = len(rows)
    up, down = 0, 0
    for r in rows:
        left, right = (r["cells"][k]["correct"] for k in (base, arm))
        up += right and not left
        down += left and not right
    ul, uh = wilson(up, n, 0.025)
    dl, dh = wilson(down, n, 0.025)
    return dict(n=n, corrected=up, induced=down, net=(up - down) / n,
                discordance=(up + down) / n, discordance_upper=wilson(up + down, n)[1],
                net_interval=[ul - dh, uh - dl])


def validation_allocation(capacities, required):
    counts = [0] * len(capacities)
    best = None
    for total in range(1, min(sum(capacities), 2000) + 1):
        idx = min((i for i, cap in enumerate(capacities) if counts[i] < cap),
                  key=lambda i: (counts[i], i))
        counts[idx] += 1
        if total >= 1000 and all(counts):
            effective = len(counts)**2 / sum(1 / n for n in counts)
            best = dict(total=total, effective=effective, counts=counts.copy())
            if effective >= required:
                return True, best
    return False, best


def report(rows, assignment, distinct):
    n = len(rows)
    metrics = {}
    for arm in rows[0]["cells"]:
        cells = [r["cells"][arm] for r in rows]
        metrics[arm] = dict(correct=sum(r["correct"] for r in cells),
                            valid=sum(r["answer"] is not None for r in cells),
                            **{k: mean(r[k] for r in cells) for k in (
                                "calls", "bytes", "input_tokens", "output_tokens", "generation_seconds")})
    pairs = {}
    for role in "BC":
        for baseline in ("A", "A-extract", f"A{role}-select", "ABC-vote", "A-sample2-select",
                         "A-greedy-plus2-vote", "L", *(f"{role}-{a}" for a in ARMS if a != "full")):
            pairs[f"{role}-full vs {baseline}"] = contrast(rows, baseline, f"{role}-full")
    absent = [r for r in rows if not r["abc_coverage"]]
    strict = [r for r in absent if r["abc_all_valid"]]
    novelty = {}
    for arm in (f"{role}-{kind}" for role in "BC" for kind in ARMS):
        novelty[arm] = {}
        for mode, subset, denominator in (("all-items", absent, n), ("all-wrong-inclusive", absent, len(absent)),
                                          ("all-valid-wrong", strict, len(strict))):
            hits = sum(r["cells"][arm]["correct"] for r in subset)
            novelty[arm][mode] = dict(correct=hits, n=denominator, interval=wilson(hits, denominator),
                                      zero_event_upper=1 - 0.05**(1 / denominator)
                                      if not hits and denominator else None)
    z = NormalDist().inv_cdf(1 - 0.025 / 2) + NormalDist().inv_cdf(0.8)
    estimates = {k: math.ceil(z**2 * pairs[f"C-full vs {k}"]["discordance_upper"] / 0.03**2)
                 for k in ("A", "AC-select")}
    capacities = [r[-1] for r in assignment["remaining_by_cell"]]
    feasible, plan = validation_allocation(capacities, max(estimates.values()))
    return dict(items=n, distinct_calls=distinct, metrics=metrics, paired=pairs,
                abc_coverage=n - len(absent), abc_all_valid_wrong=len(strict), novelty=novelty,
                validation_size=dict(method="normal paired-power approximation using Wilson upper discordance",
                                     per_baseline=estimates, max_feasible_or_first_adequate=plan,
                                     capacities=capacities, feasible=feasible))


def score(root, remote, out):
    items, assignment = inputs(root)
    cfg = a3.run_config(remote, protocol=PROTOCOL)
    if (cfg["manifest_sha256"] != assignment["manifest_sha256"] or cfg["precision"] != "bf16"
        or cfg["limit"] != a3.LIMIT
        or {k: v["revision"] for k, v in cfg["models"].items()} != REVISIONS
        or cfg["sampling"] != {**SAMPLE, "top_k": 0}):
        raise ValueError("Wrong generation configuration")
    labels = {r["uid"]: a3.exact(r["gold"]) for r in a3.locked_rows(
        root / "labels/dev.jsonl", (root / "labels.sha256").read_text().strip())}
    if labels.keys() != {r["uid"] for r in items} or None in labels.values():
        raise ValueError("Invalid local pilot labels")
    raw = records(items, cfg, remote)
    rows = [per_item(item, labels[item["uid"]], raw) for item in items]
    result = report(rows, assignment, len({r["key"] for r in raw.values()}))
    out.mkdir(parents=True)
    write_rows(out / "paired.jsonl", rows)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, arguments in (
        (prepare, ("datasets", "day1", "old_wave", "root")),
        (collect, ("root", "out")),
        (score, ("root", "remote", "out")),
    ):
        cmd = sub.add_parser(action.__name__)
        for arg in arguments:
            cmd.add_argument(arg, type=Path)
        cmd.set_defaults(func=action, fields=arguments)
    args = parser.parse_args()
    args.func(*(getattr(args, arg) for arg in args.fields))


if __name__ == "__main__":
    main()
