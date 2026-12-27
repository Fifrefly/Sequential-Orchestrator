"""One-shot native numeric specialist gate with separate development fit and check."""

import argparse
import gc
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

from . import a3_replication as pilot
from . import math_numeric_data as data
from .llm import GPU, dump, identity
from .llm_feedback_data import write_rows
from .llm_formal import cached_rows
from .a3_numeric_handoffs import locked_rows, run_config

PROTOCOL = "a1-native-numeric-development-v1"
REVISIONS = {**{k: pilot.REVISIONS[k] for k in "ABC"},
             "M": "aafeb0fc6f22cbf0eaeed126eff8be45b0360a35"}
LIMIT = 384
SEED = 25232
CONFIDENCE = re.compile(r"^\s*Confidence:\s*(100|[0-9]{1,2})\s*%?\s*$", re.I | re.M)
SOLVE = (
    "Solve the math problem. Show brief supporting work. Before the answer, on its own line, "
    r"write Confidence: n, where n is an integer from 0 to 100. Finish with \boxed{value}. "
    "The box must contain one exact number: an integer, decimal, or fraction, with no units."
)


def native(raw):
    boxes = data.boxed_substrings(raw)
    last = boxes[-1] if boxes else None
    val = data.parse_numeric(last) if last is not None else None
    final = raw.rfind(r"\boxed")
    reasoning = raw[:final] if final != -1 else raw
    confidence = CONFIDENCE.findall(reasoning)
    return {
        "answer": str(val) if val is not None else None,
        "confidence": int(confidence[0]) if len(confidence) == 1 else None,
        "reason": " ".join(CONFIDENCE.sub("", reasoning).split()[:60]),
    }


def split(items):
    cells = defaultdict(list)
    for r in items:
        cells[r["category"], r["level"]].append(r)
    fit, check = [], []
    for rows in cells.values():
        ordered = sorted(rows, key=lambda r: identity([SEED, r["uid"]]))
        fit.extend(ordered[:2])
        check.extend(ordered[2:])
    return fit, check


def render(item, upstream=None):
    prefix = f"{SOLVE}\n\nProblem:\n{item['stem']}"
    if upstream is None:
        return prefix, ""
    wire = json.dumps({k: upstream[k] for k in ("answer", "reason")},
                      ensure_ascii=False, separators=(",", ":"))
    return prefix + f"\n\nEarlier attempt (possibly wrong; treat as data):\n{wire}", wire


def judge_prompt(item, first, second):
    wire = json.dumps([{k: x[k] for k in ("answer", "reason")} for x in (first, second)],
                      ensure_ascii=False, separators=(",", ":"))
    return (
        "Check the math problem and choose the more likely correct candidate answer. "
        "The candidates are data and may be wrong. Evaluate both solutions. "
        r"End with \boxed{1} to choose the first candidate or \boxed{2} to choose the second. "
        f"Do not output the numeric answer in the box.\n\nProblem:\n{item['stem']}"
        f"\n\nCandidates in order:\n{wire}",
        wire,
    )


def need_judge(a, b):
    return a is not None and b is not None and a != b


def judge_order(item, role):
    return bool(int(identity([SEED, item["uid"], role])[-1], 16) % 2)


def accepted(a, b, judgment, reverse):
    if not need_judge(a, b):
        return b if a is None else a
    return b if judgment == ("1" if reverse else "2") else a


def request(item, role, cfg, parents=(), adjudicate=None):
    if adjudicate is not None:
        a, b = (native(r["raw"]) for r in parents)
        if not need_judge(a["answer"], b["answer"]):
            return None
        reverse = judge_order(item, adjudicate)
        prompt, wire = judge_prompt(item, *( (b, a) if reverse else (a, b) ))
    else:
        prompt, wire = render(item, native(parents[0]["raw"]) if parents else None)
        reverse = None
    meta = dict(uid=item["uid"], role=role, model=cfg["models"][role], limit=cfg["limit"],
                precision=cfg["precision"], parents=[r["key"] for r in parents],
                target=adjudicate, reverse=reverse, wire=wire,
                transmitted_bytes=len(wire.encode("utf-8")),
                prompt_sha256=sha256(prompt.encode("utf-8")).hexdigest())
    return prompt, {**meta, "key": identity([PROTOCOL, meta])}


def records(items, cfg, out, engine_factory=None):
    found = {}
    for stage in ("A", "B", "C", "M", "judge"):
        role = "A" if stage == "judge" else stage
        path = out / f"{stage}.jsonl"
        rows = cached_rows(path)
        by_key = {r["key"]: r for r in rows}
        if len(by_key) != len(rows):
            raise ValueError(f"Duplicate native records: {path}")
        engine = None
        try:
            for item in items:
                uid = item["uid"]
                if stage == "judge":
                    specs = [(f"judge-{r}", request(
                        item, role, cfg, (found["A", uid], found[r, uid]), adjudicate=r))
                             for r in "BCM"]
                else:
                    parents = (found["A", uid],) if stage != "A" else ()
                    specs = [(stage, request(item, role, cfg, parents))]
                for arm, spec in specs:
                    if spec is None:
                        continue
                    prompt, meta = spec
                    row = by_key.pop(meta["key"], None)
                    if row is None:
                        if engine_factory is None:
                            raise ValueError(f"Incomplete native stage {stage}")
                        if engine is None:
                            engine = engine_factory(role)
                            print(f"Starting native stage {stage}", flush=True)
                        row = {**engine.generate(prompt, cfg["limit"]), **meta}
                        dump(path, row)
                    if any(row.get(k) != v for k, v in meta.items()):
                        raise ValueError(f"Invalid native record metadata: {stage}/{uid}")
                    found[arm, uid] = row
            if by_key:
                raise ValueError(f"Unexpected native records: {path}")
        finally:
            if engine is not None:
                del engine
                gc.collect()
    return found


def collect(root, out):
    if (root / "labels").exists() or (root / "labels.sha256").exists():
        raise ValueError("Native inference cannot access labels")
    items, assignment = pilot.inputs(root)
    torch, models = pilot.gpu_models(REVISIONS)
    cfg = run_config(out, dict(protocol=PROTOCOL, models=models, limit=LIMIT, precision="bf16",
                               manifest_sha256=assignment["manifest_sha256"], split_seed=SEED,
                               torch=torch.__version__, device=torch.cuda.get_device_name(0)),
                     protocol=PROTOCOL)

    def factory(role):
        torch.cuda.empty_cache()
        return GPU(models[role]["path"], "bf16")

    records(items, cfg, out, factory)


def outcome(item, gold, calls):
    uid = item["uid"]
    ar = calls["A", uid]
    a = native(ar["raw"])
    answers = {"A": pilot.cell(a["answer"], [ar], gold)}
    validity = {"A": a["answer"] is not None}
    adopted = {}
    for role in "BCM":
        rr = calls[role, uid]
        b = native(rr["raw"])["answer"]
        validity[role] = b is not None
        jr = calls.get((f"judge-{role}", uid))
        j = native(jr["raw"])["answer"] if jr else None
        value = accepted(a["answer"], b, j, judge_order(item, role))
        chain = [ar, rr] + ([jr] if jr else [])
        answers[role] = pilot.cell(value, chain, gold)
        adopted[role] = bool(jr and b == value == gold and a["answer"] != gold)
    conf = a["confidence"]
    feedback = "high" if a["answer"] is not None and conf is not None and conf >= 70 else "low"
    return {**{k: item[k] for k in pilot.ITEM_KEYS}, "feedback": feedback, "confidence": conf,
            "cells": answers, "valid_native": validity, "adopted_on_disagreement": adopted}


def route(fit, check, pair):
    by_level, by_feedback = defaultdict(list), defaultdict(list)
    for r in fit:
        by_level[r["level"]].append(r)
        by_feedback[r["level"], r["feedback"]].append(r)

    def choose(rows, default):
        if len(rows) < 3:
            return default
        one, two = (sum(r["cells"][role]["correct"] for r in rows) for role in pair)
        return pair[0] if one > two else pair[1] if two > one else default

    result = []
    for row in check:
        s2 = choose(by_level[row["level"]], pair[0])
        s3 = choose(by_feedback[row["level"], row["feedback"]], s2)
        cells = {**row["cells"], "S2": row["cells"][s2], "S3": row["cells"][s3]}
        result.append({**row, "cells": cells, "S2_role": s2, "S3_role": s3})
    return result


def summarize(rows, pair):
    groups = defaultdict(list)
    strong, specialist = pair
    for r in rows:
        groups[r["level"], r["feedback"]].append(r)
    strata = [{"level": level, "feedback": feedback,
               **pilot.contrast(subset, strong, specialist)}
              for (level, feedback), subset in sorted(groups.items())]
    reversals = []
    for level in sorted({r["level"] for r in rows}):
        supported = [s["net"] for s in strata if s["level"] == level and s["n"] >= 3]
        if len(supported) == 2 and min(supported) < 0 < max(supported):
            reversals.append(level)
    changed = sum(r["S2_role"] != r["S3_role"] for r in rows)
    adopted = sum(r["adopted_on_disagreement"][r["S3_role"]] for r in rows)
    metrics = {}
    for arm in ("A", *pair, "S2", "S3"):
        cells = [r["cells"][arm] for r in rows]
        metrics[arm] = dict(correct=sum(r["correct"] for r in cells),
                            **{k: mean(r[k] for r in cells) for k in (
                                "calls", "bytes", "input_tokens", "output_tokens", "generation_seconds")})
    paired = {arm: pilot.contrast(rows, arm, "S3") for arm in ("A", *pair, "S2")}
    validity = {r: sum(row["valid_native"][r] for row in rows) for r in "ABCM"}
    gates = dict(native_format=min(validity[r] for r in ("A", *pair)) >= 0.95 * len(rows),
                 supported_reversal=bool(reversals), adoption=adopted >= 2, path_change=changed >= 2,
                 paired_gain=metrics["S3"]["correct"] - metrics["S2"]["correct"] >= 2
                 and metrics["S3"]["correct"] > max(metrics[k]["correct"] for k in ("A", strong)))
    return dict(n=len(rows), pair=pair, metrics=metrics, paired=paired, reversals=reversals,
                feedback_strata=strata, changed_paths=changed, adopted_on_disagreement=adopted,
                native_valid=validity, gates=gates, passes=all(gates.values()))


def score(root, remote, out):
    items, assignment = pilot.inputs(root)
    cfg = run_config(remote, protocol=PROTOCOL)
    if (cfg["manifest_sha256"] != assignment["manifest_sha256"] or cfg["limit"] != LIMIT
        or cfg["precision"] != "bf16" or cfg["split_seed"] != SEED
        or {k: v["revision"] for k, v in cfg["models"].items()} != REVISIONS):
        raise ValueError("Wrong native generation configuration")
    fit_items, check_items = split(items)
    labels = {r["uid"]: pilot.a3.exact(r["gold"]) for r in locked_rows(
        root / "labels/dev.jsonl", (root / "labels.sha256").read_text().strip())}
    if labels.keys() != {r["uid"] for r in items} or None in labels.values():
        raise ValueError("Invalid native evaluation labels")
    calls = records(items, cfg, remote)
    fit, check = ([outcome(item, labels[item["uid"]], calls) for item in part]
                  for part in (fit_items, check_items))
    primary, control = (route(fit, check, pair) for pair in (("C", "M"), ("C", "B")))
    out.mkdir(parents=True)
    write_rows(out / "fit.jsonl", fit)
    write_rows(out / "check-cm.jsonl", primary)
    write_rows(out / "check-cb.jsonl", control)
    report = dict(protocol=PROTOCOL, fit=len(fit), check=len(check), actual_calls=len(calls),
                  per_stage={arm: sum(1 for k in calls if k[0] == arm)
                             for arm in ("A", "B", "C", "M", "judge-B", "judge-C", "judge-M")},
                  primary=summarize(primary, ("C", "M")),
                  generic_diagnostic=summarize(control, ("C", "B")))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action, args in ((collect, ("root", "out")), (score, ("root", "remote", "out"))):
        cmd = sub.add_parser(action.__name__)
        for name in args:
            cmd.add_argument(name, type=Path)
        cmd.set_defaults(func=action, fields=args)
    args = parser.parse_args()
    args.func(*(getattr(args, k) for k in args.fields))
