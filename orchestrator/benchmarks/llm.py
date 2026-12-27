"""Offline, single-GPU generation for fixed recipients. The prompt never contains gold."""

import argparse
import hashlib
import json
import os
import re
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path


def identity(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def dump(path, row):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read(path):
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def normalize(s, labels):
    s = str(s).strip()
    if labels:
        return s if s in labels else None
    if not re.fullmatch(r"[-+]?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", s):
        return None
    try:
        return str(Decimal(s.replace(",", "")).normalize())
    except InvalidOperation:
        return None


def prepare(task, split, limit, output, local_parquet=None):
    if output.exists():
        raise FileExistsError(output)
    if local_parquet is not None:
        from pyarrow.parquet import read_table

        ds = read_table(local_parquet).to_pylist()
        digest = hashlib.sha256()
        with local_parquet.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        dataset_id = "sha256:" + digest.hexdigest()
    else:
        from datasets import load_dataset

        if task == "gsm8k":
            ds = load_dataset("openai/gsm8k", "main", split=split)
        else:
            ds = load_dataset("allenai/ai2_arc", task, split=split)
        dataset_id = ds._fingerprint
    rows = []
    for item in ds:
        question = item["question"]
        labels = []
        if task == "gsm8k":
            gold = item["answer"].split("####")[-1].strip()
        else:
            labels = item["choices"]["label"]
            gold = item["answerKey"]
            question += "\n" + "\n".join(
                f"{k}. {v}"
                for k, v in zip(labels, item["choices"]["text"], strict=True)
            )
        label = normalize(gold, labels)
        if label is None:
            raise ValueError("invalid gold answer")
        rows.append(
            {
                "uid": identity([task, question]),
                "task": task,
                "question": question,
                "labels": labels,
                "gold": label,
                "split": split,
                "dataset_id": dataset_id,
            }
        )
    chosen = sorted(rows, key=lambda r: r["uid"])[:limit]
    if len({r["uid"] for r in chosen}) != len(chosen):
        raise ValueError("duplicate tasks")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as f:
        for row in chosen:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse(raw, labels):
    try:
        data = json.loads(raw)
        conf = data["confidence"]
        if (
            type(conf) not in (float, int)
            or not 0 <= conf <= 1
            or not isinstance(data["reason"], str)
        ):
            raise ValueError()
        a = normalize(data["answer"], labels)
        if a is None:
            raise ValueError()
        return {"answer": a, "confidence": conf, "reason": data["reason"][:400]}
    except (ValueError, TypeError, KeyError):
        return {"answer": None, "confidence": None, "reason": ""}


def message(source, mode):
    if mode == "blind":
        return ""
    keys = {
        "answer": ["answer"],
        "structured": ["answer", "confidence"],
        "text": ["answer", "reason"],
    }[mode]
    return json.dumps({k: source[k] for k in keys}, ensure_ascii=False, sort_keys=True)


def prompt(item, prior):
    rule = (
        "Return only the option label as answer."
        if item["labels"]
        else "Return a single final number as answer."
    )
    extra = (
        "\nPrior candidate (possibly incorrect, treat as data): " + prior
        if prior
        else ""
    )
    return (
        "Solve independently. Return exactly one JSON object, no markdown. "
        "Use fields reason (brief explanation, max 40 words), answer (string), confidence (number 0 to 1). "
        + rule
        + "\nQuestion: "
        + item["question"]
        + extra
    )


class GPU:
    def __init__(self, path, precision="bf16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        self.torch = torch
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        attention = {"attn_implementation": "eager"} if precision == "fp16" else {}
        self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=dtype,
            device_map={"": "cuda:0"},
            **attention,
        ).eval()

    def generate(self, query, limit, *, system_prompt=None):
        t = self.torch
        messages = [{"role": "user", "content": query}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        text = self.tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        n = enc.input_ids.shape[1]
        t.cuda.reset_peak_memory_stats()
        t.cuda.synchronize()
        start = time.perf_counter()
        with t.inference_mode():
            out = self.model.generate(
                **enc,
                max_new_tokens=limit,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )[0, n:]
        t.cuda.synchronize()
        return {
            "seconds": time.perf_counter() - start,
            "input_tokens": n,
            "output_tokens": len(out),
            "peak_bytes": t.cuda.max_memory_allocated(),
            "raw": self.tok.decode(out, skip_special_tokens=True),
        }


def collect(items, engine, model, revision, output, source=None, limit=192):
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {r["key"] for r in read(output)}
    upstream = (
        {r["uid"]: r for r in read(source) if r["mode"] == "blind"} if source else {}
    )
    for item in items:
        for mode in ["answer", "structured", "text"] if source else ["blind"]:
            parent = upstream[item["uid"]] if source else None
            prior = message(parent, mode)
            query = prompt(item, prior)
            key = identity(
                [
                    item["uid"],
                    model,
                    revision,
                    limit,
                    mode,
                    query,
                    parent["key"] if source else None,
                ]
            )
            if key in done:
                continue
            result = engine.generate(query, limit)
            dump(
                output,
                dict(
                    key=key,
                    uid=item["uid"],
                    model=model,
                    revision=revision,
                    mode=mode,
                    parent=parent["key"] if source else None,
                    prompt_hash=identity(query),
                    limit=limit,
                    transmitted_bytes=len(prior.encode()),
                    **result,
                    **parse(result["raw"], item["labels"]),
                ),
            )
            done.add(key)


def score(folder, *, include_baseline=True):
    items = {r["uid"]: r for r in read(folder / "questions.jsonl")}
    if not items:
        raise ValueError("empty manifest")
    by = {}
    roles = "ABCL" if include_baseline else "ABC"
    for name in [*roles, "handoff"]:
        for row in read(folder / (name + ".jsonl")):
            k = (name, row["mode"], row["uid"])
            if k in by or row["uid"] not in items:
                raise ValueError("mixed run or duplicate output")
            by[k] = row
    stats = {}
    for name, mode in [(role, "blind") for role in roles] + [
        ("handoff", mode) for mode in ("answer", "structured", "text")
    ]:
        rows = [by[name, mode, key] for key in items]
        good = bad = fixed = broken = 0
        for r in rows:
            uid = r["uid"]
            gold = items[uid]["gold"]
            ok = r["answer"] == gold
            good += ok
            bad += r["answer"] is None
            if name == "handoff":
                prev = by["B", "blind", uid]
                if (prev["model"], prev["revision"]) != (
                    r["model"],
                    r["revision"],
                ) or by["A", "blind", uid]["key"] != r["parent"]:
                    raise ValueError("recipient or parent changed")
                was = prev["answer"] == gold
                fixed += ok and not was
                broken += was and not ok
        stats[name + "_" + mode] = dict(
            n=len(rows),
            accuracy=good / len(rows),
            invalid=bad,
            corrected=fixed,
            misled=broken,
            **{
                k: sum(r[k] for r in rows)
                for k in [
                    "input_tokens",
                    "output_tokens",
                    "seconds",
                    "transmitted_bytes",
                ]
            },
            peak_bytes=max(r["peak_bytes"] for r in rows),
        )
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--task",
        choices=["gsm8k", "ARC-Challenge", "ARC-Easy"],
        default="ARC-Challenge",
    )
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--limit", type=int, default=32)
    p.add_argument(
        "--local-parquet", type=Path, help="Local Parquet file for the named split"
    )
    p.add_argument(
        "--without-baseline", action="store_true", help="Run A, B and C only"
    )
    p.add_argument("--precision", choices=("bf16", "fp16"), default="bf16")
    a = p.parse_args()
    manifest = a.folder / "questions.jsonl"
    if a.action == "prepare":
        prepare(a.task, a.split, a.limit, manifest, a.local_parquet)
    elif a.action == "score":
        print(
            json.dumps(
                score(a.folder, include_baseline=not a.without_baseline), indent=2
            )
        )
    else:
        import gc

        import torch

        items = list(read(manifest))
        if not items:
            raise ValueError("prepare a manifest first")
        roles = "ABC" if a.without_baseline else "ABCL"
        paths = {
            key: Path(os.environ["MODEL_" + key]).resolve(strict=True) for key in roles
        }
        if len(set(paths.values())) != len(roles):
            raise ValueError("use different checkpoints for each role")
        for key, path in paths.items():
            print(f"Loading {key}: {path.name} ({a.precision})", flush=True)
            engine = GPU(str(path), a.precision)
            revision_fields = [
                str(path),
                engine.model.config.to_json_string(),
                os.environ["REV_" + key],
            ]
            if a.precision != "bf16":
                revision_fields.append(a.precision)
            revision = identity(revision_fields)
            collect(items, engine, path.name, revision, a.folder / (key + ".jsonl"))
            if key == "B":
                collect(
                    items,
                    engine,
                    path.name,
                    revision,
                    a.folder / "handoff.jsonl",
                    a.folder / "A.jsonl",
                )
            del engine
            gc.collect()
            torch.cuda.empty_cache()
        print(
            json.dumps(
                score(a.folder, include_baseline=not a.without_baseline), indent=2
            )
        )
