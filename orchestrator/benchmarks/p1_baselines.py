"""Development-fitted real-task baselines, scored only on held-out archived records."""

import argparse
import csv
import json
from itertools import permutations, product
from pathlib import Path
from statistics import median

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from orchestrator.selection.core import interval, write
from . import p0_digits
from .answer_order import MAX_PRIOR_BYTES, ORDERS
from .llm import message, read
from .llm_evaluation import bundle, fingerprint
from .llm_policy import CAPS, COMPUTE, EXPERTS, Policy, cap_cost, execute, fit, legal, reply

MAIN = CAPS["main"]
SCORE_PRICES = (0.005, 0.00025)
NOMINAL_B = {"A": 4, "B": 7, "C": 3, "L": 14}


def quality_features(item, rec, cut):
    answer, high, size = reply(rec, structured=True)
    return [float(len(item["stem"].split()) > cut), float(answer is not None),
            float(high), size / 48.]


def fit_quality(items, records, gold, cut):
    models = {}
    for role in EXPERTS:
        examples = [records[role][item["uid"]] for item in items]
        x = [quality_features(item, rec, cut) for item, rec in zip(items, examples, strict=True)]
        y = [rec["answer"] == gold[item["uid"]] for item, rec in zip(items, examples, strict=True)]
        if len(set(y)) == 1:
            models[role] = dict(intercept=float(np.log((sum(y)+1)/(len(y)-sum(y)+1))),
                                weights=[0.] * 4)
        else:
            clf = LogisticRegression(solver="lbfgs", alpha=1).fit(x, y)
            models[role] = dict(intercept=float(clf.intercept_[0]), weights=clf.coef_[0].tolist())
    return models


def serve(spec, item, fetch):
    if "policy" in spec:
        return execute(Policy.from_dict(spec["policy"]), item, fetch)
    path, wire, answer = "", 0, None
    if spec["method"] == "length-router" or "models" in spec:
        path, wire = "D", 1
    if spec["method"] == "length-router":
        roles = spec["routes"][int(len(item["stem"].split()) > spec["cut"])]
    else:
        roles = spec["order"]
    totals = dict(input_tokens=0, output_tokens=0, seconds=0.)
    for role in roles:
        if role not in legal(path, MAIN):
            raise ValueError("Baseline exceeds hard caps")
        path += role
        rec = fetch(role)
        final, high, size = reply(rec, structured=True)
        wire += size
        for k in totals:
            totals[k] += rec[k]
        if final is None:
            continue
        answer = final
        if "models" in spec:
            q = spec["models"][role]
            score = expit(q["intercept"] + np.dot(quality_features(item, rec, spec["cut"]),
                                                q["weights"]))
        else:
            score = 1. if high else .5
        if score >= spec.get("threshold", 0.):
            break
    assert cap_cost(path)[1] >= wire
    return dict(answer=answer, path=path, compute=cap_cost(path)[0], wire_bytes=wire, **totals)


def score(items, records, gold, spec):
    out = []
    for item in items:
        uid = item["uid"]
        res = serve(spec, item, lambda role: records[role][uid])
        out.append(dict(uid=uid, correct=int(res["answer"] == gold[uid]), **res))
    return out


def select(specs, items, records, gold, prices=(0., 0.), min_escalation=0.):
    best, best_key = None, None
    for spec in specs:
        rows = score(items, records, gold, spec)
        escalated = np.mean([len(r["path"].replace("D", "")) >= 2 for r in rows])
        if escalated < min_escalation:
            continue
        a, c, m = (np.mean([r[k] for r in rows]) for k in ("correct", "compute", "wire_bytes"))
        key = (a - prices[0] * c - prices[1] * m, -c, -m)
        if best_key is None or key > best_key:
            best, best_key = dict(**spec, development=dict(accuracy=a, compute=c, wire_bytes=m,
                                                          escalation=escalated)), key
    if best is None:
        raise ValueError("no feasible cascade meets the development escalation floor")
    return best


def fit_specs(train, train_records, train_gold, dev, dev_records, dev_gold):
    cut = median(len(item["stem"].split()) for item in train)
    models = fit_quality(train, train_records, train_gold, cut)
    choices = {"single-small": [{"method": "single-small", "order": a} for a in EXPERTS],
               "length-router": [{"method": "length-router", "routes": pair, "cut": cut}
                                 for pair in product(EXPERTS, repeat=2)]}
    for name, prefix, thresholds in (
        ("confidence-cascade", "", (0., .75, 1.01)),
        ("frugalgpt-adapted", "D", tuple(np.linspace(0, 1, 21))),
    ):
        specs = []
        for n in (1, 2):
            for roles in permutations(EXPERTS, n):
                route = "".join(roles)
                if not all(role in legal(prefix + route[:i], MAIN) for i, role in enumerate(roles)):
                    continue
                if name == "confidence-cascade" and any(COMPUTE[a] > COMPUTE[b]
                                                         for a, b in zip(roles, roles[1:])):
                    continue
                for cutpoint in (thresholds if n > 1 else (0.,)):
                    spec = dict(method=name, order=route, threshold=float(cutpoint))
                    if prefix:
                        spec.update(models=models, cut=cut)
                    specs.append(spec)
        choices[name] = specs
    name = "price-aware-plan"
    choices[name] = [
        dict(method=name, prices=price,
             policy=fit(train, train_records, train_gold, MAIN, 3, True, price).as_dict())
        for price in ((0., 0.), (.002, .0005), SCORE_PRICES, (.01, .0005), (.02, .001))
    ]
    frozen = {name: select(options, dev, dev_records, dev_gold,
                           SCORE_PRICES if name == "price-aware-plan" else (0., 0.))
              for name, options in choices.items()}
    for original in ("confidence-cascade", "frugalgpt-adapted"):
        name = original + "-active"
        options = [dict(spec, method=name) for spec in choices[original]]
        frozen[name] = select(options, dev, dev_records, dev_gold, min_escalation=.10)
    return frozen


def paired(before, after):
    assert len(before) == len(after) and all(a["uid"] == b["uid"]
                                              for a, b in zip(before, after, strict=True))
    d = np.array([b["correct"] - a["correct"] for a, b in zip(before, after, strict=True)])
    delta, lo, hi = interval(d)
    return dict(delta=delta, lo=lo, hi=hi, corrected=int((d > 0).sum()), misled=int((d < 0).sum()))


def formal(root, out):
    train, y_train, r_train, _ = bundle(root, "train")
    dev, y_dev, r_dev, _ = bundle(root, "dev")
    old = json.loads((root / "frozen.json").read_text())
    if old["inputs"] != fingerprint(root):
        raise ValueError("Formal archive input fingerprint changed")
    refs = {(entry["source"], entry["level"]): entry["policy"]
            for entry in old["policies"] if entry["budget"] == "main" and entry["structured"]}
    sources = {}
    for source in ("ARC-Challenge", "gsm8k"):
        sources[source] = fit_specs(train[source], r_train, y_train, dev[source], r_dev, y_dev)
        for level in (2, 3):
            sources[source][f"S{level}"] = dict(method=f"S{level}", policy=refs[source, level])
    (out / "llm-baselines-frozen.json").write_text(json.dumps(sources, indent=2) + "\n")
    test, y, records, _ = bundle(root, "test")
    rows, comparisons = [], []
    outputs = {}
    for task, items in test.items():
        source = "ARC-Challenge" if task == "ARC-Easy" else task
        policies = sources[source]
        result = {k: score(items, records, y, spec) for k, spec in policies.items()}
        large = []
        for item in items:
            uid = item["uid"]
            row = records["L"][uid]
            answer, _, size = reply(row, structured=True)
            large.append(dict(uid=uid, correct=int(answer == y[uid]), answer=answer, path="L",
                              compute=COMPUTE["L"], wire_bytes=size,
                              **{k: row[k] for k in ("input_tokens", "output_tokens", "seconds")}))
        result["L"] = large
        outputs[task] = result
        for name, items_scored in result.items():
            key = dict(task=task, method=name, n=len(items_scored))
            means = {f: np.mean([r[f] for r in items_scored])
                     for f in ("correct", "compute", "wire_bytes", "input_tokens", "output_tokens", "seconds")}
            dense = [sum(2 * NOMINAL_B[role] * (records[role][r["uid"]]["input_tokens"]
                         + records[role][r["uid"]]["output_tokens"])
                         for role in r["path"] if role != "D") for r in items_scored]
            rows.append(dict(**key, **means, dense_proxy_g=np.mean(dense),
                             p95_generation_seconds=np.quantile([r["seconds"] for r in items_scored], .95),
                             escalation=np.mean([len(r["path"].replace("D", "")) >= 2 for r in items_scored]),
                             peak_compute=max(r["compute"] for r in items_scored),
                             peak_wire_bytes=max(r["wire_bytes"] for r in items_scored),
                             paths=" ".join(sorted({r["path"] for r in items_scored}))))
            if name != "S3":
                comparisons.append(dict(**key, baseline="S3", **paired(result["S3"], items_scored)))
    write(out / "llm-baselines.csv", rows)
    write(out / "llm-baselines-paired.csv", comparisons)
    return outputs, records, y


def reviews(root, out):
    with root.open(newline="") as f:
        rows = list(csv.DictReader(f))
    labels = "ABC"
    val = [r for r in rows if r["split"] == "valid"]
    best = max(labels, key=lambda role: sum(int(r[role]) % 2 == int(r["y"]) for r in val))
    totals = []
    for split in ("test", "ood"):
        subset = [r for r in rows if r["split"] == split]
        for method in ("single-small", "domain-router"):
            roles = [best if method == "single-small" else labels[int(r["D"])] for r in subset]
            a = sum(int(r[role]) % 2 == int(r["y"]) for r, role in zip(subset, roles, strict=True))
            totals.append(dict(split=split, method=method, n=len(subset), correct=a,
                               accuracy=a / len(subset), mean_c=2 if method == "single-small" else 3,
                               mean_m=2 if method == "single-small" else 4,
                               expert=best if method == "single-small" else "D -> A/B/C"))
    assert next(r["correct"] for r in totals if r["split"] == "test"
                and r["method"] == "domain-router") == 947
    write(out / "review-baselines.csv", totals)


def repeated_gsm(root, out):
    manifest = json.loads((root / "gsm-manifest.json").read_text())["test"]
    blind = {(r["uid"], r["order"]): r for r in read(root / "test-A.jsonl")}
    transfer = {(r["uid"], r["order"]): r for r in read(root / "test-C.jsonl")}
    assert len(blind) == len(manifest) * 2 == 128
    items = {group: [] for group in ("A-reason-first", "A-twice-valid-fallback", "A-to-C-reason-first")}
    for entry in manifest:
        uid, y = entry["item"]["uid"], entry["gold"]
        first, reason = (blind[uid, order] for order in ORDERS)
        c = transfer.get((uid, ORDERS[1]))
        assert (first["revision"] == reason["revision"] and first["key"] != reason["key"]
                and first["parent"] is None and reason["parent"] is None)
        sent = len(message(reason, "text").encode("utf8"))
        assert (c is not None) == (sent <= MAX_PRIOR_BYTES and bool(reason["reason"])), uid
        if c is not None:
            assert c["parent"] == reason["key"] and c["prior_bytes"] == sent
        trials = (
            (reason, [(reason, "A")], reply(reason, True)[2]),
            (reason if reason["answer"] is not None else first, [(first, "A"), (reason, "A")],
             reply(reason, True)[2] + reply(first, True)[2]),
            (c or reason, [(reason, "A")] + ([(c, "C")] if c else []),
             c["prior_bytes"] + reply(c, True)[2] if c else reply(reason, True)[2]),
        )
        for name, (chosen, seq, wire) in zip(items, trials, strict=True):
            compute = sum(COMPUTE[role] for _, role in seq)
            assert compute <= 10 and len(seq) <= 2 and wire <= 192
            items[name].append(dict(uid=uid, method=name, correct=int(chosen["answer"] == y),
                                    path="".join(role for _, role in seq), compute=compute,
                                    wire_bytes=wire,
                                    dense_proxy_g=sum(2*NOMINAL_B[role] *
                                                      (r["input_tokens"] + r["output_tokens"])
                                                      for r, role in seq),
                                    **{k: sum(record[k] for record, _ in seq)
                                       for k in ("input_tokens", "output_tokens", "seconds")}))
    rows = []
    for name, sample in items.items():
        rows.append(dict(method=name, n=len(sample), **{k: np.mean([r[k] for r in sample])
                         for k in ("correct", "compute", "wire_bytes", "input_tokens",
                                   "output_tokens", "seconds", "dense_proxy_g")},
                         p95_generation_seconds=np.quantile([r["seconds"] for r in sample], .95),
                         **paired(items["A-to-C-reason-first"], sample)))
    write(out / "gsm-repeat-items.csv", [r for trial in items.values() for r in trial])
    write(out / "gsm-repeat.csv", rows)


def repeated_digits(frozen, out):
    cfg = json.loads(frozen.read_text())
    x, digit, ids, split = p0_digits.data()
    model = p0_digits.Experts(x[split == 0], digit[split == 0])
    assert cfg["experts"] == model.fingerprints()
    assert cfg["dataset"] == p0_digits.digest(x, digit, ids, split)

    def transformed(images, shift):
        dr, dc = shift
        canvas = np.pad(images.reshape(-1, 8, 8), ((0, 0), (1, 1), (1, 1)))
        return canvas[:, 1-dr:9-dr, 1-dc:9-dc].reshape(-1, 64)

    def second(images, shift):
        vec = p0_digits.pool(transformed(images, shift) / 16)
        prototype = p0_digits.pool(model.centroids)
        return ((vec[:, None] - prototype) ** 2).sum(axis=2).argmin(1) % 2

    a, y = model.observe(x[split == 1]), digit[split == 1] % 2
    route, valid = model.observe(x[split == 2]), digit[split == 2] % 2
    best = None
    for shift in product((-1, 0, 1), repeat=2):
        again = second(x[split == 1], shift)
        tab = p0_digits.terminal_tables(np.column_stack((a[:, :2], again, again)), y, 2)
        z, msg = route[:, 0], route[:, 1]
        pred = tab[z, msg, 0, second(x[split == 2], shift)]
        key = (int((pred == valid).sum()), -sum(map(abs, shift)))
        if best is None or key > best[0]:
            best = key, shift, tab
    _, shift, tab = best
    (out / "digits-repeat-frozen.json").write_text(json.dumps(dict(shift=shift, votes=tab.tolist(),
        development_accuracy=best[0][0]/len(valid)), indent=2) + "\n")
    test = split == 3
    msg, gold = model.observe(x[test]), digit[test] % 2
    policy = cfg["policies"]["structured-equal-calls"]
    candidates = {}
    for method in ("S2", "S3"):
        replayed = p0_digits.replay(msg, policy, method)
        assert (replayed[:, 2:] == [5, 4]).all()
        candidates[method] = replayed[:, 0]
    assert p0_digits.budget(2, 4).spent((0, 1)) == (3, 3)
    # The extra invocation of the same parity head has the expert cost and
    # returns only its one-bit answer; this control does not query B/C.
    candidates["A-repeat"] = tab[msg[:, 0], msg[:, 1], 0, second(x[test], shift)]
    rows = []
    for method, pred in candidates.items():
        sample = [dict(uid=uid, correct=int(a == b)) for uid, a, b in zip(ids[test], pred, gold, strict=True)]
        ref = [dict(uid=uid, correct=int(a == b))
               for uid, a, b in zip(ids[test], candidates["S3"], gold, strict=True)]
        rows.append(dict(method=method, n=len(gold), correct=int((pred == gold).sum()),
                         accuracy=float((pred == gold).mean()), compute=5, wire_bits=4,
                         **paired(ref, sample)))
    write(out / "digits-repeat.csv", rows)


if __name__ == "__main__":
    from orchestrator import RESULTS

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=RESULTS / "benchmarks")
    cli.add_argument("--digits-frozen", type=Path, default=RESULTS / "p0" / "digits-frozen.json")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    formal(args.archive / "llm-formal-bf16", args.out)
    reviews(args.archive / "reviews" / "joint.csv", args.out)
    repeated_gsm(args.archive / "gsm-a40", args.out)
    repeated_digits(args.digits_frozen, args.out)
    print("Scored formal LLM, review, and two same-model repeat controls")
