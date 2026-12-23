"""Blitzer et al. (ACL 2007) multi-domain sentiment. No raw reviews exported."""

import argparse
import tarfile
from hashlib import sha256
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from orchestrator.selection.core import Bank, Budget, fit, frontier, interval, replay, write

SHA = "92d68e2c85be192f908f16fd4c5c9eb4fe8c3be6d2fdf7f013427de7b81fbfdd"
DOMAINS = ("books", "dvd", "electronics", "kitchen")


def data(path):
    if sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("unexpected archive")
    docs = []
    y = []
    domains = []
    keys = []
    seen = set()
    with tarfile.open(path) as tar:
        for i, d in enumerate(DOMAINS):
            for label, kind in enumerate(("negative", "positive")):
                for line in tar.extractfile(f"processed_acl/{d}/{kind}.review"):
                    tokens = line.decode("latin1").split()
                    if tokens.pop() != "#label#:" + kind:
                        raise ValueError("label")
                    doc = {key: int(n) for key, n in (f.rsplit(":", 1) for f in tokens)}
                    if not doc:
                        continue
                    uid = sha256(repr(sorted(doc.items())).encode()).hexdigest()
                    if uid in seen:
                        continue
                    seen.add(uid)
                    docs.append(doc)
                    keys.append(uid)
                    domains.append(i)
                    y.append(label)
    return docs, np.array(y), np.array(domains), np.array(keys)


def split(y, z):
    rng = np.random.default_rng(252)
    subsets = np.full(len(y), "ood", dtype="<U6")
    for d in range(3):
        for label in (0, 1):
            ids = rng.permutation(np.flatnonzero((z == d) & (y == label)))
            for part, name in zip(
                np.split(ids, (np.array([0.5, 0.7, 0.8]) * len(ids)).astype(int)),
                ("base", "route", "valid", "test"),
            ):
                subsets[part] = name
    return subsets


def signals(docs, y, z, part):
    base = part == "base"
    vec = DictVectorizer()
    vec.fit([doc for doc, b in zip(docs, base) if b])
    counts = vec.transform(docs)
    x = TfidfTransformer().fit(counts[base]).transform(counts)
    # Capacity proxy: number of selected input features (rounded up in
    # units of 4096). Cost is a model capacity proxy, not measured latency.
    large = LogisticRegression(C=4, solver="liblinear", random_state=0).fit(
        x[base], y[base]
    )
    L = large.predict(x)
    small = SelectKBest(chi2, k=1024).fit(counts[base], z[base]).transform(counts)
    diag = MultinomialNB().fit(small[base], z[base]).predict(small)
    messages = [diag]
    for d in range(3):
        ids = base & (z == d)
        sub = SelectKBest(chi2, k=8192).fit(counts[ids], y[ids]).transform(counts)
        p = MultinomialNB(alpha=1.0).fit(sub[ids], y[ids]).predict_proba(sub)[:, 1]
        messages.append((p >= 0.5).astype(int) + 2 * (np.abs(p - 0.5) >= 0.30))
    return np.column_stack(messages), L, int(np.ceil(x.shape[1] / 4096))


def run(path, out):
    docs, y, z, keys = data(path)
    part = split(y, z)
    signals0, L, capacity = signals(docs, y, z, part)
    print("splits", np.unique(part, return_counts=True), "L units", capacity)
    joint = []
    for i in np.flatnonzero(part != "base"):
        d, a, b, c = signals0[i]
        joint.append(
            {
                "item": keys[i],
                "split": part[i],
                "domain": DOMAINS[z[i]],
                "y": y[i],
                "L": L[i],
                "D": d,
                "A": a,
                "B": b,
                "C": c,
            }
        )
    write(out / "joint.csv", joint)
    metrics = []
    diffs = []
    for mode in ("answer", "structured"):
        msg = signals0.copy()
        bits = 1 if mode == "answer" else 2
        if bits == 1:
            msg[:, 1:] %= 2

        def bank(s, msg=msg):
            return Bank.empirical(msg[part == s], y[part == s])

        train = bank("route")
        val = bank("valid")
        # D costs 1 capacity unit / 2 bits. Expert costs 2 units / 1 or 2 bits.
        for cap, comm in [(3, 4), (5, 6), (7, 8), (max(7, capacity), 8)]:
            budget = Budget(cap, comm, 4, ((1, 2),) + ((2, bits),) * 3)
            trials = []
            for level in range(4):
                for price in [(0.0, 0.0), (0.01, 0.0), (0.0, 0.01), (0.01, 0.01)]:
                    tree = fit(train, budget, level, price)
                    va = replay(tree, val, budget).mean(0)
                    trials.append((level, price, tree, va))
            selected = []
            for l in range(4):
                ids = [j for j, x in enumerate(trials) if x[0] == l]
                selected.append(
                    max(ids, key=lambda j: tuple(trials[j][3][:3] * [1, -1, -1]))
                )
            for split_name in ("test", "ood"):
                test = bank(split_name)
                large_ok = (L[part == split_name] == test.y).astype(float)
                res = [replay(tree, test, budget) for _, _, tree, _ in trials]
                points = [r.mean(0)[:3] for r in res]
                if cap >= capacity:
                    points.append((large_ok.mean(), capacity, 1))
                front = frontier(points)
                base = {
                    "split": split_name,
                    "mode": mode,
                    "C": cap,
                    "M": comm,
                    "n": len(test.y),
                    "L": large_ok.mean(),
                    "L_cost": capacity,
                    "L_feasible": cap >= capacity,
                }
                for j, (l, price, tree, va) in enumerate(trials):
                    acc, k, d, back = res[j].mean(0)
                    metrics.append(
                        dict(
                            **base,
                            method=f"S{l}",
                            train_c=price[0],
                            train_m=price[1],
                            selected=j in selected,
                            accuracy=acc,
                            compute=k,
                            communication=d,
                            unseen=back,
                            empirical_front=j in front,
                        )
                    )
                for hi, lo in [(1, 0), (2, 1), (3, 2), (3, -1)]:
                    if lo < 0 and cap < capacity:
                        continue
                    delta = res[selected[hi]][:, 0] - (
                        res[selected[lo]][:, 0] if lo >= 0 else large_ok
                    )
                    mean, lower, upper = interval(delta)
                    diffs.append(
                        dict(
                            **base,
                            contrast=f"S{hi}-" + (f"S{lo}" if lo >= 0 else "L"),
                            delta=mean,
                            lo=lower,
                            hi=upper,
                            wins=int((delta > 0).sum()),
                            losses=int((delta < 0).sum()),
                        )
                    )
    write(out / "metrics.csv", metrics)
    write(out / "paired.csv", diffs)
    for r in diffs:
        if r["mode"] == "structured" and r["C"] == 5 and r["contrast"] == "S3-S2":
            print(r)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.archive, a.out)
