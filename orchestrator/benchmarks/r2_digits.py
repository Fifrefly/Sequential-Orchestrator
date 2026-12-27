"""Post-hoc simple routing and single-model controls on the P0 digits protocol."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.svm import SVC

from orchestrator import RESULTS
from orchestrator.selection import core
from . import p0_digits as p0

COMPARISONS = (("S3", "S2"), ("hint-no-D", "S3"), ("full-resolution-A", "S3"),
               ("full-binary-svm", "S3"), ("full-multiclass-svm", "S3"),
               ("free-S3-M3", "S3"))


def walk(tree, messages, budget):
    """Return terminal prediction, actual call prefix and costs without peeking."""
    node, seq = tree, ()
    while node.act >= 0:
        a = node.act
        assert a in budget.legal(seq)
        seq = (*seq, a)
        msg = messages[a]
        child = node.children.get(msg)
        if child is None:
            answer = msg % 2 if a else node.guess
            break
        node = child
    else:
        answer = -1 - node.act
    return int(answer), "".join("DABC"[a] for a in seq), *budget.spent(seq)


def run_split(x, digits, split, frozen=None):
    base = split == 0
    expert = p0.Experts(x[base], digits[base])
    terminal, route, test = [(expert.observe(x[split == j]), digits[split == j] % 2)
                             for j in (1, 2, 3)]
    if frozen is not None:
        if (p0.environment() != frozen["environment"] or
                expert.fingerprints() != frozen["experts"]):
            raise ValueError("P0 source or frozen models differ")
        for name, bits, cap, forced in p0.SETTINGS:
            if p0.fit_policy(terminal, route, bits, cap, forced) != frozen["policies"][name]:
                raise ValueError(f"stored P0 policy does not match development inputs: {name}")
    msg, gold = test
    n = len(gold)
    outputs = {}
    full_grid = np.array([len(m.support_) for m in expert.specialists])

    def record(name, pred, paths, c, m, pooled=None):
        costs = np.broadcast_to(c, (n,))
        width = np.broadcast_to(m, (n,))
        steps = np.broadcast_to(paths, (n,))
        # RBF kernel calls refer to the number of support vectors used by
        # each paid specialist, not end-to-end FLOPs or latency.
        kernels = np.array([(full_grid[0] if "B" in seq else 0) +
                            (full_grid[1] if "C" in seq else 0) for seq in steps])
        if pooled is not None:
            kernels[:] = len(pooled.support_)
        outputs[name] = (np.asarray(pred, dtype=int), steps, costs, width, kernels)

    record("pooled-A", msg[:, 1] % 2, "A", 2, 2)
    fixed = p0.fit_policy(terminal, route, 2, 4, False)
    for method in ("S2", "S3"):
        pred, acts, c, m = p0.replay(msg, fixed, method).T
        record(method, pred, ["DA" + ("DABC"[a] if a >= 0 else "") for a in acts], c, m)

    hint = msg[:, 1] // 2
    chosen = msg[np.arange(n), hint + 2]
    path = np.where(hint == 0, "AB", "AC")
    record("hint-no-D", chosen, path, 4, 3)
    # The route and final prediction do not consume A's parity bit.
    record("hint-only-no-D", chosen, path, 4, 2)

    def full_message(j, entries):
        h, y = entries
        scaled = x[split == j] / 16
        guess = ((scaled[:, None] - expert.centroids)**2).sum(axis=2).argmin(axis=1)
        adjusted = h.copy()
        assert np.array_equal(guess >= 5, h[:, 1] // 2)
        adjusted[:, 1] = guess % 2 + 2 * (guess >= 5)
        return adjusted, y

    full_terminal, full_route, full_test = [full_message(j, entries)
                                            for j, entries in enumerate((terminal, route, test), 1)]
    record("full-resolution-A", full_test[0][:, 1] % 2, "A", 2, 2)
    full_fitted = p0.fit_policy(full_terminal, full_route, 2, 4, False)
    for method in ("S2", "S3"):
        pred, acts, c, m = p0.replay(full_test[0], full_fitted, method).T
        record("full-head-" + method, pred, ["DA" + ("DABC"[a] if a >= 0 else "") for a in acts], c, m)

    for name, target in (("full-binary-svm", digits[base] % 2),
                         ("full-multiclass-svm", digits[base])):
        svc = SVC(C=5, gamma=1 / 16, kernel="rbf").fit(x[base] / 16, target)
        record(name, svc.predict(x[split == 3] / 16) % 2, "L", np.nan, 1, pooled=svc)

    # The generic tree DP fits from the route split; unlike the P0 fixed
    # prefix, it chooses both the first call and the final prediction.
    development = core.Bank.empirical(*route)
    for m in (3, 4):
        budget = p0.budget(2, m)
        for level in (2, 3):
            tree = core.fit(development, budget, level)
            pred, paths, c, comm = zip(*(walk(tree, row, budget) for row in msg), strict=True)
            assert (np.asarray(c) <= 5).all() and (np.asarray(comm) <= m).all()
            record(f"free-S{level}-M{m}", pred, paths, c, comm)
    return outputs, gold


def read_frozen(frozen, x, y, ids, split):
    cfg = json.loads(frozen.read_text())
    if p0.digest(x, y, ids, split) != cfg["dataset"]:
        raise ValueError("P0 dataset no longer matches its frozen fingerprint")
    if cfg["sizes"] != np.bincount(split).tolist():
        raise ValueError("P0 split sizes changed")
    return cfg


def compare(outputs, gold, name, baseline):
    accuracy = (outputs[name][0] == gold).astype(int)
    ref = (outputs[baseline][0] == gold).astype(int)
    delta = accuracy - ref
    fixes, harms = int((delta > 0).sum()), int((delta < 0).sum())
    mean, lo, hi = core.interval(delta)
    return dict(method=name, reference=baseline, n=len(gold), delta=mean, lo=lo, hi=hi,
                corrected=fixes, misled=harms,
                p_exact=binomtest(fixes, fixes + harms).pvalue if fixes + harms else 1.)


def run(frozen, out, count):
    x, digits, ids, original = p0.data()
    cfg = read_frozen(frozen, x, digits, ids, original)
    base, gold = run_split(x, digits, original, cfg)
    anchors = {"pooled-A": 295, "S2": 316, "S3": 332, "hint-no-D": 333,
               "full-resolution-A": 326, "full-binary-svm": 341, "full-multiclass-svm": 341}
    assert all(int((base[name][0] == gold).sum()) == n for name, n in anchors.items())
    obs = []
    summaries, splits, routes = [], [], []

    def accumulate(outputs, answers, split_id):
        for name, (pred, path, c, m, kernels) in outputs.items():
            correct = int((pred == answers).sum())
            row = dict(split=split_id, method=name, n=len(answers), correct=correct,
                       accuracy=correct/len(answers), mean_c=float(c.mean()) if np.isfinite(c).all() else "",
                       mean_payload_bits=m.mean(), mean_rbf_kernels=kernels.mean(),
                       peak_rbf_kernels=int(kernels.max()))
            for seq, n in sorted(Counter(path.tolist()).items()):
                routes.append(dict(split=split_id, method=name, path=seq or "-", n=n))
            (summaries if split_id == "original" else splits).append(row)

    accumulate(base, gold, "original")
    for i, (uid, answer) in enumerate(zip(ids[original == 3], gold, strict=True)):
        obs.append(dict(uid=uid, gold=int(answer), **{k: int(v[0][i]) for k, v in base.items()}))
    sizes = cfg["sizes"]
    scores = {name: [] for name in base}
    for seed in range(count):
        order = np.random.default_rng(seed).permutation(len(x))
        new = np.empty_like(original)
        new[order] = np.repeat(np.arange(4), sizes)
        outputs, answers = run_split(x, digits, new)
        accumulate(outputs, answers, seed)
        for name, row in outputs.items():
            scores[name].append(float((row[0] == answers).mean()))
    intervals = []
    for name, ref in COMPARISONS:
        d = np.array(scores[name]) - scores[ref]
        intervals.append(dict(method=name, reference=ref, n_splits=count,
                              mean_accuracy=np.mean(scores[name]), reference_accuracy=np.mean(scores[ref]),
                              mean_difference=d.mean(), wins=int((d > 0).sum()),
                              ties=int((d == 0).sum()), losses=int((d < 0).sum())))
    core.write(out / "digits-review-original.csv", summaries)
    core.write(out / "digits-review-items.csv", obs)
    core.write(out / "digits-review-paired.csv", [compare(base, gold, *pair) for pair in COMPARISONS])
    core.write(out / "digits-review-splits.csv", splits)
    core.write(out / "digits-review-stability.csv", intervals)
    core.write(out / "digits-review-paths.csv", routes)
    print(f"Replayed P0 and compared {len(base)} methods on the original test and {count} fixed reseeds")
    for row in summaries:
        print(row["method"], row["correct"], row["mean_c"], row["mean_payload_bits"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--frozen", type=Path, default=RESULTS / "p0" / "digits-frozen.json")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--splits", type=int, default=30)
    args = cli.parse_args()
    if args.splits < 1:
        cli.error("need at least one re-split")
    run(args.frozen, args.out, args.splits)
