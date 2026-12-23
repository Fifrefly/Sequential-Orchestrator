"""E12: Can paid first replies predict which fixed two-expert route will win?"""

import csv
import gzip
import io
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sklearn.tree import DecisionTreeRegressor

from orchestrator.selection.core import interval, write
from orchestrator.benchmarks.llm_evaluation import bundle
from orchestrator.benchmarks.terminal import Data, ridge
from . import CACHE
from .theory import gain, local_value

ROLES = "ABC"
MODELS = ("mean", "ridge", "tree")
CUTS = (0.0, 0.04, -0.04, 0.10, -0.10, 1.0, -2.0)  # scores clipped to [-1,1]
COST = {"llm": np.array([5, 8, 4]), "review": np.array([2, 2, 2])}


@dataclass
class Batch:
    kind: str
    uid: list
    group: np.ndarray
    answers: np.ndarray
    meta: np.ndarray
    sizes: np.ndarray
    gold: np.ndarray

    def prior(self):
        return np.eye(3 if self.kind == "review" else 2)[self.group]

    def route(self, first, level):
        """Restricted views for the router. Later expert replies are never accessed."""
        prior = self.prior()
        if level == 0:
            return prior
        answers = self.answers[:, first]
        meta = self.meta[:, first]
        if self.kind == "review":
            fields = [answers.astype(float)]
        else:
            # Fixed answer bins avoid fitting a vocabulary on held-out questions.
            labels = [answers == x for x in "ABCDE12345"]
            nums = [str(a) if a is not None else "" for a in answers]
            fields = [
                meta[:, 0],
                *labels,
                [s.startswith("-") for s in nums],
                ["." in s for s in nums],
                [min(len(s), 8) / 8 for s in nums],
            ]
        if level >= 2:
            fields.append(meta[:, 1])
            if self.kind == "llm":
                fields.append(meta[:, 2])
        if level == 3:
            if self.kind != "llm":
                raise ValueError("reviews have no explanation fields")
            fields.extend(meta[:, 3:].T)
        return np.column_stack([prior, *fields])

    def terminal(self, j, k):
        """Same rich second-stage evidence for all F0..F3 comparisons."""
        a, b = self.meta[:, j], self.meta[:, k]
        return np.column_stack(
            [self.prior(), a, b, a * b, self.answers[:, j] == self.answers[:, k]]
        )

    def resources(self, first, second):
        costs = COST[self.kind]
        c = 1 + costs[first] + costs[second]
        m = (2 if self.kind == "review" else 1) + self.sizes[:, first] + self.sizes[:, second]
        return c, m


def reviews():
    with (CACHE / "reviews/joint.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    result = {}
    for split in ("route", "valid", "test", "ood"):
        r = [x for x in rows if x["split"] == split]
        raw = np.array([[int(x[j]) for j in ROLES] for x in r])
        ans = raw % 2
        result[split] = Batch(
            "review",
            [x["item"] for x in r],
            np.array([int(x["D"]) for x in r]),
            ans,
            np.stack([ans, raw // 2], axis=2),
            np.full_like(raw, 2),
            np.array([int(x["y"]) for x in r]),
        )
    return result


def llm(bundle_data, task, threshold):
    items, gold, blind, _ = bundle_data
    dataset = Data(items[task], gold, blind, threshold)
    return Batch(
        "llm",
        [item["uid"] for item in items[task]],
        dataset.prior[:, 1].astype(int),
        dataset.answers,
        dataset.inputs,
        dataset.sizes[:, :, 1],
        dataset.gold,
    )


def terminal_fit(train, ids):
    """Pair-specific correctness regressions. With two invalid answers return invalid."""
    return {
        (j, k): ridge(train.terminal(j, k)[ids], (train.answers[ids, j] == train.gold[ids]))
        for j in range(3)
        for k in range(3)
        if j != k
    }


def terminal_answers(batch, coefs):
    out = {}
    for j, k in combinations(range(3), 2):
        a, b = batch.answers[:, j], batch.answers[:, k]
        diff = batch.terminal(j, k) @ coefs[j, k] - batch.terminal(k, j) @ coefs[k, j]
        valid_a = np.array([x is not None for x in a])
        valid_b = np.array([x is not None for x in b])
        out[j, k] = out[k, j] = np.where(valid_a & (~valid_b | (diff >= 0)), a, b)
    return out


def cross_fit(train):
    """No example supplies its own terminal fitting target."""
    n = len(train.uid)
    order = np.argsort(train.uid)
    fold = np.empty(n, int)
    fold[order] = np.arange(n) % 4
    out = {}
    for i in range(4):
        fit = terminal_fit(train, fold != i)
        for key, pred in terminal_answers(train, fit).items():
            out.setdefault(key, np.empty(n, bool))[fold == i] = (
                pred[fold == i] == train.gold[fold == i]
            )
    return out


def candidates(kind, first):
    # Left is the costlier candidate, right is the tie default.
    return sorted((a for a in range(3) if a != first), key=lambda j: (-COST[kind][j], j))


def fit_score(name, x, y):
    if name == "mean":
        sums = {}
        for row, value in zip(x, y):
            sums.setdefault(tuple(row), []).append(value)
        prior = float(y.mean())
        means = {k: (sum(values) + 5 * prior) / (len(values) + 5) for k, values in sums.items()}
        return lambda z: np.array([means.get(tuple(r), prior) for r in z])
    if name == "ridge":
        b = ridge(np.column_stack([np.ones(len(x)), x]), y)
        return lambda z: np.clip(b[0] + z @ b[1:], -1, 1)
    tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=8, random_state=252)
    return tree.fit(x, y).predict


def freeze(train, valid, source):
    """Fit terminal and all route predictors using only training and validation data."""
    oof = cross_fit(train)
    coefs = terminal_fit(train, np.arange(len(train.uid)))
    val = terminal_answers(valid, coefs)
    frozen, candidates_log = {}, []
    for first in range(3):
        left, right = candidates(train.kind, first)
        y = oof[first, left].astype(int) - oof[first, right]
        u = val[first, left] == valid.gold
        v = val[first, right] == valid.gold
        for f in range(3 if train.kind == "review" else 4):
            x, vx = train.route(first, f), valid.route(first, f)
            best = None
            for name in MODELS:
                estimator = fit_score(name, x, y)
                score = estimator(vx)
                mse = np.mean((score - (u.astype(int) - v)) ** 2)
                for cut in CUTS:
                    choose = score > cut
                    value = np.where(choose, u, v).sum()
                    cost = np.where(
                        choose, COST[train.kind][left], COST[train.kind][right]
                    ).sum()
                    rank = (value, -cost, -mse, -abs(cut))
                    row = dict(
                        source=source,
                        first=ROLES[first],
                        features=f,
                        model=name,
                        threshold=cut,
                        correct=value,
                        n=len(vx),
                        mse=mse,
                        selected=0,
                    )
                    candidates_log.append(row)
                    if best is None or rank > best[0]:
                        best = rank, estimator, row
            _, estimator, row = best
            row["selected"] = 1
            frozen[first, f] = estimator, row["model"], row["threshold"]
    return coefs, frozen, candidates_log


def evaluate(batch, fitted, task, source):
    coefs, rules, _ = fitted
    pair = terminal_answers(batch, coefs)
    rows, items, conditions = [], [], []
    for (first, f), (predict, name, cut) in sorted(rules.items()):
        left, right = candidates(batch.kind, first)
        a = batch.answers[:, first] == batch.gold
        u = pair[first, left] == batch.gold
        v = pair[first, right] == batch.gold
        d = u.astype(int) - v
        score = predict(batch.route(first, f))
        choice = score > cut
        if f == 0:
            locked = choice
        route = np.where(choice, u, v)
        base = np.where(locked, u, v)
        delta = route.astype(int) - base
        change = choice.astype(int) - locked
        pred = score * change
        c1, m1 = batch.resources(first, left)
        c2, m2 = batch.resources(first, right)
        cap = (5, 6) if batch.kind == "review" else (15, 192)
        if max(c1, c2) > cap[0] or max(m1.max(), m2.max()) > cap[1]:
            raise ValueError("expected both branches to fit every item")
        fixes, harms, net = gain(base, route)
        mean, low, high = interval(delta)
        np.testing.assert_allclose(net, mean, atol=1e-12)
        info = dict(task=task, first=ROLES[first], features=f)
        # Preserve call frequencies within diagnosis groups while breaking the
        # alignment between the choice and the item. Exact permutation expectation.
        placebo = np.zeros(len(a))
        crossing = 0
        cells = []
        for group in np.unique(batch.group):
            ix = batch.group == group
            placebo[ix] = v[ix] + choice[ix].mean() * d[ix]
            if score[ix].min() < 0 < score[ix].max():
                crossing += int(ix.sum())
            for pick in (True, False):
                ids = ix & (choice == pick)
                if not ids.any():
                    continue
                r1, e1, g1 = gain(a[ids], u[ids])
                r2, e2, g2 = gain(a[ids], v[ids])
                cells.append((group, ids.sum(), g1, g2))
                conditions.append(
                    dict(
                        **info,
                        diagnosis=group,
                        pick=ROLES[left if pick else right],
                        n=ids.sum(),
                        left_fix=r1,
                        left_harm=e1,
                        left_gain=g1,
                        right_fix=r2,
                        right_harm=e2,
                        right_gain=g2,
                        actual_d=d[ids].mean(),
                        predicted_d=score[ids].mean()
                    )
                )
        z, mass, g1, g2 = np.asarray(cells).T
        # Descriptive upper bound for decisions restricted to these finite cells.
        hindsight = local_value(np.column_stack([g1, g2]), mass, z)
        rows.append(
            dict(
                **info,
                source=source,
                left=ROLES[left],
                right=ROLES[right],
                model=name,
                threshold=cut,
                n=len(a),
                eligible=len(a),
                left_only=sum(d == 1),
                right_only=sum(d == -1),
                both_correct=sum(u & v),
                either=sum(u | v),
                crossing_n=crossing,
                positive=sum(score > 0),
                negative=sum(score < 0),
                mse=np.mean((score - d) ** 2),
                mae=np.mean(abs(score - d)),
                switches=sum(choice != locked),
                wins=sum(delta == 1),
                losses=sum(delta == -1),
                fix_rate=fixes,
                harm_rate=harms,
                predicted_delta=pred.mean(),
                delta=mean,
                low=low,
                high=high,
                first_acc=a.mean(),
                locked=base.mean(),
                accuracy=route.mean(),
                permutation_gain=route.mean() - placebo.mean(),
                posthoc_local=hindsight["feedback_value"],
                compute=np.where(choice, c1, c2).mean(),
                communication=np.where(choice, m1, m2).mean(),
                locked_compute=np.where(locked, c1, c2).mean(),
                locked_communication=np.where(locked, m1, m2).mean()
            )
        )
        for i, uid in enumerate(batch.uid):
            items.append(
                dict(
                    **info,
                    uid=uid,
                    group=batch.group[i],
                    first_correct=int(a[i]),
                    left_correct=int(u[i]),
                    right_correct=int(v[i]),
                    score=score[i],
                    locked=int(locked[i]),
                    choose_left=int(choice[i]),
                    delta=delta[i],
                    compute=c1 if choice[i] else c2,
                    communication=m1[i] if choice[i] else m2[i]
                )
            )
    return rows, items, conditions


def run(out):
    metrics, items, groups, trials = [], [], [], []

    def experiment(source, train, valid, tests):
        fitted = freeze(train, valid, source)
        trials.extend(fitted[2])
        for task, data in tests.items():
            if set(data.uid) & (set(train.uid) | set(valid.uid)):
                raise ValueError("train/test overlap")
            row, detail, cond = evaluate(data, fitted, task, source)
            metrics.extend(row)
            items.extend(detail)
            groups.extend(cond)

    r = reviews()
    experiment("reviews", r["route"], r["valid"], {"reviews": r["test"], "kitchen": r["ood"]})
    root = CACHE / "llm-formal-bf16"
    tr, val, test = (bundle(root, phase) for phase in ("train", "dev", "test"))
    for source in ("ARC-Challenge", "gsm8k"):
        length = np.median([len(i["stem"].split()) for i in tr[0][source]])
        tasks = ("ARC-Challenge", "ARC-Easy") if source == "ARC-Challenge" else ("gsm8k",)
        experiment(
            source,
            llm(tr, source, length),
            llm(val, source, length),
            {task: llm(test, task, length) for task in tasks},
        )
    write(out / "feedback.csv", metrics)
    write(out / "groups.csv", groups)
    write(out / "validation.csv", trials)
    with gzip.GzipFile(filename=str(out / "items.csv.gz"), mode="wb", mtime=0) as buf:
        with io.TextIOWrapper(buf, encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(items[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
