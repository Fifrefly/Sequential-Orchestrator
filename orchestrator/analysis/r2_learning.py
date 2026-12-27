"""Separate continuation and terminal targets on the original matched DDQN logs."""

import argparse
import csv
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np

from orchestrator import RESULTS
from orchestrator.learning.ddqn import predict, targets, update
from orchestrator.learning.matched import sample_log
from orchestrator.selection.core import interval, write
from . import CASES
from .attribution import STAGES, environment
from .p1_learning import init, oracle_successors

PROTOCOLS = {
    "ddqn48": ("sample", "sample"),
    "true-transition": ("true", "sample"),
    "true-terminal": ("sample", "true"),
    "empirical-terminal": ("sample", "empirical"),
    "empirical-both": ("empirical", "empirical"),
    "expected48": ("true", "true"),
}


class Observed:
    """Streaming sufficient statistics from received behavior transitions only."""

    def __init__(self, n):
        self.count = np.zeros((n, 6), dtype=np.int32)
        self.next = np.zeros((n, 6, n), dtype=np.int32)
        self.ones = np.zeros(n, dtype=np.int32)

    def add(self, log):
        s, a, r, nxt, ending = log
        done = ending.astype(bool)
        np.add.at(self.count, (s, a), 1)
        np.add.at(self.ones, s[done], np.where(a[done] == 5, r[done], 1 - r[done]))
        np.add.at(self.next, (s[~done], a[~done], nxt[~done]), 1)

    def terminal(self, s, a):
        n = self.count[s, 4:].sum(axis=1)
        if (n <= 0).any():
            raise ValueError("a replayed terminal pair must be in the observed prefix")
        p = self.ones[s] / n
        return np.where(a == 5, p, 1 - p)

    def continuation(self, s, a, values):
        n = self.count[s, a]
        if (n <= 0).any():
            raise ValueError("a replayed continuation must be in the observed prefix")
        return (self.next[s, a].astype(np.float32) @ values) / n


def full_target(w, target, model, samples, observed, oracle, protocol):
    s, a, r, nxt, end = samples
    done = end.astype(bool)
    trans, terminal = protocol
    x, legal = model.x, model.legal
    if trans == "sample":
        y = targets(w, target, x[nxt], legal[nxt], r, done)
    else:
        greedy = np.where(legal, predict(w, x), -np.inf).argmax(axis=1)
        tv = np.take_along_axis(predict(target, x), greedy[:, None], axis=1)[:, 0]
        if trans == "true":
            dest, probs = oracle
            y = (tv[dest[s, a]] * probs[s, a]).sum(axis=1)
        else:
            y = np.zeros(len(s), dtype=np.float32)
            y[~done] = observed.continuation(s[~done], a[~done], tv)
        y[done] = r[done]
    if terminal == "true":
        y[done] = model.q[s[done], a[done]]
    elif terminal == "empirical":
        y[done] = observed.terminal(s[done], a[done])
    return y


def train(case, seed):
    model = environment(case)
    bank, x, legal = model.bank, model.x, model.legal
    support = legal & (model.mass[:, None] > 0)
    valid = np.random.default_rng(401).choice(len(bank.y), 1000, p=bank.w)
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), 4000, p=bank.w)
    log = sample_log(bank, legal, model.next, pool, np.random.default_rng(seed + 2500),
                     STAGES[-1][-1])
    rng = np.random.default_rng(seed + 4500)
    learners = {name: init(seed, 48) for name in PROTOCOLS}
    oracle = oracle_successors(model)
    observed = Observed(len(x))
    updates = np.zeros_like(legal, dtype=np.int32)
    rows, candidates, coverage = [], [], []
    for stage in STAGES:
        best, snapshots = {}, {}
        start = 1 if stage == STAGES[0] else STAGES[0][-1] + 1
        for t in range(start, stage[-1] + 1):
            observed.add(log[:, (t - 1) * 64:t * 64])
            ix = rng.integers(max(0, t - 128) * 64, t * 64, size=128)
            train_batch = log[:, ix]
            s, a = train_batch[:2]
            np.add.at(updates, (s, a), 1)
            for name, (w, target, m, v) in learners.items():
                y = full_target(w, target, model, train_batch, observed, oracle, PROTOCOLS[name])
                update(w, m, v, x[s], a, y, t)
                if t % 50 == 0:
                    for dst, src in zip(target, w, strict=True):
                        dst[:] = src
            if t not in stage:
                continue
            assert observed.count.sum() == t * 64 and updates.sum() == t * 128
            assert np.all((updates == 0) | (observed.count > 0))
            assert not np.any(updates[~support])
            snapshots[t] = (observed.count[support].tolist(), updates[support].tolist())
            for name, (w, *_) in learners.items():
                policy = np.where(legal, predict(w, x), -np.inf).argmax(axis=1)
                v = tuple(model.value(policy, valid).mean(0) * [1, -1, -1])
                row = dict(case=case, seed=seed, logged=stage[-1] * 64, method=name,
                           checkpoint=t * 64, valid_accuracy=v[0],
                           valid_compute=-v[1], valid_communication=-v[2],
                           policy="".join(map(str, policy)))
                candidates.append(row)
                if name not in best or v > best[name][0]:
                    best[name] = v, policy, t, row
        for name, (_, policy, t, row) in best.items():
            stats, _ = model.losses(policy)
            behavior, gradient = snapshots[t]
            total = len(gradient)
            row["selected"] = True
            rows.append(dict(**row, **stats, updated_pairs=int(np.count_nonzero(gradient)),
                             logged_pairs=int(np.count_nonzero(behavior)), reachable_pairs=total,
                             update_min=min(gradient), update_median=float(np.median(gradient))))
        for t, (b, g) in snapshots.items():
            coverage.append(dict(case=case, seed=seed, checkpoint=t * 64,
                                 log_counts=b, update_counts=g))
    for row in candidates:
        row.setdefault("selected", False)
    return rows, candidates, coverage


def run(out, cases, seeds, workers):
    tasks = [(case, seed) for case in cases for seed in range(seeds)]
    start = perf_counter()
    rows, candidates, coverage = train(*tasks[0])
    print(f"First matched seed: {perf_counter()-start:.2f}s", flush=True)
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
        results = executor.map(train, *zip(*tasks[1:])) if executor and len(tasks) > 1 else (
            train(*task) for task in tasks[1:])
        for i, (r, c, v) in enumerate(results, 2):
            rows.extend(r)
            candidates.extend(c)
            coverage.extend(v)
            if i % 5 == 0:
                print(f"{i}/{len(tasks)} matched seeds", flush=True)
    summary, pairs = [], []
    for case in cases:
        for stage in STAGES:
            logged = stage[-1] * 64
            vectors = {}
            for name in PROTOCOLS:
                group = [r for r in rows if (r["case"], r["logged"], r["method"]) ==
                         (case, logged, name)]
                vectors[name] = np.array([r["accuracy"] for r in group])
                summary.append(dict(case=case, logged=logged, method=name, n=len(group),
                                    accuracy=vectors[name].mean(),
                                    optimum=group[0]["optimum"],
                                    optimal_seeds=sum(abs(r["loss"]) < 1e-12 for r in group),
                                    mean_updated_pairs=np.mean([r["updated_pairs"] for r in group])))
            comparisons = {f"{name}-ddqn48": value - vectors["ddqn48"]
                           for name, value in vectors.items() if name != "ddqn48"}
            comparisons["true-terminal-true-transition"] = vectors["true-terminal"] - vectors["true-transition"]
            comparisons["true-factorial-interaction"] = (
                vectors["expected48"] + vectors["ddqn48"] - vectors["true-terminal"]
                - vectors["true-transition"])
            for name, delta in comparisons.items():
                m, lo, hi = interval(delta)
                pairs.append(dict(case=case, logged=logged, n=len(delta), contrast=name,
                                  delta=m, lo=lo, hi=hi, wins=int((delta > 1e-12).sum()),
                                  ties=int((np.abs(delta) <= 1e-12).sum()),
                                  losses=int((delta < -1e-12).sum())))
    write(out / "reward-seeds.csv", rows)
    write(out / "reward-checkpoints.csv", candidates)
    write(out / "reward-summary.csv", summary)
    write(out / "reward-paired.csv", pairs)
    layouts = {}
    for case in cases:
        model = environment(case)
        layouts[case] = [(int(s), int(a)) for s, a in
                         zip(*np.nonzero(model.legal & (model.mass[:, None] > 0)), strict=True)]
    serialized = json.dumps(dict(layouts=layouts, snapshots=coverage), separators=(",", ":"))
    (out / "reward-coverage.json.gz").write_bytes(gzip.compress(serialized.encode(), mtime=0))


def verify(out, baseline):
    def load(path):
        with path.open(newline="") as f:
            return list(csv.DictReader(f))

    rows = load(out / "reward-seeds.csv")
    checkpoints = load(out / "reward-checkpoints.csv")
    frozen = {(r["case"], r["seed"], r["logged"], r["method"]): r for r in load(baseline)}

    key = lambda r: tuple(r[k] for k in ("case", "seed", "logged", "method"))
    selected = {}
    models = {}
    for r in checkpoints:
        if r["case"] not in models:
            model = environment(r["case"])
            valid = np.random.default_rng(401).choice(len(model.bank.y), 1000, p=model.bank.w)
            models[r["case"]] = model, valid
        model, valid = models[r["case"]]
        policy = np.fromiter(map(int, r["policy"]), dtype=int)
        assert len(policy) == len(model.legal)
        assert model.legal[np.arange(len(policy)), policy].all()
        for field, value in zip(("valid_accuracy", "valid_compute", "valid_communication"),
                                model.value(policy, valid).mean(0), strict=True):
            assert abs(float(r[field]) - value) < 1e-12
        selected.setdefault(key(r), []).append(r)
    assert len(rows) == len(selected) == len({key(r) for r in rows})
    archive = json.loads(gzip.decompress((out / "reward-coverage.json.gz").read_bytes()))
    counts = {(v["case"], v["seed"], v["checkpoint"]): v for v in archive["snapshots"]}
    assert len(counts) == len(archive["snapshots"])
    assert set(counts) == {(r["case"], int(r["seed"]), int(r["checkpoint"])) for r in checkpoints}
    for case, (model, _) in models.items():
        assert archive["layouts"][case] == np.argwhere(model.legal & (model.mass[:, None] > 0)).tolist()
    for (case, _, checkpoint), v in counts.items():
        b, g = v["log_counts"], v["update_counts"]
        assert len(b) == len(g) == len(archive["layouts"][case])
        assert sum(b) == checkpoint and sum(g) == 2 * checkpoint
        assert all(bi >= 0 and gi >= 0 and (not gi or bi) for bi, gi in zip(b, g, strict=True))
    for r in rows:
        model, _ = models[r["case"]]
        ref = selected[key(r)]
        choice = max(ref, key=lambda x: (float(x["valid_accuracy"]), -float(x["valid_compute"]),
                                         -float(x["valid_communication"])))
        stage = next(stage for stage in STAGES if int(r["logged"]) == 64 * stage[-1])
        assert sorted(int(x["checkpoint"]) for x in ref) == [t * 64 for t in stage]
        assert sum(x["selected"] == "True" for x in ref) == 1
        assert choice["selected"] == "True" and choice["policy"] == r["policy"]
        assert choice["checkpoint"] == r["checkpoint"]
        policy = np.fromiter(map(int, r["policy"]), dtype=int)
        stats, _ = model.losses(policy)
        assert all(abs(float(r[k]) - v) < 1e-12 for k, v in stats.items())
        v = counts[r["case"], int(r["seed"]), int(r["checkpoint"])]
        assert len(v["update_counts"]) == int(r["reachable_pairs"])
        assert np.count_nonzero(v["update_counts"]) == int(r["updated_pairs"])
        assert np.count_nonzero(v["log_counts"]) == int(r["logged_pairs"])
        if r["method"] in ("ddqn48", "expected48"):
            old = frozen[key(r)]
            assert old["checkpoint"] == r["checkpoint"]
            assert all(abs(float(old[k]) - stats[k]) < 1e-12 for k in ("accuracy", "compute", "communication"))
    print(f"Replayed {len(rows)} selected policies; checked {len(checkpoints)} checkpoints and original controls")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cases", nargs="+", choices=tuple(CASES), default=list(CASES))
    cli.add_argument("--seeds", type=int, default=10)
    cli.add_argument("--workers", type=int, default=3)
    cli.add_argument("--verify-only", action="store_true")
    args = cli.parse_args()
    if min(args.seeds, args.workers) < 1:
        cli.error("need positive seeds and workers")
    if not args.verify_only:
        run(args.out, args.cases, args.seeds, args.workers)
    verify(args.out, RESULTS / "p1" / "learning-seeds.csv")
