"""E9. Run the matched Double Q / DDQN experiment with traceable policies."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from time import perf_counter

import numpy as np

from orchestrator.selection.core import world, write, interval
from orchestrator.learning.ddqn import greedy, targets, update, weights
from orchestrator.learning.matched import sample_log
from . import CASES
from .theory import Oracle, PARTS

STAGES = ((192, 384, 576, 768), (1344, 2688, 4032, 5376))


@lru_cache(None)
def environment(case):
    p, q = CASES[case]
    return Oracle(world(q, p))


def train(task):
    case, seed = task
    model = environment(case)
    bank, x, mask = model.bank, model.x, model.legal
    valid = np.random.default_rng(401).choice(len(bank.y), 1000, p=bank.w)
    pool = np.random.default_rng(seed + 1000).choice(len(bank.y), 4000, p=bank.w)
    log = sample_log(
        bank, mask, model.next, pool, np.random.default_rng(seed + 2500), STAGES[-1][-1]
    )
    rng = np.random.default_rng(seed + 4500)
    w = weights(np.random.default_rng(seed + 73))
    target = [p.copy() for p in w]
    m, v = ([np.zeros_like(p) for p in w] for _ in range(2))
    q = np.zeros(mask.shape, dtype=np.float32)
    frozen = q.copy()
    rows, best = [], {}
    for stage in STAGES:
        best.clear()
        start = 1 if stage == STAGES[0] else STAGES[0][-1] + 1
        for t in range(start, stage[-1] + 1):
            idx = rng.integers(max(0, t - 128) * 64, t * 64, size=128)
            s, a, r, ns, end = log[:, idx]
            done = end.astype(bool)
            y = targets(w, target, x[ns], mask[ns], r, done)
            update(w, m, v, x[s], a, y, t)
            nxt = np.where(mask[ns], q[ns], -np.inf).argmax(1)
            tab_y = r + (~done) * frozen[ns, nxt]
            keys = s * 6 + a
            count = np.bincount(keys, minlength=q.size)
            delta = np.bincount(keys, weights=tab_y - q[s, a], minlength=q.size)
            q += (0.2 * delta / np.maximum(count, 1)).reshape(q.shape)
            if t % 50 == 0:
                target = [p.copy() for p in w]
                frozen = q.copy()
            if t not in stage:
                continue
            for method, policy in (
                ("DDQN", greedy(w, x, mask)),
                ("tabular-double-q", np.where(mask, q, -np.inf).argmax(1)),
            ):
                score = tuple(model.value(policy, valid).mean(0) * [1, -1, -1])
                if method not in best or score > best[method][0]:
                    best[method] = score, policy, t
        for method, (score, policy, step) in best.items():
            stats, _ = model.losses(policy)
            rows.append(
                dict(
                    case=case,
                    seed=seed,
                    method=method,
                    logged=stage[-1] * 64,
                    checkpoint=step * 64,
                    valid_accuracy=score[0],
                    first="DABC01"[policy[0]],
                    **stats,
                    policy="".join(map(str, policy)),
                )
            )
    return rows


def run(out, workers=1):
    tasks = [(case, seed) for case in CASES for seed in range(10)]
    start = perf_counter()
    rows = train(tasks[0])
    print(f"First paired seed {perf_counter()-start:.2f}s", flush=True)
    with ProcessPoolExecutor(max_workers=workers) if workers > 1 else nullcontext() as executor:
        dispatch = executor.map if executor else map
        for i, result in enumerate(dispatch(train, tasks[1:]), 2):
            rows.extend(result)
            if i % 5 == 0:
                print(f"{i}/{len(tasks)} paired seeds", flush=True)
    traces, summary = [], []
    for row in rows:
        policy = np.array(list(row["policy"]), int)
        _, nodes = environment(row["case"]).losses(policy)
        traces.extend(
            {**{k: row[k] for k in ("case", "seed", "method", "logged")}, **node}
            for node in nodes
        )
    for case in CASES:
        for steps in STAGES:
            for name in ("DDQN", "tabular-double-q"):
                group = [
                    r
                    for r in rows
                    if r["case"] == case
                    and r["method"] == name
                    and r["logged"] == steps[-1] * 64
                ]
                summary.append(
                    dict(
                        case=case,
                        logged=steps[-1] * 64,
                        method=name,
                        n=len(group),
                        start_D=sum(r["first"] == "D" for r in group),
                        sd=np.std([r["accuracy"] for r in group], ddof=1),
                        **{
                            k: np.mean([r[k] for r in group])
                            for k in (
                                "accuracy",
                                "compute",
                                "communication",
                                "optimum",
                                "loss",
                                *PARTS,
                            )
                        },
                    )
                )
    paired = []
    for case in CASES:
        for steps in STAGES:
            lookup = {
                (r["method"], r["seed"]): r
                for r in rows
                if r["case"] == case and r["logged"] == steps[-1] * 64
            }
            for field in ("accuracy", "compute", "communication", *PARTS):
                diff = np.array(
                    [
                        lookup["tabular-double-q", s][field] - lookup["DDQN", s][field]
                        for s in range(10)
                    ]
                )
                mean, low, high = interval(diff)
                paired.append(
                    dict(
                        case=case,
                        logged=steps[-1] * 64,
                        metric=field,
                        tabular_minus_ddqn=mean,
                        low=low,
                        high=high,
                    )
                )
    write(out / "paired.csv", paired)
    write(out / "attribution.csv", rows)
    write(out / "nodes.csv", traces)
    write(out / "losses.csv", summary)
