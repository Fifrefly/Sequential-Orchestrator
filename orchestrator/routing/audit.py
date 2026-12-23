"""Verify saved traces against frozen actions, independent node accounting and public states."""
import csv
import json
from pathlib import Path

import numpy as np

from .learn import efficient_checkpoint, seeds_for
from .model import BASE_K, COMM, NODE, STOP0, TICKS, V, TaskBank
from .planner import Planner
from .replay import replay, sample_means
from .run import state_path
from .storage import read_json


def check_path(config, state):
    k = d = 0
    left = list(config.node_compute)
    last = None
    used = set()
    for call, value in state.history:
        node = NODE[call]
        if node in used or (call == V and last is None):
            raise RuntimeError("Illegal repeat or verification")
        used.add(node)
        if node in (1, 2):
            last = value
        left[node] -= BASE_K[call]
        k += round(TICKS*(BASE_K[call]+config.scheduling_compute))
        d += COMM[call]
    if (len(state.history) > config.horizon or min(left) < 0 or k > config.compute_ticks
            or d > config.communication or (k, d, last, tuple(left)) !=
            (state.spent_k, state.spent_m, state.latest, state.node_left)):
        raise RuntimeError("Resource or state mismatch")


def audit_frozen(root, job, graph, data, audit, codes, correct):
    planner = Planner(graph)
    bank = TaskBank(job.config, audit)
    for state in graph.states:
        check_path(job.config, state)
    seen = {}
    with np.load(root / data["frozen"], allow_pickle=False) as archive:
        if set(archive.files) != set(data["policy_records"]) or set(archive.files) != set(data["metrics"]):
            raise RuntimeError("Missing policy records")
        for name, row in data["policy_records"].items():
            policy = archive[name]
            if len(policy) != len(graph.states) or any(
                    a not in state.legal for a, state in zip(policy, graph.states)):
                raise RuntimeError(f"Illegal action in {job.identifier}/{name}")
            if not 0 <= row < len(codes):
                raise RuntimeError("Invalid trace index")
            c, ok = replay(graph, bank, policy)
            if not np.array_equal(c, codes[row]) or not np.array_equal(ok, correct[row]):
                raise RuntimeError(f"Frozen replay failed at {job.identifier}/{name}")
            if row not in seen:
                seen[row] = sample_means(graph, c, ok)
            for mode, metrics in (("sample", seen[row]), ("exact", planner.evaluate(policy))):
                record = data["metrics"][name][mode]
                if metrics["violations"] or metrics != record:
                    raise RuntimeError(f"Metric mismatch at {job.identifier}/{name}/{mode}")
        if job.experiment in ("E5", "E7"):
            for seed in seeds_for(job):
                log = read_json(state_path(root, job, f"train-{seed}.json"))
                cp = log["checkpoints"]
                best = max(range(len(cp)), key=lambda i: cp[i]["utility"])
                with np.load(state_path(root, job, f"train-{seed}.npz"), allow_pickle=False) as train:
                    snapshots = train["checkpoints"]
                    if (cp[best]["episodes"] != log["selected_checkpoint"] or
                            not np.array_equal(archive[f"q{seed}"], snapshots[best]) or
                            not np.array_equal(archive[f"q{seed}"], train["selected"])):
                        raise RuntimeError("Validation checkpoint mismatch")
                    if job.experiment == "E7" and job.axes["objective"] == "accuracy":
                        if not np.array_equal(archive[f"q{seed}_efficient"], snapshots[efficient_checkpoint(cp)]):
                            raise RuntimeError("Efficient checkpoint mismatch")


def check_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    def field(value):
        if value is None:
            return ""
        return json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value)
    with Path(path).open(encoding="utf8", newline="") as source:
        reader = csv.reader(source)
        if next(reader, []) != fields:
            raise RuntimeError(f"Bad header in {path}")
        for i, row in enumerate(rows, 2):
            if next(reader, None) != [field(row.get(k)) for k in fields]:
                raise RuntimeError(f"Incorrect summary {path} line {i}")
        if next(reader, None) is not None:
            raise RuntimeError(f"Extra rows in {path}")
