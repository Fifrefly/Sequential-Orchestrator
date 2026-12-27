"""Exact inverse mean resource frontiers for deterministic local fixed-length encoders."""

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import combinations
from math import lcm
from pathlib import Path
from time import perf_counter

from orchestrator.selection.core import Budget, fit, world, write
from .p0_communication import ANSWER, DECISION, FULL, SIGNAL, Exact, joint, partitions
from .r2_fixed_encoding import replay_exact

TARGETS = tuple(map(F, ("0.8635", "0.90", "0.92", "0.94")))
NAMED = dict(answer=ANSWER, signal=SIGNAL, decision=DECISION, lossless=FULL)
ACCURACY = (1, 0, 0)
COST = ((0, -1, 0), (0, 0, -1))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def label(encoder):
    return "".join(map(str, encoder))


class Oracle:
    def __init__(self, encoder, level, hard_m):
        self.encoder, self.level = encoder, level
        self.raw = joint(encoder)
        self.budget = Budget(5, hard_m, 3, ((1, 1), (2, max(encoder).bit_length()),
                                           (2, 1), (2, 1)))
        self.den = lcm(*(w.denominator for w in self.raw.values()))
        rows = tuple((row, int(w * self.den)) for row, w in self.raw.items())
        states = []

        def add(items, seq):
            mass = sum(w for _, w in items)
            yes = sum(w for row, w in items if row[0])
            moves = {}
            for action in self.budget.legal(seq):
                groups = {}
                for row, w in items:
                    groups.setdefault(row[action + 1], []).append((row, w))
                moves[action] = tuple((v, add(g, (*seq, action)))
                                      for v, g in sorted(groups.items()))
            states.append((mass, max(yes, mass - yes), int(yes > mass - yes), moves))
            return len(states) - 1

        @cache
        def plans(seq):
            return ((), *((a, *tail) for a in self.budget.legal(seq)
                          for tail in plans((*seq, a))))

        self.root = add(rows, ())
        self.states, self.plans = states, plans
        self.solve = cache(self._solve)

    def _solve(self, *objectives):
        objectives = (*objectives, *COST, ACCURACY)
        # Integral mass and priorities make tied policy faces exact.
        vectors = []
        for objective in objectives:
            scale = lcm(*(F(v).denominator for v in objective))
            vectors.append(tuple(int(v * scale) for v in objective))

        @cache
        def visit(idx, seq, lock):
            mass, correct, pred, moves = self.states[idx]
            if self.level == 2 and lock is None:
                candidates = self.plans(seq)
                if not seq:
                    candidates = tuple(p for p in candidates if not p or p[0] != 0) + ((0,),)
                return max((visit(idx, seq, p) for p in candidates),
                           key=lambda pair: pair[0])
            stats = (correct, 0, 0)
            key = tuple(r * correct for r, _, _ in vectors)
            tree = dict(predict=pred)
            for action in moves if lock is None else lock[:1]:
                next_lock = None if lock is None or (not seq and action == 0) else lock[1:]
                children = [(v, visit(child, (*seq, action), next_lock)[1])
                            for v, child in moves[action]]
                k, d = self.budget.costs[action]
                a, c, m = map(sum, zip(*(result[0] for _, result in children)))
                col = (a, c + mass * k, m + mass * d)
                score = tuple(dot(col, vec) for vec in vectors)
                if score > key:
                    stats, key = col, score
                    tree = dict(call=action, observed={v: sub[1] for v, sub in children})
            return key, (stats, tree)

        stats, tree = visit(self.root, (), None)[1]
        return Column(tuple(F(x, self.den) for x in stats), tree)


@dataclass
class Column:
    stats: tuple
    tree: dict


@dataclass
class Point:
    stats: tuple
    mixture: tuple


def interpolate(target, lo, hi):
    w = (target - lo.stats[0]) / (hi.stats[0] - lo.stats[0])
    assert 0 <= w <= 1
    return Point(tuple((1 - w) * a + w * b for a, b in zip(lo.stats, hi.stats)),
                 tuple((weight, col) for weight, col in ((1 - w, lo), (w, hi)) if weight))


def target_support(oracle, target, pc, pm, face=None):
    """Minimize a weighted mean cost at target; optionally restrict to an exposed face."""
    prior = () if face is None else (face,)
    high = oracle.solve(*prior, ACCURACY, (0, -pc, -pm))
    low = oracle.solve(*prior, (-1, 0, 0), (0, -pc, -pm))
    if face is not None:
        for col in (low, high):
            if col.stats[0] == target:
                return Point(col.stats, ((F(1), col),)), None
    assert low.stats[0] <= target <= high.stats[0] and low.stats[0] < high.stats[0]
    while True:
        diff = tuple(b - a for a, b in zip(low.stats, high.stats))
        alpha = (pc * diff[1] + pm * diff[2]) / diff[0]
        normal = (alpha, -pc, -pm)
        priced = oracle.solve(*prior, normal)
        score = dot(priced.stats, normal)
        baseline = dot(low.stats, normal)
        assert score >= baseline
        if score == baseline:
            if face is None:
                assert alpha >= 0
            point = interpolate(target, low, high)
            assert dot(point.stats, normal) == score
            return point, (normal, score)
        if priced.stats[0] < target:
            low = priced
        else:
            high = priced


def frontier(oracle, target):
    """Return every vertex from min communication to min compute, plus support lines."""
    _, m_bound = target_support(oracle, target, 0, 1)
    _, c_bound = target_support(oracle, target, 1, 0)
    left, _ = target_support(oracle, target, 1, 0, m_bound[0])
    right, _ = target_support(oracle, target, 0, 1, c_bound[0])

    def curve(lo, hi):
        _, c1, m1 = lo.stats
        _, c2, m2 = hi.stats
        if (c1, m1) == (c2, m2):
            return [lo], []
        assert c1 > c2 and m1 < m2
        point, bound = target_support(oracle, target, m2 - m1, c1 - c2)
        score = dot(lo.stats, bound[0])
        assert score == dot(hi.stats, bound[0]) <= bound[1]
        if score == bound[1]:
            return [lo, hi], [bound]
        assert c2 < point.stats[1] < c1 and m1 < point.stats[2] < m2
        lpoints, lbounds = curve(lo, point)
        rpoints, rbounds = curve(point, hi)
        return lpoints[:-1] + rpoints, lbounds + rbounds

    points, edges = curve(left, right)
    return points, edges, (m_bound, c_bound)


def capped_accuracy(oracle, axis, cap):
    """Maximize accuracy under one mean cap, with the other resource only hard capped."""
    best = oracle.solve(ACCURACY, COST[axis - 1])
    if best.stats[axis] <= cap:
        return Point(best.stats, ((F(1), best),)), (ACCURACY, best.stats[0])
    lo, hi = oracle.solve(COST[axis - 1], ACCURACY), best
    while True:
        slope = (hi.stats[0] - lo.stats[0]) / (hi.stats[axis] - lo.stats[axis])
        normal = [F(1), F(0), F(0)]
        normal[axis] = -slope
        normal = tuple(normal)
        col = oracle.solve(normal)
        upper = dot(col.stats, normal)
        assert slope >= 0 and upper >= dot(lo.stats, normal)
        if upper == dot(lo.stats, normal):
            w = (cap - lo.stats[axis]) / (hi.stats[axis] - lo.stats[axis])
            assert 0 <= w <= 1
            point = Point(tuple((1 - w) * a + w * b for a, b in zip(lo.stats, hi.stats)),
                          tuple((weight, p) for weight, p in ((1 - w, lo), (w, hi)) if weight))
            assert point.stats[axis] == cap and point.stats[0] == upper + slope * cap
            return point, (normal, upper)
        if col.stats[axis] < cap:
            lo = col
        else:
            hi = col


def evaluate(points, axis, cap):
    """Evaluate a certified fixed-encoder frontier using its exact vertices."""
    other = 3 - axis
    ordered = points if axis == 1 else points[::-1]
    if cap < ordered[0].stats[other]:
        return None
    for lo, hi in zip(ordered, ordered[1:]):
        a, b = lo.stats[other], hi.stats[other]
        if cap <= b:
            w = (cap - a) / (b - a)
            return (1 - w) * lo.stats[axis] + w * hi.stats[axis]
    return ordered[-1].stats[axis]


def pack_point(oracle, point):
    assert sum(w for w, _ in point.mixture) == 1
    assert tuple(sum(w * col.stats[j] for w, col in point.mixture) for j in range(3)) == point.stats
    terms = []
    for w, col in point.mixture:
        assert w > 0 and replay_exact(col.tree, oracle.raw, oracle.budget) == col.stats
        terms.append(dict(weight=str(w), stats=list(map(str, col.stats)), tree=col.tree))
    return dict(stats=list(map(str, point.stats)), mixture=terms)


def pack_bound(oracle, bound):
    normal, score = bound
    assert normal[0] >= 0 and max(normal[1:]) <= 0
    assert dot(oracle.solve(normal).stats, normal) == score
    return dict(normal=list(map(str, normal)), upper=str(score))


def segments(points, axis, hard_m):
    other = 3 - axis
    ordered = points if axis == 1 else points[::-1]
    coords = [(p.stats[other], p.stats[axis]) for p in ordered]
    coords.append((F(hard_m if axis == 1 else 5), coords[-1][1]))
    for (a, x), (b, y) in zip(coords, coords[1:]):
        if a != b:
            slope = (y - x) / (b - a)
            yield a, b, slope, x - slope * a


def envelope(fronts, axis, hard_m):
    """Take a pointwise minimum without mixing trees across different encoders."""
    lines = [(key, *s) for key, points in fronts.items() for s in segments(points, axis, hard_m)]
    knots = {p.stats[3 - axis] for points in fronts.values() for p in points}
    knots.add(F(hard_m if axis == 1 else 5))
    for (_, a, b, slope, k), (_, c, d, t, h) in combinations(lines, 2):
        if slope != t and max(a, c) < (x := (h - k) / (slope - t)) < min(b, d):
            knots.add(x)
    knots = sorted(knots)
    pieces, values = [], []
    for x in knots:
        feasible = [(v, key) for key, points in fronts.items()
                    if (v := evaluate(points, axis, x)) is not None]
        if feasible:
            v, key = min(feasible)
            values.append(dict(cap=str(x), minimum=str(v), encoder=key))
    for a, b in zip(knots, knots[1:]):
        mid = (a + b) / 2
        active = [(s * mid + k, key, s, k) for key, c, d, s, k in lines if c < mid < d]
        if active:
            _, key, slope, intercept = min(active)
            pieces.append(dict(open_lo=str(a), open_hi=str(b), encoder=key,
                               slope=str(slope), intercept=str(intercept)))
    return dict(open_segments=pieces, knot_values=values)


def crosscheck(oracle):
    bank = world(.95, .65)
    bank.msg[:, 1] = [oracle.encoder[v] for v in bank.msg[:, 1]]
    for pc, pm in ((F(0), F(0)), (F(33, 350), F(0)), (F(0), F(77, 800))):
        normal = (1, -pc, -pm)
        observed = fit(bank, oracle.budget, oracle.level, (float(pc), float(pm))).stats
        assert abs(float(dot(oracle.solve(normal).stats, normal)) - dot(observed, normal)) < 1e-10
        if oracle.level == 3:
            assert dot(Exact(oracle.raw, oracle.budget).solve(1, pc, pm), normal) == dot(
                oracle.solve(normal).stats, normal)


def run(out, *, named_only=False, hard_m=5):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    encoders = tuple(dict.fromkeys(NAMED.values())) if named_only else tuple(partitions(6, 6))
    if not named_only:
        assert len(encoders) == 203
    rows, certs, curves, comparison, ceiling_bounds = [], {}, {}, {}, {}
    for level in (2, 3):
        for enc in encoders:
            oracle = Oracle(enc, level, hard_m)
            key = label(enc)
            names = ",".join(name for name, mapping in NAMED.items() if enc == mapping)
            if names:
                crosscheck(oracle)
            ceiling = oracle.solve(ACCURACY)
            ceiling_bounds[f"S{level}/{key}"] = str(ceiling.stats[0])
            if level == 3:
                for axis, cap in ((1, F(4)), (2, F(1)), (2, F(4))):
                    if cap == 4 and axis == 2 and enc != FULL:
                        continue
                    point, bound = capped_accuracy(oracle, axis, cap)
                    comparison[f"{key}/{axis}/{cap}"] = dict(
                        point=pack_point(oracle, point), support=pack_bound(oracle, bound))
            for target in TARGETS:
                row = dict(level=level, target=target, encoder=key, name=names,
                           A_bits=max(enc).bit_length(), hard_accuracy=ceiling.stats[0],
                           status="infeasible", vertices=0, min_compute="", min_communication="",
                           min_compute_at_m4="", min_communication_at_c4="")
                rows.append(row)
                if ceiling.stats[0] < target:
                    continue
                points, edges, endpoints = frontier(oracle, target)
                curves.setdefault((level, target), {})[key] = points
                row.update(status="optimal", vertices=len(points), min_compute=points[-1].stats[1],
                           min_communication=points[0].stats[2],
                           min_compute_at_m4=evaluate(points, 1, F(4)),
                           min_communication_at_c4=evaluate(points, 2, F(4)))
                certs[f"S{level}/{target}/{key}"] = dict(
                    vertices=[pack_point(oracle, p) for p in points],
                    edge_support=[pack_bound(oracle, b) for b in edges],
                    minimum_communication_support=pack_bound(oracle, endpoints[0]),
                    minimum_compute_support=pack_bound(oracle, endpoints[1]))
    families = {"all_fixed" if not named_only else "named": set(map(label, encoders))}
    families.update({name: {label(e)} for name, e in NAMED.items()})
    if not named_only:
        families.update({f"best{width}": {label(e) for e in encoders if max(e).bit_length() <= width}
                         for width in (1, 2)})
    aggregate = {}
    for level in (2, 3):
        for target in TARGETS:
            for name, keys in families.items():
                fronts = {k: v for k, v in curves.get((level, target), {}).items() if k in keys}
                aggregate[f"S{level}/{target}/{name}"] = {
                    name: envelope(fronts, axis, hard_m)
                    for axis, name in ((1, "compute"), (2, "communication"))}
    write(out / "fixed-frontier.csv", rows)
    info = dict(hard_caps=[5, hard_m, 3], p="13/20", q="19/20",
                stats_order=["accuracy", "compute", "communication_bits"],
                scope="Encoder fixed across items; randomization only among trees for that encoder",
                encoders=len(encoders), targets=list(map(str, TARGETS)), certificates=certs,
                hard_accuracy_support=ceiling_bounds)
    for filename, payload in (("fixed-certificates.json", info), ("fixed-envelopes.json", aggregate),
                              ("fixed-forward-crosschecks.json", comparison)):
        (out / filename).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(rows)} rows, {len(certs)} feasible, {len(aggregate)} family fronts, "
          f"{perf_counter() - start:.2f}s")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--named-only", action="store_true")
    cli.add_argument("--hard-m", type=int, default=5, choices=(4, 5))
    args = cli.parse_args()
    run(args.out, named_only=args.named_only, hard_m=args.hard_m)
