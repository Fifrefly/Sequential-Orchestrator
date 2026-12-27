"""Certify S3 mean-budget frontiers with a fixed prefix code and realized bit charges."""

import argparse
import json
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import permutations
from pathlib import Path

from .b1_bit_frontiers import (
    ACCURACY, COST, Column, Oracle, Point, capped_accuracy, dot, frontier, pack_bound,
)
from .b1_prefix_pilot import codebook
from .p0_communication import DECISION, FULL, TARGET, joint
from .r2_fixed_encoding import replay_exact

HARD = (5, 5, 3)
MEAN_CAPS = (F(15, 4), F(4), F(17, 4))


def marginal(rows, symbols):
    return tuple(sum(w for row, w in rows.items() if row[2] == s) for s in range(symbols))


def huffman_lengths(probabilities, *, all_ties=False):
    """Return depth vectors; deterministic merges break mass ties by sorted leaf IDs."""
    n = len(probabilities)
    if n < 2 or min(probabilities) <= 0 or sum(probabilities) != 1:
        raise ValueError("expected positive normalized source probabilities")
    initial = tuple(sorted((p, (s,)) for s, p in enumerate(probabilities)))

    @cache
    def merge(nodes):
        if len(nodes) == 1:
            return frozenset({(0,) * n})
        results = set()
        for i, (mass, left) in enumerate(nodes):
            if i and (not all_ties or mass != nodes[0][0]):
                break
            rest = nodes[:i] + nodes[i+1:]
            for j, (other, right) in enumerate(rest):
                if j and (not all_ties or other != rest[0][0]):
                    break
                leaves = tuple(sorted(left + right))
                nxt = tuple(sorted(rest[:j] + rest[j+1:] + ((mass + other, leaves),)))
                results.update(tuple(d + (s in leaves) for s, d in enumerate(depths))
                               for depths in merge(nxt))
        return frozenset(results)

    return sorted(merge(initial))


class PrefixOracle:
    def __init__(self, mapping, words):
        if len(words) != max(mapping) + 1 or any(not w or set(w) - {"0", "1"} for w in words):
            raise ValueError("expected one nonempty binary word per symbol")
        if any(w.startswith(v) for i, w in enumerate(words) for j, v in enumerate(words) if i != j):
            raise ValueError("codebook is not prefix-free")
        self.raw, self.words = joint(mapping), tuple(words)
        self.lengths = tuple(map(len, words))
        self.solve = cache(self._solve)

    def _solve(self, *objectives):
        priorities = (*objectives, *COST, ACCURACY)

        def visit(rows, path, compute, bits):
            mass = sum(w for _, w in rows)
            yes = sum(w for row, w in rows if row[0])
            best = Column((max(yes, mass - yes), F(0), F(0)), dict(predict=int(2 * yes > mass)))
            best_key = tuple(dot(best.stats, p) for p in priorities)
            if len(path) >= HARD[2]:
                return best
            for action in range(4):
                call_compute = 1 if action == 0 else 2
                if action in path or (action == 0 and path) or compute + call_compute > HARD[0]:
                    continue
                groups = defaultdict(list)
                for row, w in rows:
                    groups[row[action + 1]].append((row, w))
                fees = {s: self.lengths[s] if action == 1 else 1 for s in groups}
                # A decision to issue the call precedes every possible returned word.
                if bits + max(fees.values()) > HARD[1]:
                    continue
                children = {}
                a, c, m = F(0), mass * call_compute, F(0)
                for s, group in sorted(groups.items()):
                    fee = fees[s]
                    child = visit(group, (*path, action), compute + call_compute, bits + fee)
                    ca, cc, cm = child.stats
                    a, c, m = a + ca, c + cc, m + cm + fee * sum(w for _, w in group)
                    children[s] = child.tree
                stats = (a, c, m)
                score = tuple(dot(stats, p) for p in priorities)
                if score > best_key:
                    best, best_key = Column(stats, dict(call=action, observed=children)), score
            return best

        return visit(list(self.raw.items()), (), 0, 0)


def replay(tree, raw, words):
    """Replay actual wire words and check possible messages before each public call."""
    decode = {w: s for s, w in enumerate(words)}
    if any(not w or set(w) - {"0", "1"} for w in words):
        raise ValueError("invalid binary payload")
    if len(decode) != len(words) or any(w != v and w.startswith(v) for w in words for v in words):
        raise ValueError("prefix decoding is ambiguous")
    totals = [F(0)] * 3
    worst = [0] * 3
    for (y, *symbols), weight in raw.items():
        history, compute, bits, node = {}, 0, 0, tree
        while "call" in node:
            action = node["call"]
            if action not in range(4) or action in history or (action == 0 and history):
                raise ValueError("invalid call order")
            available = {r[1 + action] for r, mass in raw.items() if mass > 0
                         and all(r[1 + e] == s for e, s in history.items())}
            compute += 1 if action == 0 else 2
            wire = {s: words[s] if action == 1 else str(s) for s in available}
            if (compute > HARD[0] or bits + max(map(len, wire.values())) > HARD[1]
                    or len(history) >= HARD[2]):
                raise ValueError("call does not fit before observing its payload")
            if set(node["observed"]) != available:
                raise ValueError("tree omits or adds possible outcomes")
            word = wire[symbols[action]]
            bits += len(word)
            received = decode[word] if action == 1 else int(word)
            history[action] = received
            node = node["observed"][received]
        if node["predict"] not in (0, 1):
            raise ValueError("invalid terminal prediction")
        for j, x in enumerate((node["predict"] == y, compute, bits)):
            totals[j] += weight * x
        worst = [max(x, z) for x, z in zip(worst, (compute, bits, len(history)))]
    return tuple(totals), worst


def pack(oracle, point):
    assert sum(w for w, _ in point.mixture) == 1
    assert point.stats == tuple(sum(w * col.stats[j] for w, col in point.mixture) for j in range(3))
    mixture = []
    for w, col in point.mixture:
        actual, worst = replay(col.tree, oracle.raw, oracle.words)
        assert w > 0 and actual == col.stats
        mixture.append(dict(weight=str(w), stats=list(map(str, actual)), tree=col.tree,
                            worst_path_costs=worst))
    return dict(stats=list(map(str, point.stats)), mixture=mixture)


def at_cap(points, edges, endpoints, axis, cap):
    """Return both a primal mixture and the exposed bound that certifies the optimum."""
    other = 3 - axis
    if axis == 2:
        points, edges = points[::-1], edges[::-1]
    if cap < points[0].stats[other]:
        return None
    if cap >= points[-1].stats[other]:
        return points[-1], endpoints[2 - axis]
    for lo, hi, bound in zip(points, points[1:], edges):
        if cap <= hi.stats[other]:
            w = (cap - lo.stats[other]) / (hi.stats[other] - lo.stats[other])
            stats = tuple((1 - w) * a + w * b for a, b in zip(lo.stats, hi.stats))
            mix = tuple((p * v, col) for p, src in ((1 - w, lo), (w, hi))
                        for v, col in src.mixture if p)
            return Point(stats, mix), bound
    raise AssertionError("frontier does not bracket the cap")


def static_check(mapping, oracle, points, bounds):
    static = Oracle(mapping, 3, 5)
    legacy, _, _ = frontier(static, TARGET)
    assert [p.stats for p in legacy] == [p.stats for p in points]
    for normal in (ACCURACY, *(normal for normal, _ in bounds)):
        col = oracle.solve(normal)
        assert dot(col.stats, normal) == dot(static.solve(normal).stats, normal)
        assert replay_exact(col.tree, oracle.raw, static.budget) == col.stats


def run(out, *, pilot=False):
    probabilities = marginal(joint(FULL), 6)
    huffman, = huffman_lengths(probabilities)
    huffman_ties = huffman_lengths(probabilities, all_ties=True)
    assert huffman in huffman_ties
    decision = [(2,) * 4, *sorted(set(permutations((1, 2, 3, 3))))]
    specs = [("lossless_huffman", FULL, huffman), ("lossless_fixed_3", FULL, (3,) * 6)]
    specs.extend(("decision/" + "".join(map(str, lengths)), DECISION, lengths)
                 for lengths in (decision[:1] if pilot else decision))
    records, objectives = {}, defaultdict(dict)
    for name, mapping, lengths in specs:
        oracle = PrefixOracle(mapping, codebook(lengths))
        peak = oracle.solve(ACCURACY)
        points, edges, endpoints = frontier(oracle, TARGET) if peak.stats[0] >= TARGET else ([], [], [])
        if len(set(lengths)) == 1:
            static_check(mapping, oracle, points, (*edges, *endpoints))
        records[name] = dict(
            mapping=list(mapping), lengths=list(lengths), words=list(oracle.words),
            marginal=list(map(str, marginal(oracle.raw, len(lengths)))),
            unconditional_mean_A_bits=str(dot(lengths, marginal(oracle.raw, len(lengths)))),
            peak=pack(oracle, Point(peak.stats, ((F(1), peak),))),
            vertices=[pack(oracle, p) for p in points],
            edge_support=[pack_bound(oracle, b) for b in edges],
            min_bits_support=pack_bound(oracle, endpoints[0]) if points else None,
            min_compute_support=pack_bound(oracle, endpoints[1]) if points else None,
        )
        for axis, quantity in ((1, "compute"), (2, "bits")):
            for cap in MEAN_CAPS:
                point, upper = capped_accuracy(oracle, 3 - axis, cap)
                assert upper[0][0] == 1
                assert point.stats[0] == upper[1] - upper[0][3 - axis] * cap
                cert = at_cap(points, edges, endpoints, axis, cap) if points else None
                assert (cert is not None) == (point.stats[0] >= TARGET)
                result = dict(max_accuracy=pack(oracle, point), accuracy_support=pack_bound(oracle, upper))
                if cert:
                    witness, bound = cert
                    n, value = bound
                    assert n[axis] < 0 and witness.stats[axis] == (
                        n[0] * TARGET + n[3 - axis] * cap - value) / -n[axis]
                    result.update(minimum=str(witness.stats[axis]), witness=pack(oracle, witness),
                                  support=pack_bound(oracle, bound))
                else:
                    result["minimum"] = None
                objectives[f"min_{quantity}/{cap}"][name] = result
    selections = {}
    for key, values in objectives.items():
        selections[key] = {}
        for family in ("decision", "lossless_huffman", "lossless_fixed_3"):
            feasible = {name: F(rec["minimum"]) for name, rec in values.items()
                        if name.split("/")[0] == family and rec["minimum"] is not None}
            best = min(feasible.values(), default=None)
            selections[key][family] = dict(minimum=str(best) if best is not None else None,
                                           codes=[name for name, value in feasible.items() if value == best])
    payload = dict(hard_caps=list(HARD), p="13/20", q="19/20", target=str(TARGET), level="S3",
                   scope="Code fixed across items; only mix trees for the same code. Decision "
                   "length search is exhaustive for the fixed four-symbol mapping, not across mappings.",
                   pilot=pilot, lossless_huffman=dict(probabilities=list(map(str, probabilities)),
                       tie_rule="Merge least exact mass, then lexicographic sorted symbol IDs; "
                       "assign canonical codewords by depth then symbol ID",
                       chosen_lengths=huffman, all_tie_lengths=huffman_ties),
                   codes=records, cap_certificates=objectives, family_selections=selections)
    out.mkdir(parents=True, exist_ok=False)
    (out / "variable-payload-certificates.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{len(records)} codebooks; Huffman {huffman}; {len(huffman_ties)} Huffman tie depth vectors")
    for key, result in selections.items():
        print(key, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--pilot", action="store_true")
    args = cli.parse_args()
    run(args.out, pilot=args.pilot)
