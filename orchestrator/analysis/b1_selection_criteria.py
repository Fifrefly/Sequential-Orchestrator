"""Compare fixed encoders by peak accuracy, target bits, and positive linear prices."""

import argparse
import json
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations
from pathlib import Path

from .b1_bit_frontiers import NAMED, TARGETS, label
from .p0_communication import partitions

CAPS = {
    "hard_only": (None, None),
    "mean_compute_at_most_4": (F(4), None),
    "mean_bits_at_most_4": (None, F(4)),
}


def clip(vertices, caps):
    """Clip one encoder's frontier; edges mix policies only within that encoder."""
    keep = {v for v in vertices if all(b is None or x <= b for x, b in zip(v, caps))}
    for a, b in zip(vertices, vertices[1:]):
        lo, hi = F(0), F(1)
        for u, v, cap in zip(a, b, caps, strict=True):
            if cap is None:
                continue
            if u == v:
                if u > cap:
                    break
            elif u < v:
                hi = min(hi, (cap - u) / (v - u))
            else:
                lo = max(lo, (cap - u) / (v - u))
        else:
            if lo <= hi:
                keep.update(tuple(u + w * (v - u) for u, v in zip(a, b)) for w in (lo, hi))
    return sorted(keep)


def terms(winners):
    return {
        "encoders": sorted({e for e, _, _ in winners}),
        "vertices": [dict(encoder=e, compute=str(c), bits=str(m))
                     for e, c, m in winners],
    }


def priced(envelope):
    """Find every positive-price switch and retain all optimizers at the exact switch."""
    costs = sorted({(c, m) for _, c, m in envelope})
    crossings = sorted({price for (a, b), (c, d) in combinations(costs, 2)
                        if b != d and (price := (c - a) / (b - d)) > 0})

    def minimize(price):
        value = min(c + price * m for c, m in costs)
        return value, [(e, c, m) for e, c, m in envelope if c + price * m == value]

    switches, knots = [], [F(0)]
    for price in crossings:
        value, winners = minimize(price)
        if len({(c, m) for _, c, m in winners}) > 1:
            knots.append(price)
            switches.append(dict(price=str(price), minimum=str(value), **terms(winners)))
    intervals = []
    for lo, hi in zip(knots, [*knots[1:], None], strict=True):
        probe = lo + 1 if hi is None else (lo + hi) / 2
        _, winners = minimize(probe)
        assert len({(c, m) for _, c, m in winners}) == 1
        intervals.append(dict(open_lo=str(lo), open_hi=str(hi) if hi is not None else None,
                              **terms(winners)))
    return dict(open_intervals=intervals, switches=switches)


def compare(source):
    raw = source.read_bytes()
    data = json.loads(raw)
    if (data["hard_caps"] != [5, 5, 3] or data["encoders"] != 203
            or data["stats_order"] != ["accuracy", "compute", "communication_bits"]
            or (data["p"], data["q"]) != ("13/20", "19/20")
            or data["targets"] != list(map(str, TARGETS))):
        raise ValueError("expected the complete primary five-bit certificate")
    encoders = sorted(label(e) for e in partitions(6, 6))
    peaks, objectives = {}, {}
    for level in ("S2", "S3"):
        ceilings = {e: F(data["hard_accuracy_support"][f"{level}/{e}"]) for e in encoders}
        peak = max(ceilings.values())
        peaks[level] = dict(accuracy=str(peak), encoders=[e for e in encoders if ceilings[e] == peak])
        for t in TARGETS:
            candidates = {}
            for e, ceiling in ceilings.items():
                cert = data["certificates"].get(f"{level}/{t}/{e}")
                if (cert is not None) != (ceiling >= t):
                    raise ValueError(f"inconsistent target eligibility for {level}/{t}/{e}")
                if cert is None:
                    continue
                triplets = [tuple(map(F, v["stats"])) for v in cert["vertices"]]
                if not triplets or any(a != t for a, _, _ in triplets):
                    raise ValueError(f"missing or inconsistent vertices for {level}/{t}/{e}")
                candidates[e] = [(c, m) for _, c, m in triplets]
            for cap_name, caps in CAPS.items():
                points = [(e, *p) for e, vertices in candidates.items() for p in clip(vertices, caps)]
                row = dict(mean_compute_cap=None if caps[0] is None else str(caps[0]),
                           mean_bits_cap=None if caps[1] is None else str(caps[1]),
                           feasible_encoders=sorted({e for e, _, _ in points}))
                if points:
                    bits = min(m for _, _, m in points)
                    row.update(minimum_bits=dict(value=str(bits), **terms(
                        [(e, c, m) for e, c, m in points if m == bits])), positive_prices=priced(points))
                else:
                    row.update(minimum_bits=None, positive_prices=None)
                objectives[f"{level}/{t}/{cap_name}"] = row
    return dict(source=str(source.resolve()), source_sha256=sha256(raw).hexdigest(),
                hard_caps=data["hard_caps"], scope=data["scope"],
                tie_semantics="Every optimal encoder is listed. At a positive-price switch, "
                "tied vertices of the same encoder span an optimal segment; vertices from "
                "different encoders cannot be mixed. Minimum-bits vertices omit dominated "
                "policies with the same bits but higher compute.",
                named_encoders={
                    name: label(e) for name, e in NAMED.items()},
                peak_accuracy_hard_only=peaks, target_objectives=objectives)


def run(source, out):
    report = compare(source)
    out.mkdir(parents=True, exist_ok=False)
    (out / "selection-criteria.json").write_text(json.dumps(report, indent=2) + "\n")
    cases = report["target_objectives"]
    print(f"{sum(v['minimum_bits'] is not None for v in cases.values())}/{len(cases)} feasible "
          f"target/cap slices; {sum(len(v['positive_prices']['switches']) for v in cases.values() if v['positive_prices'])} "
          "positive-price switches")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    run(args.source, args.out)
