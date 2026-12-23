"""Fit and replay four nested policies using purchased, independent LLM replies."""

import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import permutations
from statistics import median

EXPERTS = "ABC"
COMPUTE = {"D": 1, "A": 5, "B": 8, "C": 4, "L": 15}
CAP_BYTES = 48
CAPS = {
    "tight": (10, 128, 3),
    "held": (13, 128, 3),
    "main": (15, 192, 3),
    "wide": (19, 256, 4),
    "short": (15, 192, 2),
}
PRICES = ((0.0, 0.0), (0.002, 0.0), (0.0, 0.0005))


def cap_cost(path):
    return sum(COMPUTE[role] for role in path), sum(
        1 if role == "D" else CAP_BYTES for role in path
    )


def legal(path, caps):
    if len(path) >= caps[2]:
        return ()
    actions = EXPERTS + ("D" if not path else "")
    return tuple(
        role
        for role in actions
        if role not in path
        and all(
            x <= limit for x, limit in zip(cap_cost(path + role), caps[:2], strict=True)
        )
    )


def reply(record, structured):
    answer = record["answer"]
    if answer is not None and len(answer.encode()) > 20:
        answer = None
    high = (
        bool(answer is not None and record["confidence"] >= 0.8) if structured else None
    )
    payload = {"answer": answer}
    if structured:
        payload["high"] = high
    size = len(json.dumps(payload, separators=(",", ":")).encode())
    if size > CAP_BYTES:
        raise ValueError("Reply exceeds the fixed communication allowance")
    return answer, high, size


@dataclass
class Node:
    act: str
    children: dict
    fallback: str = ""


@dataclass
class Policy:
    caps: tuple
    structured: bool
    threshold: float
    ranking: str
    tree: Node

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, spec):
        def restore(node):
            return Node(
                node["act"],
                {key: restore(child) for key, child in node["children"].items()},
                node["fallback"],
            )

        return cls(
            tuple(spec["caps"]),
            spec["structured"],
            spec["threshold"],
            spec["ranking"],
            restore(spec["tree"]),
        )


def terminal(observed, ranking):
    values = Counter(answer for answer, _, _ in observed.values() if answer is not None)
    if not values:
        return None
    for role in ranking:
        if role in observed:
            answer = observed[role][0]
            if answer is not None and values[answer] == max(values.values()):
                return answer
    raise ValueError("The ranking does not include the observed roles")


def symbol(current, preceding):
    answer, high, _ = current
    if answer is None:
        return "invalid"
    return (
        ("high" if high else "low" if high is not None else "valid")
        + ":"
        + "".join("1" if answer == value[0] else "0" for value in preceding)
    )


def fit(items, records, gold, caps, level, structured, price):
    """Compare classes using the same terminal vote, observable features and caps."""
    ids = tuple(item["uid"] for item in items)
    lengths = {item["uid"]: len(item["stem"].split()) for item in items}
    threshold = median(lengths.values())
    received = {
        role: {uid: reply(records[role][uid], structured) for uid in ids}
        for role in EXPERTS
    }
    ranking = "".join(
        sorted(
            EXPERTS,
            key=lambda role: -sum(received[role][uid][0] == gold[uid] for uid in ids),
        )
    )

    def utility(result):
        _, correct, compute, wire = result
        return (
            round(correct - price[0] * compute - price[1] * wire, 12),
            -compute,
            -wire,
        )

    def tails(path):
        for count in range(caps[2] - len(path) + 1):
            for candidate in permutations(legal(path, caps), count):
                suffix = "".join(candidate)
                if all(
                    role in legal(path + suffix[:i], caps)
                    for i, role in enumerate(suffix)
                ):
                    yield suffix

    def learn(subset, path, lock=None):
        acted = path.replace("D", "")
        stop = None
        if acted and (level != 0 or not lock):
            n = sum(
                terminal({role: received[role][uid] for role in acted}, ranking)
                == gold[uid]
                for uid in subset
            )
            stop = (Node("stop", {}), n, 0, 0)
        moves = legal(path, caps)
        if lock is None and level < 3:
            if level < 2 or path:
                plans = [
                    learn(subset, path, tail) for tail in tails(path) if tail or acted
                ]
                plans = [plan for plan in plans if plan is not None]
                return max(plans, key=utility) if plans else stop
            # S2 may execute D before fixing its suffix, or fix a route at the root.
            fixed = [
                learn(subset, path, tail)
                for tail in tails(path)
                if tail and "D" not in tail
            ]
            stop = max(fixed, key=utility) if fixed else None
            moves = tuple(role for role in moves if role == "D")
        if lock is not None:
            moves = tuple(lock[:1])
        best = stop
        for role in moves:
            partitions = defaultdict(list)
            wire = 0
            for uid in subset:
                if role == "D":
                    key = str(int(lengths[uid] > threshold))
                    size = 1
                else:
                    current = received[role][uid]
                    key = symbol(current, [received[seen][uid] for seen in acted])
                    size = current[2]
                partitions[key].append(uid)
                wire += size
            remaining = lock[1:] if lock is not None else None
            children = {
                key: learn(group, path + role, remaining)
                for key, group in sorted(partitions.items())
            }
            if any(child is None for child in children.values()):
                continue
            trials = [(child[1], child[2], child[3]) for child in children.values()]
            correct, compute, communication = map(sum, zip(*trials, strict=True))
            fallback = remaining if remaining is not None else ""
            cand = (
                Node(
                    role, {key: child[0] for key, child in children.items()}, fallback
                ),
                correct,
                compute + COMPUTE[role] * len(subset),
                communication + wire,
            )
            if best is None or utility(cand) > utility(best):
                best = cand
        return best

    result = learn(ids, "")
    if result is None:
        raise ValueError("Budget admits no feasible answer")
    return Policy(caps, structured, threshold, ranking, result[0])


def execute(policy, item, fetch):
    """Fetch only the action selected by the policy, online or in exact replay."""
    node = policy.tree
    path = ""
    observed = {}
    wire = 0
    fallback = 0
    opportunities = 0
    spent = Counter()

    def step(role):
        nonlocal path, wire, opportunities
        moves = legal(path, policy.caps)
        if role not in moves:
            raise ValueError(f"Infeasible action {role} after {path}")
        opportunities += bool(observed) and len(moves) >= 2
        path += role
        if role == "D":
            wire += 1
            return str(int(len(item["stem"].split()) > policy.threshold))
        record = fetch(role)
        current = reply(record, policy.structured)
        key = symbol(current, observed.values())
        observed[role] = current
        wire += current[2]
        for field in ("input_tokens", "output_tokens", "seconds"):
            spent[field] += record[field]
        return key

    while node.act != "stop":
        key = step(node.act)
        if key not in node.children:
            fallback = 1
            for role in node.fallback:
                step(role)
            if not observed:
                step(
                    next(
                        role
                        for role in policy.ranking
                        if role in legal(path, policy.caps)
                    )
                )
            break
        node = node.children[key]
    if not observed or wire > policy.caps[1]:
        raise ValueError("Policy failed to answer or exceeded communication budget")
    return {
        "answer": terminal(observed, policy.ranking),
        "path": path,
        "compute": cap_cost(path)[0],
        "wire_bytes": wire,
        "fallback": fallback,
        "opportunities": opportunities,
        **spent,
    }
