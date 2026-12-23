"""Conditional corrections and exact finite-horizon Bellman loss accounting."""

import numpy as np

from orchestrator.selection.core import Budget, fit, world, write
from orchestrator.learning.matched import build, evaluate
from . import CASES

PARTS = ("diagnosis", "initial", "stopping", "reselection", "terminal")


def gain(before, after, weights=None, cost=0.0):
    """Correctness flags for the same items. Weights condition on a public group."""
    a, b = np.asarray(before, bool), np.asarray(after, bool)
    if a.shape != b.shape or a.ndim != 1 or not a.size:
        raise ValueError("need nonempty paired outcomes")
    w = np.ones(a.size) if weights is None else np.asarray(weights, float)
    if w.shape != a.shape or not np.isfinite(w).all() or w.min() < 0 or w.sum() <= 0:
        raise ValueError("invalid conditional mass")
    w = w / w.sum()
    fix, harm = float(w @ (~a & b)), float(w @ (a & ~b))
    return fix, harm, fix - harm - float(w @ np.broadcast_to(cost, w.shape))


def local_value(net, mass, context):
    """Each row is a paid feedback group. Lock the next expert within context,
    still allowing stopping after observing feedback. Keep ties, allow zero gain.
    """
    g = np.maximum(0.0, np.asarray(net, float))
    w, z = np.asarray(mass, float), np.asarray(context)
    if (
        g.ndim != 2
        or not g.size
        or w.shape != (len(g),)
        or z.shape != w.shape
        or w.min() < 0
        or not w.sum() > 0
        or not np.isfinite(w).all()
        or not np.isfinite(g).all()
    ):
        raise ValueError("invalid conditional gains")
    w = w / w.sum()
    adaptive = w @ g.max(axis=1)
    locked = sum((w[z == k] @ g[z == k]).max() for k in np.unique(z))
    return dict(locked_gain=locked, adaptive_gain=adaptive, feedback_value=adaptive - locked)


class Oracle:
    """All reachable public histories, indexed exactly as in the matched replay experiment."""

    def __init__(self, bank, budget=Budget(), price=(0.0, 0.0)):
        if budget.h > 3 or len(budget.costs) != 4:
            raise ValueError("History encoder needs DABC and at most three calls")
        self.bank, self.budget, self.price = bank, budget, np.asarray(price)
        self.hist, self.x, self.legal, self.next = build(bank, budget)
        self.index = {h: i for i, h in enumerate(self.hist)}
        self.rows = [np.arange(len(bank.y))]
        for h in self.hist[1:]:
            parent = self.rows[self.index[h[:-1]]]
            a, msg = h[-1]
            self.rows.append(parent[bank.msg[parent, a] == msg])
        self.q = np.full(self.legal.shape, -np.inf)
        self.v = np.zeros(len(self.hist))
        self.mass = np.zeros(len(self.hist))
        for i in reversed(range(len(self.hist))):
            ids = self.rows[i]
            w = bank.w[ids]
            self.mass[i] = w.sum()
            if not self.mass[i]:
                continue
            w = w / self.mass[i]
            p = w @ bank.y[ids]
            self.q[i, 4:] = 1 - p, p
            for a in np.flatnonzero(self.legal[i, :4]):
                after = self.next[i, ids, a]
                self.q[i, a] = w @ self.v[after] - self.price @ budget.costs[a]
            self.v[i] = self.q[i].max()
        ref = fit(bank, budget, 3, price).stats
        np.testing.assert_allclose(self.v[0], ref[0] - self.price @ ref[1:], atol=1e-12)

    def tree_actions(self, tree):
        policy = np.full(len(self.hist), 4, dtype=int)

        def visit(h, node):
            a = node.act
            policy[self.index[h]] = a if a >= 0 else 3 - a
            for msg, child in node.children.items():
                visit(h + ((a, msg),), child)

        visit((), tree)
        return policy

    def value(self, policy, ids):
        return evaluate(policy, self.bank, ids, self.hist, self.next, self.budget)[0]

    def losses(self, policy):
        """First compare stop/continue, then diagnosis/expert, finally expert identity."""
        if policy.shape != self.v.shape or not np.isin(policy, np.arange(6)).all():
            raise ValueError("malformed action vector")
        parts = dict.fromkeys(PARTS, 0.0)
        visited = {0}
        records = []
        for i, h in enumerate(self.hist):
            if i not in visited or not self.mass[i]:
                continue
            a = policy[i]
            if not self.legal[i, a]:
                raise ValueError(f"illegal action {a} at {h}")
            q, v = self.q[i], self.v[i]
            d = dict.fromkeys(PARTS, 0.0)
            if a >= 4:
                stop = max(q[4:])
                d["stopping"] = v - stop
                d["terminal"] = stop - q[a]
            else:
                cont = max(q[:4])
                d["stopping"] = v - cont
                if a == 0:
                    d["diagnosis"] = cont - q[a]
                else:
                    expert = max(q[1:4])
                    d["diagnosis"] = cont - expert
                    stage = "reselection" if any(j != 0 for j, _ in h) else "initial"
                    d[stage] = expert - q[a]
                visited.update(np.unique(self.next[i, self.rows[i], a]))
            for name in PARTS:
                parts[name] += self.mass[i] * d[name]
            records.append(
                dict(
                    history="".join("DABC"[j] + str(x) for j, x in h) or "-",
                    mass=self.mass[i],
                    action="DABC01"[a],
                    value=v,
                    chosen=q[a],
                    **d,
                )
            )
        stats = self.bank.w @ self.value(policy, self.rows[0])
        value = stats[0] - self.price @ stats[1:]
        np.testing.assert_allclose(sum(parts.values()), self.v[0] - value, atol=1e-12, rtol=0)
        return (
            dict(
                accuracy=stats[0],
                compute=stats[1],
                communication=stats[2],
                value=value,
                optimum=self.v[0],
                loss=self.v[0] - value,
                **parts,
            ),
            records,
        )


def run(out):
    totals, local, values = [], [], []
    for case, (p, q) in CASES.items():
        bank = world(q, p)
        for pc, pm in [(0.0, 0.0), (0.01, 0.02)]:
            model = Oracle(bank, price=(pc, pm))
            for level in range(4):
                tree = fit(bank, model.budget, level, (pc, pm))
                stats, _ = model.losses(model.tree_actions(tree))
                totals.append(dict(case=case, pc=pc, pm=pm, level=level, **stats))
            # D first, then A. Within a fixed D branch a locked plan chooses B or C.
            groups = []
            for z in (0, 1):
                for x in range(6):
                    i = model.index[((0, z), (1, x))]
                    if not model.mass[i]:
                        continue
                    ids = model.rows[i]
                    y = bank.y[ids]
                    stop = model.q[i, 4:].argmax()
                    for a in (2, 3):
                        last = model.next[i, ids, a]
                        pred = model.q[last, 4:].argmax(1)
                        r, e, net = gain(
                            stop == y,
                            pred == y,
                            bank.w[ids],
                            model.price @ model.budget.costs[a],
                        )
                        np.testing.assert_allclose(
                            net, model.q[i, a] - max(model.q[i, 4:]), rtol=0, atol=1e-12
                        )
                        local.append(
                            dict(
                                case=case,
                                pc=pc,
                                pm=pm,
                                z=z,
                                message=x,
                                mass=model.mass[i],
                                expert="DABC"[a],
                                correction=r,
                                harm=e,
                                net=net,
                            )
                        )
                    groups.append((z, model.mass[i], local[-2]["net"], local[-1]["net"]))
            z, mass, b, c = np.asarray(groups).T
            values.append(
                dict(case=case, pc=pc, pm=pm, **local_value(np.column_stack([b, c]), mass, z))
            )
    write(out / "theory.csv", totals)
    write(out / "conditional.csv", local)
    write(out / "local.csv", values)
