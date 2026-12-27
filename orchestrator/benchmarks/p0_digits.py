"""Budgeted parity classification on real optical digits with bounded response payloads."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import sklearn
from scipy.stats import binomtest
from sklearn.datasets import load_digits
from sklearn.svm import SVC

from orchestrator.selection import core

SETTINGS = (
    ("structured-tight", 2, 3, False),
    ("structured-main", 2, 4, False),
    ("answer-only", 1, 4, False),
    ("structured-equal-calls", 2, 4, True),
)
NODES = ("A", "B", "C")


def digest(*arrays):
    h = sha256()
    for array in arrays:
        h.update(str((array.shape, array.dtype.str)).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def data():
    digits = load_digits()
    x = digits.data.astype("u1")
    y = digits.target.astype("u1")
    fingerprints = [sha256(b"p0-optical-digits-v1:" + row.tobytes()).hexdigest() for row in x]
    first = {}
    for i, uid in enumerate(fingerprints):
        if uid in first and y[i] != y[first[uid]]:
            raise ValueError("conflicting labels for identical images")
        first.setdefault(uid, i)
    order = list(first.values())
    ids = np.array(list(first))
    buckets = np.array([int(uid[:8], 16) % 100 for uid in ids])
    split = np.digitize(buckets, [44, 62, 80])
    return x[order], y[order], ids, split


def pool(x):
    return x.reshape(-1, 4, 2, 4, 2).mean(axis=(2, 4)).reshape(-1, 16)


class Experts:
    def __init__(self, x, y):
        scaled = x / 16
        self.centroids = np.array([scaled[y == j].mean(0) for j in range(10)])
        self.specialists = []
        for select in (y < 5, y >= 5):
            model = SVC(C=5, gamma=1 / 16, kernel="rbf")
            self.specialists.append(model.fit(scaled[select], y[select]))

    def fingerprints(self):
        return [digest(self.centroids)] + [
            digest(m.support_vectors_, m.support_, m.dual_coef_, m.intercept_, m.classes_,
                   m.n_support_) for m in self.specialists
        ]

    def observe(self, x):
        # D only sends one bit; A sends parity and optionally the half containing
        # its nearest digit centroid. Neither signal reads B or C.
        z = (x.reshape(-1, 8, 8).any(axis=1).sum(axis=1) >= 6).astype(int)
        scaled = x / 16
        parity = ((pool(scaled)[:, None, :] - pool(self.centroids)) ** 2).sum(2).argmin(1) % 2
        guess = ((scaled[:, None, :] - self.centroids) ** 2).sum(2).argmin(1)
        return np.column_stack((z, parity + 2 * (guess >= 5),
                                *(m.predict(scaled) % 2 for m in self.specialists)))


def budget(bits, cap):
    return core.Budget(5, cap, 3, ((1, 1), (2, bits), (2, 1), (2, 1)))


def feedback(msg, bits):
    return msg[:, 1] % (1 << bits)


def terminal_tables(msg, y, bits):
    # Entries choose between the first answer and the paid expert's answer.
    # Require at least five observed disagreements before overriding the first.
    za = feedback(msg, bits)
    tab = np.zeros((2, 1 << bits, 2, 2), dtype=int)
    for z, a, j, answer in np.ndindex(tab.shape):
        first = a % 2
        tab[z, a, j, answer] = first
        mask = (msg[:, 0] == z) & (za == a) & (msg[:, j + 2] == answer)
        if (answer != first and mask.sum() >= 5
                and np.count_nonzero(y[mask] == answer) > mask.sum() / 2):
            tab[z, a, j, answer] = answer
    return tab


def improvements(msg, y, bits, tab):
    z, a = msg[:, 0], feedback(msg, bits)
    base = a % 2 == y
    counts = np.zeros((2, 1 << bits, 2), dtype=int)
    for j in range(2):
        pred = tab[z, a, j, msg[:, j + 2]]
        np.add.at(counts[:, :, j], (z, a), (pred == y).astype(int) - base)
    return counts


def choose(counts, restriction, forced):
    # S2 commits after D; it can still decline its chosen call after A.
    # S3 makes both decisions after A. Both use the same terminal table.
    scores = counts if forced else counts.clip(min=0)
    if restriction == "S2":
        idx = np.broadcast_to(scores.sum(1).argmax(1)[:, None], counts.shape[:2])
    else:
        idx = scores.argmax(2)
    selected = np.take_along_axis(counts, idx[:, :, None], axis=2)[:, :, 0]
    return np.where(forced | (selected > 0), idx + 2, -1)


def fit_policy(terminal, route, bits, cap, forced):
    tab = terminal_tables(*terminal, bits)
    counts = improvements(*route, bits, tab)
    legal = budget(bits, cap).legal((0, 1))
    assert not forced or legal == (2, 3)
    policies = {s: choose(counts, s, forced) for s in ("S2", "S3")}
    if not legal:
        for action in policies.values():
            action.fill(-1)
    return dict(bits=bits, cap=cap, equal_calls=forced, terminal=tab.tolist(),
                policies={s: actions.tolist() for s, actions in policies.items()},
                development_gains=counts.tolist())


def replay(msg, policy, name):
    bits = policy["bits"]
    b = budget(bits, policy["cap"])
    tab = np.array(policy["terminal"])
    rules = np.array(policy["policies"][name])
    if name == "S2" and any(len(set(row) - {-1}) > 1 for row in rules.tolist()):
        raise ValueError("S2 must commit before seeing A")
    result = []
    for row in msg:
        seq = ()
        for action in (0, 1):
            if action not in b.legal(seq):
                raise ValueError("illegal prefix")
            seq = (*seq, action)
        z, a = row[0], row[1] % (1 << bits)
        next_node = rules[z, a]
        pred = a % 2
        if next_node != -1:
            if next_node not in b.legal(seq):
                raise ValueError("illegal follow-up")
            pred = tab[z, a, next_node - 2, row[next_node]]
            seq = (*seq, next_node)
        result.append((pred, next_node, *b.spent(seq)))
    return np.array(result)


def mechanism(msg, y, tab, split):
    z, a, bb, cc = msg.T
    b_only, c_only = (bb == y) & (cc != y), (cc == y) & (bb != y)
    b_ok = tab[z, a, 0, bb] == y
    c_ok = tab[z, a, 1, cc] == y
    rows = []
    for group, hint in np.ndindex(2, 2):
        mask = (z == group) & (a // 2 == hint)
        rows.append(dict(split=split, z=group, hint=hint, n=int(mask.sum()),
                         b_only=int(b_only[mask].sum()), c_only=int(c_only[mask].sum()),
                         b_net_fused=int(b_ok[mask].sum() - c_ok[mask].sum()),
                         a_correct=int((a[mask] % 2 == y[mask]).sum()),
                         b_fused_correct=int(b_ok[mask].sum()), c_fused_correct=int(c_ok[mask].sum())))
    return rows


def environment():
    return dict(numpy=np.__version__, sklearn=sklearn.__version__,
                protocol_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
                budget_sha=sha256(Path(core.__file__).read_bytes()).hexdigest())


def freeze(path):
    x, digits, ids, split = data()
    if path.exists():
        raise FileExistsError(path)
    experts = Experts(x[split == 0], digits[split == 0])
    terminal, route = [(experts.observe(x[split == j]), digits[split == j] % 2)
                       for j in (1, 2)]
    policies = {name: fit_policy(terminal, route, bits, cap, forced)
                for name, bits, cap, forced in SETTINGS}
    main = policies["structured-main"]
    rows = mechanism(*route, np.array(main["terminal"]), "route")
    qualified = [z for z in range(2) if
                 rows[2*z]["b_net_fused"] > 0 > rows[2*z + 1]["b_net_fused"]
                 and set(main["policies"]["S3"][z]) >= {2, 3}]
    if not qualified:
        raise ValueError("no development group qualifies for a test of dynamic reselection")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        json.dump(dict(environment=environment(), dataset=digest(x, digits, ids, split),
                       experts=experts.fingerprints(), sizes=np.bincount(split).tolist(),
                       qualified_groups=qualified, route_mechanism=rows, policies=policies),
                  f, indent=2)
        f.write("\n")
    print("Frozen without observing test model predictions:", path)
    print("Qualified development groups:", qualified)
    print("Development only:", rows)


def score(path, out):
    config = json.loads(path.read_text())
    x, digits, ids, split = data()
    experts = Experts(x[split == 0], digits[split == 0])
    if (config["environment"] != environment() or config["dataset"] != digest(x, digits, ids, split)
            or config["experts"] != experts.fingerprints()):
        raise ValueError("frozen inputs or models differ")
    test = split == 3
    msg, y = experts.observe(x[test]), digits[test] % 2
    items, rows, pairs = [], [], []
    for name, policy in config["policies"].items():
        key = dict(setting=name, C=5, M=policy["cap"], H=3, n=len(y))
        scores = {}
        results = {}
        for method in ("S2", "S3"):
            result = replay(msg, policy, method)
            pred, action, c, m = result.T
            ok = pred == y
            follow = action >= 0
            assert (c <= key["C"]).all() and (m <= key["M"]).all()
            assert not policy["equal_calls"] or follow.all()
            if not budget(policy["bits"], policy["cap"]).legal((0, 1)):
                assert not follow.any() and np.array_equal(pred, msg[:, 1] % 2)
            scores[method], results[method] = ok, result
            rows.append(dict(**key, method=method, accuracy=ok.mean(), called=int(follow.sum()),
                             mean_c=c.mean(), mean_m=m.mean(), peak_c=int(c.max()),
                             peak_m=int(m.max()), overrides=int((pred != msg[:, 1] % 2).sum())))
        delta = scores["S3"].astype(int) - scores["S2"]
        mean, lo, hi = core.interval(delta)
        action2, action3 = results["S2"][:, 1], results["S3"][:, 1]
        changed = action2 != action3
        switched = changed & (action2 >= 0) & (action3 >= 0)
        diff_stop = changed & ~switched
        assert not delta[~changed].any()
        corrected, misled = int((delta > 0).sum()), int((delta < 0).sum())
        pairs.append(dict(**key, delta=mean, lo=lo, hi=hi, corrected=corrected, misled=misled,
                          differing_route=int(changed.sum()), direct_switch=int(switched.sum()),
                          changed_stop=int(diff_stop.sum()), net_on_switch=int(delta[switched].sum()),
                          net_on_stop=int(delta[diff_stop].sum()),
                          p_exact=binomtest(corrected, corrected + misled).pvalue
                          if corrected + misled else 1.))
        for i, uid in enumerate(ids[test]):
            z, a, b, c = msg[i]
            items.append(dict(setting=name, item=uid, y=y[i], Z=z, A=a, B=b, C=c,
                              S2_call="stop" if action2[i] < 0 else NODES[action2[i] - 1],
                              S3_call="stop" if action3[i] < 0 else NODES[action3[i] - 1],
                              S2_answer=results["S2"][i, 0], S3_answer=results["S3"][i, 0],
                              S2_c=results["S2"][i, 2], S3_c=results["S3"][i, 2],
                              S2_m=results["S2"][i, 3], S3_m=results["S3"][i, 3]))
    main = config["policies"]["structured-main"]
    table = np.array(main["terminal"])
    mech = config["route_mechanism"] + mechanism(msg, y, table, "test")
    core.write(out / "digits-metrics.csv", rows)
    core.write(out / "digits-paired.csv", pairs)
    core.write(out / "digits-mechanism.csv", mech)
    core.write(out / "digits-items.csv", items)
    small = (msg[:, 1] % 2 == y)
    union = (msg[:, 1:] % 2 == y[:, None]).any(1)
    print(f"Test n={len(y)}; A={small.sum()}; candidate union={union.sum()}")
    for pair in pairs:
        print(pair)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="command", required=True)
    for command in ("freeze", "score"):
        sub = subs.add_parser(command)
        sub.add_argument("--frozen", type=Path, required=True)
        if command == "score":
            sub.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.frozen)
    else:
        score(args.frozen, args.out)
