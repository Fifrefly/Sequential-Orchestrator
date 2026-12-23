"""Vectorized policy replay and statistics on shared test tasks."""


import numpy as np

from .model import STOP0, TICKS


def replay(protocol, bank, policy):
    codes = np.empty(len(bank.y), dtype=np.uint16)
    if 2*len(protocol.states) > np.iinfo(codes.dtype).max + 1:
        raise ValueError("Public history tree is too large for the trace format")

    def walk(i, ids):
        if not len(ids):
            return
        action = int(policy[i])
        if action >= STOP0:
            codes[ids] = 2*i + action-STOP0
            return
        state = protocol.states[i]
        one = bank.obs(action, state.latest, ids).astype(bool)
        left, right = protocol.children[i][action]
        walk(left, ids[~one])
        walk(right, ids[one])

    walk(0, np.arange(len(codes)))
    return codes, (codes & 1) == bank.y


def resources(protocol, codes):
    states = codes // 2
    k = np.array([s.spent_k for s in protocol.states])[states]/TICKS
    d = np.array([s.spent_m for s in protocol.states])[states]
    return k, d


def sample_means(protocol, codes, correct):
    k, d = resources(protocol, codes)
    states = codes // 2
    depths = np.array([len(s.history) for s in protocol.states])[states]
    config = protocol.config
    usage = np.array([np.subtract(config.node_compute, s.node_left) for s in protocol.states])[states]
    violations = (k*TICKS > config.compute_ticks + 1e-10) | (d > config.communication) | (depths > config.horizon)
    return dict(
        accuracy=float(correct.mean()), compute=float(k.mean()), communication=float(d.mean()),
        utility=float(correct.mean()-config.lambda_compute*k.mean()-config.lambda_comm*d.mean()),
        calls=float(depths.mean()), stop_depth=float(depths.mean()), max_compute=float(k.max()),
        max_communication=int(d.max()), max_calls=int(depths.max()), violations=int(violations.sum()),
        node_expected=usage.mean(axis=0).tolist(), node_max=usage.max(axis=0).tolist(),
    )


class PairedLarge:
    """Use sorted shared uniforms so an L accuracy sweep never repeats policy replay."""

    def __init__(self, large_u):
        self.order = np.argsort(large_u)
        self.uniforms = large_u[self.order]
        self.n = len(large_u)

    def moments(self, correct, net_penalty):
        correct = correct[self.order]
        utility = correct-net_penalty[self.order]
        correct_prefix = np.r_[0, np.cumsum(correct)]
        utility_prefix = np.r_[0., np.cumsum(utility)]
        return correct_prefix, utility_prefix, float(np.sum(utility**2))

    def summary(self, moments, accuracy, large_penalty):
        c, u, u2 = moments
        count = int(np.searchsorted(self.uniforms, accuracy))
        both = int(c[count])
        network_only, large_only = int(c[-1])-both, count-both
        sum_acc = network_only-large_only
        sum_utility = u[-1]-count
        avg_acc = sum_acc/self.n
        avg_utility = float(sum_utility/self.n + large_penalty)

        def interval(avg, total, squares):
            variance = max(0., (squares-total**2/self.n)/(self.n-1))
            margin = 1.96*(variance/self.n)**.5
            return [avg-margin, avg+margin]

        return dict(
            accuracy_difference=avg_acc,
            accuracy_ci=interval(avg_acc, sum_acc, network_only+large_only),
            utility_difference=avg_utility,
            utility_ci=interval(avg_utility, sum_utility, u2+count-2*u[count]),
            network_only=network_only, large_only=large_only, large_correct=count, n=self.n,
        )


def bootstrap(samples, rng, repeats=2000):
    """Resample training seeds and shared question IDs independently for each draw."""
    n_seeds, n_tasks, n_metrics = samples.shape
    out = np.empty((repeats, n_metrics))
    for i in range(repeats):
        weights = np.bincount(rng.integers(n_seeds, size=n_seeds), minlength=n_seeds)
        ids = rng.integers(n_tasks, size=n_tasks)
        shared = np.bincount(ids, minlength=n_tasks).astype(float)
        if n_metrics <= 6:
            for metric in range(n_metrics):
                values = samples[:, :, metric]
                per_seed = np.einsum("ij,j->i", values, shared)
                out[i, metric] = np.dot(weights, per_seed)/(n_seeds*n_tasks)
        else:
            per_seed = np.einsum("ijk,j->ik", samples, shared)
            out[i] = weights @ per_seed/(n_seeds*n_tasks)
    return np.percentile(out, (2.5, 97.5), axis=0).T.tolist()
