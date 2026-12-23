"""Exact POMDP optimization and policy evaluation over ordered public histories."""

from dataclasses import dataclass

import numpy as np

from .model import A, B, V, NODE, BASE_K, STOP0, STOP1, NAMES, STATES, TICKS, likelihood_one, prior_mass


EPS = 1e-12
Y1 = STATES[:, 0] == 1


@dataclass(frozen=True)
class Choice:
    accuracy: float
    compute: float
    communication: float
    action: int
    value: float


class Beliefs:
    def __init__(self, protocol):
        self.protocol = protocol
        self.mass = [None]*len(protocol.states)
        self.posterior = [None]*len(protocol.states)
        self.weight = np.zeros(len(protocol.states))
        self.p1 = np.full(len(protocol.states), .5)
        self.weight[0] = 1.
        self.mass[0] = prior_mass(protocol.config)
        for i, state in enumerate(protocol.states):
            mass = self.mass[i]
            if mass is None:
                continue
            weight = float(mass.sum())
            if weight == 0:
                continue
            self.weight[i] = weight
            posterior = mass/weight
            self.posterior[i] = posterior
            self.p1[i] = posterior[Y1].sum()
            for action, children in protocol.children[i].items():
                one = likelihood_one(protocol.config, action, state.latest)
                self.mass[children[0]] = mass*(1-one)
                self.mass[children[1]] = mass*one

    def guess(self, i):
        return STOP1 if self.p1[i] > .5 + EPS/2 else STOP0

    def accuracy(self, i, action):
        return float(self.p1[i] if action == STOP1 else 1-self.p1[i])


def better(candidate, best):
    if abs(candidate.value-best.value) > EPS:
        return candidate.value > best.value
    if (candidate.action >= STOP0) != (best.action >= STOP0):
        return candidate.action >= STOP0
    if abs(candidate.compute-best.compute) > EPS:
        return candidate.compute < best.compute
    if abs(candidate.communication-best.communication) > EPS:
        return candidate.communication < best.communication
    return candidate.action < best.action


class Planner:
    def __init__(self, protocol, beliefs=None):
        self.protocol = protocol
        self.beliefs = beliefs or Beliefs(protocol)

    def solve(self, method="dp"):
        if method in ("dp", "greedy"):
            return self._solve(method)
        if method == "single":
            sequences = [(), *((a,) for a in (A, B) if a in self.protocol.children[0])]
        elif method in ("fixed", "fixed_early"):
            sequences = sorted({
                tuple(a for a, _ in state.history) for state in self.protocol.states
            })
        else:
            raise ValueError(f"Unknown planning method: {method}")
        best = None
        for seq in sequences:
            result, value = self._solve(method, seq, return_value=True)
            if best is None or better(value, best[1]):
                best = result, value
        return best[0]

    def _solve(self, method, seq=(), return_value=False):
        graph, beliefs = self.protocol, self.beliefs
        config = graph.config
        policy = np.array([beliefs.guess(i) for i in range(len(graph.states))], dtype=np.uint8)

        def choice(a, k, d, action):
            return Choice(a, k, d, action, a-config.lambda_compute*k-config.lambda_comm*d)

        def walk(i):
            stop = int(policy[i])
            best = choice(beliefs.accuracy(i, stop), 0., 0., stop)
            if not beliefs.weight[i]:
                return best
            children = graph.children[i]
            depth = len(graph.states[i].history)
            if method in ("fixed", "fixed_early", "single"):
                actions = seq[depth:depth+1]
            else:
                actions = children
            for a in actions:
                accuracy, k, d = 0., graph.k[a]/TICKS, float(graph.d[a])
                for child in children[a]:
                    probability = beliefs.weight[child]/beliefs.weight[i]
                    if probability == 0:
                        continue
                    if method == "greedy":
                        accuracy += probability*beliefs.accuracy(child, beliefs.guess(child))
                    else:
                        future = walk(child)
                        accuracy += probability*future.accuracy
                        k += probability*future.compute
                        d += probability*future.communication
                candidate = choice(accuracy, k, d, a)
                if method in ("fixed", "single") or better(candidate, best):
                    best = candidate
            policy[i] = best.action
            if method == "greedy" and best.action < STOP0:
                for child in children[best.action]:
                    walk(child)
            return best

        value = walk(0)
        return (policy, value) if return_value else policy

    def terminal_bayes(self, policy):
        result = policy.copy()
        for i, action in enumerate(result):
            if action >= STOP0:
                result[i] = self.beliefs.guess(i)
        return result

    def evaluate(self, policy):
        graph, beliefs = self.protocol, self.beliefs
        config = graph.config
        accuracy = compute = communication = calls = stop_depth = 0.
        expert_returns = stop_after_expert = verify_after_expert = 0.
        diagnostic_routing = wrong_routing = 0.
        counts = np.zeros(5)
        node_expected = np.zeros(4)
        node_max = np.zeros(4, dtype=int)
        max_k = max_m = max_calls = 0
        violations = 0

        def visit(i):
            nonlocal accuracy, compute, communication, calls, stop_depth
            nonlocal expert_returns, stop_after_expert, verify_after_expert
            nonlocal diagnostic_routing, wrong_routing, max_k, max_m, max_calls, violations
            weight = beliefs.weight[i]
            if not weight:
                return
            state = graph.states[i]
            action = int(policy[i])
            if action not in state.legal:
                raise ValueError(f"Illegal action at history {i}")
            previous = tuple(a for a, _ in state.history)
            if previous and previous[-1] in (A, B):
                expert_returns += weight
                stop_after_expert += weight*(action >= STOP0)
                verify_after_expert += weight*(action == V)
            if action >= STOP0:
                accuracy += weight*beliefs.accuracy(i, action)
                compute += weight*state.spent_k/TICKS
                communication += weight*state.spent_m
                stop_depth += weight*len(previous)
                max_k = max(max_k, state.spent_k)
                max_m = max(max_m, state.spent_m)
                max_calls = max(max_calls, len(previous))
                usage = np.subtract(config.node_compute, state.node_left)
                by_path = [0]*4
                for call in previous:
                    by_path[NODE[call]] += BASE_K[call]
                violations += int(state.spent_k > config.compute_ticks or state.spent_m > config.communication
                                  or len(previous) > config.horizon or any(n < 0 for n in state.node_left)
                                  or not np.array_equal(usage, by_path))
                node_expected[:] += weight*usage
                np.maximum(node_max, usage, out=node_max)
                return
            if action in (A, B) and not any(a in (A, B) for a in previous) and any(a < A for a in previous):
                diagnostic_routing += weight
                wrong_routing += beliefs.mass[i][STATES[:, 1] != action-A].sum()
            counts[action] += weight
            calls += weight
            for child in graph.children[i][action]:
                visit(child)

        visit(0)
        return dict(
            accuracy=float(accuracy), compute=float(compute), communication=float(communication),
            utility=float(accuracy-config.lambda_compute*compute-config.lambda_comm*communication),
            calls=float(calls), stop_depth=float(stop_depth), max_compute=max_k/TICKS,
            max_communication=max_m, max_calls=max_calls, violations=violations,
            node_expected=node_expected.tolist(), node_max=node_max.tolist(),
            first_action=NAMES[policy[0]], call_probabilities=counts.tolist(),
            expert_returns=float(expert_returns),
            stop_after_expert=float(stop_after_expert/expert_returns) if expert_returns else None,
            verify_after_expert=float(verify_after_expert/expert_returns) if expert_returns else None,
            diagnostic_routing=float(diagnostic_routing),
            wrong_routing_rate=float(wrong_routing/diagnostic_routing) if diagnostic_routing else None,
        )
