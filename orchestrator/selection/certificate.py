"""SI252 counterexample for g=0. Run with python -m orchestrator.selection.certificate.
The verifier always passes a correct candidate with probability alpha.
On a wrong candidate, let B indicate correctness of the other expert
and p be its type-conditional accuracy. We set P(pass)=beta-tau*(B-p).
Since the experts are independent given type, E[B|wrong,type]=p.
Tau describes a joint distribution of potential outputs. The planner
never observes B without paying for that expert. No network or packages.
"""

from fractions import Fraction as F
from itertools import product

m, beta, target = F(3, 4), F(3, 10), F(9, 10)
q = {"DL": F(815, 1000), "DH": F(9275, 10000)}
cost = {"DL": (1, 1), "DH": (1, 2), "A": (2, 1), "B": (2, 1), "V": (1, 2)}
states = list(product(range(2), repeat=4))


def solve(h, J, alpha, H=4, M=5, tau=0):
    # h is the expert offset within each type. J is the joint success probability.
    def mass(y, z, a, b):
        pa = m + (1 - 2 * z) * h
        pb = 2 * m - pa
        return {
            (True, True): J,
            (True, False): pa - J,
            (False, True): pb - J,
            (False, False): 1 - pa - pb + J,
        }[a == y, b == y] / 4

    prior = [mass(*s) for s in states]
    assert min(prior) >= 0 and sum(prior) == 1

    def visit(weights, available, k, d, last, depth):
        best = max(sum(weights[:8]), sum(weights[8:]))
        if depth == 0 or best == sum(weights):
            return best
        for action in available:
            c, t = cost[action]
            if c > k or t > d or (action == "V" and last is None):
                continue
            left = available - ({"DL", "DH"} if action in q else {action})

            def one(y, z, a, b, action=action):
                if action in q:
                    return q[action] if z else 1 - q[action]
                if action == "A":
                    return a
                if action == "B":
                    return b
                node, answer = last
                if answer == y:
                    return alpha
                if tau == 0:
                    return beta
                other = b if node == "A" else a
                p_other = m + (1 if (node == "A") == bool(z) else -1) * h
                assert J == m * m - h * h
                v = beta - tau * ((other == y) - p_other)
                assert 0 <= v <= 1
                return v

            w1 = [w * one(*s) for s, w in zip(states, weights)]
            w0 = [w - v for w, v in zip(weights, w1)]
            best = max(
                best,
                sum(
                    visit(
                        child,
                        left,
                        k - c,
                        d - t,
                        (action, o) if action in ("A", "B") else last,
                        depth - 1,
                    )
                    for o, child in enumerate((w0, w1))
                ),
            )
        return best

    return visit(prior, set(cost), 6, M, None, H)


def fallback(h, alpha, tau):
    # Basic diagnosis, select first expert, verify and switch on rejection.
    total = F(0)
    for w, p, r in [(q["DL"], m + h, m - h), (1 - q["DL"], m - h, m + h)]:
        pass_both_wrong = beta + tau * r
        pass_rescuable = beta - tau * (1 - r)
        assert 0 <= pass_both_wrong <= 1 and 0 <= pass_rescuable <= 1
        assert (1 - r) * pass_both_wrong + r * pass_rescuable == beta
        total += w * (
            p * alpha + p * (1 - alpha) * r + (1 - p) * r * (1 - pass_rescuable)
        )
    return total


def threshold_certificate():

    hstar = (target - m) / (2 * q["DH"] - 1)
    s = m + (2 * q["DL"] - 1) * hstar
    j = m * m - hstar * hstar
    alpha_star = (target - j - (1 - beta) * (2 * m - s - j)) / (s - j)
    print("h*, alpha*", hstar, alpha_star, float(alpha_star))
    for alpha in (beta, F(85, 100), alpha_star):
        for g in (0, 1):
            for u, v in [(0, 0), (0, hstar), (hstar, hstar)]:
                h = F(u + v, 2)
                J = (1 - g) * (m * m - u * v) + g * (m - h)
                value = solve(h, J, alpha)
                print(alpha, g, h, J, value, float(value))
                assert value <= target
    h = F(175, 1000)
    for alpha in (F(85, 100), F(90, 100)):
        print(
            "example",
            h,
            alpha,
            [float(solve(h, m * m - h * h, alpha, H)) for H in [2, 3, 4]],
        )

    assert alpha_star == F(761181, 854630)
    alpha_end = (target - (1 - m) * (1 - beta)) / m
    assert alpha_end == F(29, 30)
    assert solve(hstar, j, alpha_star) == target
    for alpha in (alpha_star, F(9, 10), alpha_end, F(1)):
        score = j + alpha * (s - j) + (1 - beta) * (2 * m - s - j)
        assert solve(hstar, j, alpha) >= score
        assert solve(hstar, j, alpha, H=2) == max(
            target, m * alpha + (1 - m) * (1 - beta)
        )
    print("All exact checks passed.")

    return alpha_star, alpha_end


if __name__ == "__main__":
    threshold_certificate()

    h = F(175, 1000)
    print("alpha tau H2 H3 H4 fallback")
    for alpha in (F(85, 100), F(90, 100)):
        for tau in (F(-1, 5), 0, F(1, 5), F(7, 10)):
            row = [solve(h, m * m - h * h, alpha, H, tau=tau) for H in [2, 3, 4]]
            a = fallback(h, alpha, tau)
            assert row[0] == row[1] == F("0.899625")
            assert row[2] == max(a, row[0])
            print(float(alpha), float(tau), *[f"{float(x):.10%}" for x in row + [a]])
