"""Independent checks of the final verification action and the default price crossing."""
from dataclasses import replace
from itertools import product

from .model import Protocol
from .planner import Planner


def verify_gain(s, alpha=.85, beta=.30):
    if not (.5 <= s <= 1 and 0 <= beta < alpha <= 1):
        raise ValueError("Need s >= 1/2 and a positively informative verifier")
    return max(0., (1-s)*(1-beta) - s*(1-alpha))


def enumerated_utility(price):
    """Direct weighted history recursion for the default model; no Protocol/Beliefs calls."""
    prior = {}
    for y, z, a, b in product(range(2), repeat=4):
        pa, pb = (.95, .55) if not z else (.55, .95)
        j = .7*pa*pb + .3*min(pa, pb)
        prior[y,z,a,b] = .25*{(True, True): j, (True, False): pa-j,
                              (False, True): pb-j, (False, False): 1-pa-pb+j}[a==y, b==y]

    def value(mass, used, c, m, latest):
        best = max(sum(w for state, w in mass.items() if state[0] == guess) for guess in (0, 1))
        for action, k, d in (("DL",1,1), ("DH",1,2), ("A",2,1), ("B",2,1), ("V",1,2)):
            node = action[0]
            if node in used or k > c or d > m or (node == "V" and latest is None):
                continue
            branch = -(.01*k+price*d)*sum(mass.values())
            children = [{}, {}]
            for state, w in mass.items():
                y, z, a, b = state
                p = {"DL": .815 if z else .185, "DH": .9275 if z else .0725,
                     "A": a, "B": b, "V": .85 if y == latest else .30}[action]
                for o, prob in enumerate((1-p, p)):
                    if prob:
                        children[o][state] = w*prob
            for o, child in enumerate(children):
                if child:
                    branch += value(child, used|{node}, c-k, m-d, o if node in ("A","B") else latest)
            best = max(best, branch)
        return best
    return value(prior, set(), 6, 5, None)


def price_rows(base):
    """The analytic comparison is for the published baseline, not arbitrary configs."""
    for price in (0., .01, .015499, .0155, .015501, .02, .045, .05, .10, .12):
        planner = Planner(Protocol(replace(base, lambda_comm=price)))
        dp = planner.evaluate(planner.solve())
        direct = enumerated_utility(price)
        if abs(dp["utility"]-direct) > 1e-12:
            raise ValueError(f"Unexpected default utility at {price}")
        yield dict(price=price, dp=dp["utility"], direct=direct, reliable=.891-3*price,
                   large=.86-price, gain=dp["utility"]-(.86-price), first=dp["first_action"])


if __name__ == "__main__":
    from pathlib import Path
    from .model import Config
    for row in price_rows(Config.read(Path(__file__).resolve().parents[1]/"configs/base.json")):
        print(row)
