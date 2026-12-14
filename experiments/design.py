"""Predeclared experiment grid and strata."""

from dataclasses import dataclass, replace
from itertools import product

from .model import Config


STRENGTHS = tuple(x/100 for x in range(75, 99))
LARGE_COSTS = (3, 4, 6)
BASELINES = ("dp", "single", "fixed", "fixed_early", "greedy")
MAIN = ("E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")
EXTENSIONS = ("mismatch", "robust")


@dataclass(frozen=True)
class Job:
    experiment: str
    identifier: str
    config: Config
    axes: dict


def jobs(base):
    def precision(**changes):
        return replace(base, lambda_compute=0., lambda_comm=0., **changes)

    def job(experiment, config, **axes):
        label = "_".join(f"{key}-{value}" for key, value in axes.items())
        return Job(experiment, f"{experiment}_{label}", config, axes)

    for ei, ki in product(range(21), range(23)):
        eta, kappa = ei/40, ki/100
        yield job("E0", replace(base, diagnostic_accuracy=1., low_flip=eta, horizon=2,
                                enabled=("DL", "A", "B"), lambda_compute=0., lambda_comm=kappa),
                  eta=eta, kappa=kappa, objective="utility")
    for p, qi, variant in product((.5, .65, .8, .95), range(20, 41), ("two", "four", "verify")):
        q = qi/40
        enabled = ("DL", "A", "B", "V") if variant == "verify" else ("DL", "A", "B")
        yield job("E1", precision(prior=p, diagnostic_accuracy=1., low_flip=1-q,
                                  horizon=2 if variant == "two" else 4, enabled=enabled),
                  p=p, q=q, variant=variant, objective="accuracy")
    for overhead, c, m in product((0., .1, .25), range(2, 7), range(1, 7)):
        yield job("budgets", precision(compute=c, communication=m, scheduling_compute=overhead),
                  overhead=overhead, C=c, M=m, objective="accuracy")
    for hi, gi, m in product(range(9), range(11), (3, 5)):
        h, g = hi/40, gi/10
        yield job("E3", precision(specialization=h, shared_error=g, communication=m),
                  h=h, g=g, M=m, objective="accuracy")
    ablations = {
        "full": base.enabled,
        "no_high": ("DL", "A", "B", "V"),
        "no_d": ("A", "B", "V"),
        "no_v": ("DL", "DH", "A", "B"),
    }
    for eta, mi, m, variant in product((.05, .15, .30, .50), range(13), (3, 5), ablations):
        price = mi/100
        yield job("E4", replace(base, low_flip=eta, lambda_comm=price,
                                communication=m, enabled=ablations[variant]),
                  eta=eta, price=price, M=m, variant=variant, objective="utility")
    changes = {"default": {}, "h010": {"specialization": .10}, "M2": {"communication": 2},
               "g1": {"shared_error": 1.}, "p08": {"prior": .8}}
    for label, change in changes.items():
        yield job("E5", precision(**change), point=label, objective="accuracy")
        yield job("E5", replace(base, **change), point=label, objective="utility")
    yield job("E5", replace(base, lambda_comm=.10), point="price010", objective="utility")
    for hi, gi, m, horizon, verify in product(range(9), range(11), (3, 5), (2, 3, 4), (0, 1)):
        h, g = hi/40, gi/10
        enabled = tuple(a for a in base.enabled if verify or a != "V")
        yield job("E6", precision(specialization=h, shared_error=g, communication=m,
                                  horizon=horizon, enabled=enabled),
                  h=h, g=g, M=m, horizon=horizon, verify=verify, objective="accuracy")
    for label in ("default", "h010", "M2", "p08"):
        change = changes[label]
        yield job("E7", precision(**change), point=label, objective="accuracy")
        yield job("E7", replace(base, **change), point=label, objective="utility")
    for h, delta, p, m in product((.1, .15, .2), (0., .025, .05), (.5, .8), (3, 5)):
        yield job("E8", precision(specialization=h, offset=delta, prior=p, communication=m),
                  h=h, delta=delta, p=p, M=m, objective="accuracy")
    for r, objective in product((.65, .75, .85, .95, 1.), ("accuracy", "utility")):
        config = precision(diagnostic_accuracy=.85) if objective == "accuracy" else replace(base, diagnostic_accuracy=.85)
        yield job("mismatch", config, assumed_r=r, true_r=.85, objective=objective)


def labels(job, suites):
    if job.experiment == "E6":
        return [("E6", job.config.large_compute, a) for a in (.85, .90)] if "E6" in suites else []
    if job.experiment != "budgets":
        return [(job.experiment, job.config.large_compute, job.config.large_accuracy)] if job.experiment in suites else []
    points = []
    if "E2" in suites and job.config.scheduling_compute == 0:
        points.extend(("E2", job.config.large_compute, a) for a in STRENGTHS)
    if "robust" in suites:
        points.extend(("robust", k, a) for k, a in product(LARGE_COSTS, STRENGTHS))
    return points
