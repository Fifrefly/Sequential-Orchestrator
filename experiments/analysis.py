"""Derived comparisons. Common prices apply to evaluation, never to training."""
from collections import defaultdict
from statistics import fmean

from .learn import efficient_checkpoint, seeds_for
from .run import EPS, state_path
from .storage import read_json


def common(metrics):
    return metrics["accuracy"] - .01*metrics["compute"] - .02*metrics["communication"]


def advantages(job, data):
    m = {name: pair["exact"] for name, pair in data["metrics"].items()}
    dp = m["dp"]
    fixed = m["fixed_early"]
    a, f = dp["accuracy"], fixed["accuracy"]
    c = job.config
    if not c.large_feasible:
        region = "L_infeasible"
    elif a <= c.large_accuracy + EPS:
        region = "no_win"
    elif f <= c.large_accuracy + EPS:
        region = "adaptation_needed"
    else:
        region = "both_win"
    return dict(run_id=job.identifier, C=c.compute, M=c.communication, h=c.specialization,
                g=c.shared_error, prior=c.prior, delta=c.offset, dp=a, fixed_early=f,
                greedy=m["greedy"]["accuracy"], single=m["single"]["accuracy"],
                adapt=a-f, lookahead=a-m["greedy"]["accuracy"],
                vs_L=a-c.large_accuracy if c.large_feasible else None, region=region,
                compute_saved=fixed["compute"]-dp["compute"],
                comm_saved=fixed["communication"]-dp["communication"])


def checkpoint_rows(root, job, data):
    m = data["metrics"]
    for seed in seeds_for(job):
        record = read_json(state_path(root, job, f"train-{seed}.json"))
        log = record["checkpoints"]
        idx = efficient_checkpoint(log)
        names = [(job.axes["objective"], f"q{seed}", record["selected_checkpoint"])]
        if job.experiment == "E7" and job.axes["objective"] == "accuracy":
            names.append(("efficient", f"q{seed}_efficient", log[idx]["episodes"]))
        for method, name, cp in names:
            x, sample = m[name]["exact"], m[name]["sample"]
            bayes = m[name+"_bayes"]["exact"]
            yield dict(run_id=job.identifier, point=job.axes["point"], method=method,
                       seed=seed, checkpoint=cp, accuracy=x["accuracy"], compute=x["compute"],
                       communication=x["communication"], calls=x["calls"], utility=common(x),
                       sample_accuracy=sample["accuracy"], sample_utility=common(sample),
                       terminal_loss=bayes["accuracy"]-x["accuracy"],
                       decision_loss=m["dp"]["exact"]["accuracy"]-bayes["accuracy"],
                       cost_gap=.01*(x["compute"]-m["dp"]["exact"]["compute"])
                                + .02*(x["communication"]-m["dp"]["exact"]["communication"]),
                       objective_gap=m["dp"]["exact"]["utility"]-x["utility"],
                       dp_accuracy=m["dp"]["exact"]["accuracy"], dp_utility=common(m["dp"]["exact"]),
                       above_085=x["accuracy"]>.85+EPS, above_090=x["accuracy"]>.90+EPS)


def averages(rows):
    groups = defaultdict(list)
    for row in rows:
        for cohort in ("all", "replication" if row["seed"] < 5 else "additional"):
            groups[row["point"], row["method"], cohort].append(row)
    for (point, method, cohort), group in groups.items():
        fields = ("accuracy", "compute", "communication", "calls", "utility", "sample_accuracy",
                  "sample_utility", "terminal_loss", "decision_loss", "cost_gap", "objective_gap",
                  "dp_accuracy", "dp_utility")
        yield dict(point=point, method=method, cohort=cohort, n=len(group),
                   **{k: fmean(r[k] for r in group) for k in fields},
                   wins_085=sum(r["above_085"] for r in group), wins_090=sum(r["above_090"] for r in group),
                   utility_min=min(r["utility"] for r in group), utility_max=max(r["utility"] for r in group))


def horizon_rows(groups):
    for (h, g, m), r in groups.items():
        scores = {f"H{t}_V{v}": val for (t, v), val in r.items()}
        if len(scores) != 6 or any(r[t, 1]+EPS < r[t, 0] for t in (2, 3, 4)) or any(
                r[t+1, v]+EPS < r[t, v] for v in (0, 1) for t in (2, 3)):
            raise ValueError(f"Incomplete or nonmonotone E6 grid {(h,g,m)}")
        yield dict(h=h, g=g, M=m, **scores, gain_horizon=r[4, 1]-r[2, 1],
                   gain_verify=r[4, 1]-r[4, 0], gain_fourth=r[4, 1]-r[3, 1],
                   vs_085=r[4, 1]-.85, vs_090=r[4, 1]-.90)
