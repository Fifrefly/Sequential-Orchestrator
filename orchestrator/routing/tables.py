"""Generate normalized analysis tables, audit coverage, and export paired task rows."""

from collections import Counter, defaultdict

import numpy as np

from .analysis import advantages, averages, checkpoint_rows, horizon_rows
from .audit import audit_frozen, check_csv
from .design import BASELINES, jobs, labels
from .learn import CHECKPOINTS, seeds_for
from .model import NAMES, Protocol, TICKS
from .run import BOOT_N, CAL_N, EPS, TEST_N, bank_path, calibration, classify, load_bank, state_path
from .storage import read_json, write_csv


def result(root, job):
    name = "final.json" if job.experiment in ("E5", "E7") else "exact.json"
    return read_json(state_path(root, job, name))


def sentence_status(delta):
    if delta > EPS:
        return "network_win"
    if delta < -EPS:
        return "large_win"
    return "tie"


def uncertainty(interval):
    if interval[0] > 0:
        return "network_win"
    if interval[1] < 0:
        return "large_win"
    return "inconclusive"


def summarize(root, base, suites, check=False):
    extra = defaultdict(list)
    horizons = defaultdict(dict)
    selected = [job for job in jobs(base) if labels(job, suites)]
    cells, policy_table, comparisons, calibration_rows = [], [], [], []
    train_table, seed_table, learning_table = [], [], []
    calibration_keys = set()
    for job in selected:
        data = result(root, job)
        config = job.config
        identity = dict(run_id=job.identifier, **job.axes)
        dp = data["metrics"]["dp"]["exact"]
        if job.experiment == "budgets" and not config.scheduling_compute:
            extra["adaptation"].append(advantages(job, data))
        if job.experiment == "E8":
            extra["asymmetry"].append(advantages(job, data))
        if job.experiment == "E6":
            key = config.specialization, config.shared_error, config.communication
            horizons[key][config.horizon, job.axes["verify"]] = dp["accuracy"]
        if job.experiment in ("E5", "E7"):
            extra[job.experiment+"_resources"].extend(checkpoint_rows(root, job, data))
        for name, pair in data["metrics"].items():
            policy_table.append(dict(
                **identity, experiment=job.experiment, policy=name, sample_n=data["sample_n"],
                trace_file=data["traces"], trace_row=data["policy_records"][name],
                audit_file=bank_path(root, config, "test").relative_to(root).as_posix(),
                **{f"exact_{k}": v for k, v in pair["exact"].items()},
                **{f"sample_{k}": v for k, v in pair["sample"].items()},
            ))
        for experiment, large_compute, accuracy in labels(job, suites):
            cell = dict(
                identity, experiment=experiment, C=config.compute, M=config.communication,
                H=config.horizon, overhead=config.scheduling_compute, A_L=accuracy,
                K_L=large_compute, D_L=1, lambda_compute=config.lambda_compute,
                lambda_comm=config.lambda_comm, prior=config.prior,
                h=config.specialization, g=config.shared_error,
                low_flip=config.low_flip, high_flip=config.high_flip,
                large_feasible=config.compute+EPS >= large_compute and config.communication >= 1,
                test_n=data["sample_n"], upper=data["upper"], dp_accuracy=dp["accuracy"],
                dp_utility=dp["utility"], dp_compute=dp["compute"], dp_communication=dp["communication"],
                dp_first=dp["first_action"],
                fixed_early_accuracy=data["metrics"]["fixed_early"]["exact"]["accuracy"],
                stop_after_expert=dp["stop_after_expert"], verify_after_expert=dp["verify_after_expert"],
                **data["oracle"],
            )
            if experiment in ("E2", "robust"):
                cell["A_L_crit"] = dp["accuracy"] if cell["large_feasible"] else None
                cell["relaxed_budget_loss"] = data["oracle"]["relaxed_protocol_accuracy"]-dp["accuracy"]
            if experiment == "mismatch":
                assumed = data["metrics"]["assumed"]["exact"]
                objective = job.axes["objective"]
                cell.update(assumed_value=assumed[objective], regret=dp[objective]-assumed[objective],
                            routing_wrong=assumed["wrong_routing_rate"],
                            routing_rate=assumed["diagnostic_routing"],
                            assumed_calls=assumed["calls"], assumed_first=assumed["first_action"],
                            assumed_call_probabilities=assumed["call_probabilities"])
            if not cell["large_feasible"]:
                cell.update(outcome="large_infeasible", loss_class="large_infeasible")
            else:
                cell["outcome"] = sentence_status(dp["accuracy"]-accuracy)
                if job.axes["objective"] == "accuracy":
                    cell["loss_class"] = classify(accuracy, data["upper"], dp["accuracy"], dp["accuracy"])
                elif data["upper"] <= accuracy+EPS:
                    cell["loss_class"] = "information_limit"
            for name, pair in data["metrics"].items():
                row = dict(run_id=job.identifier, experiment=experiment, policy=name,
                           A_L=accuracy, K_L=large_compute, test_n=data["sample_n"],
                           large_feasible=cell["large_feasible"])
                if row["large_feasible"]:
                    row.update(compare(pair["exact"], data["pairs"][name][str(accuracy)],
                                       config, large_compute, accuracy))
                else:
                    row.update(accuracy_outcome="large_infeasible", utility_outcome="large_infeasible")
                comparisons.append(row)
            cells.append(cell)
        if job.experiment == "E3" and config.physical_key() not in calibration_keys:
            calibration_rows.append(calibration(root, job))
            calibration_keys.add(config.physical_key())
        if job.experiment == "E5":
            for row in data["learning"]["seeds"]:
                seed_table.append(dict(**identity, **row))
                log = read_json(state_path(root, job, f"train-{row['seed']}.json"))
                for cp in log["checkpoints"]:
                    train_table.append(dict(**identity, seed=row["seed"],
                                            selected=cp["episodes"] == row["checkpoint"], **cp))
            for metric, value in data["learning"]["aggregate"].items():
                learning_table.append(dict(**identity, metric=metric, **(
                    value if isinstance(value, dict) else dict(value=value)
                )))
    tables = {
        "cells": cells, "policies": policy_table, "comparisons": comparisons,
        "pareto": pareto(cells), "error_correlation": calibration_rows,
        "training_curves": train_table, "learning_seeds": seed_table, "learning_summary": learning_table,
    }
    for suite in ("E5", "E7"):
        if suite in suites:
            extra[suite+"_common"] = list(averages(extra[suite+"_resources"]))
    extra["horizons"] = list(horizon_rows(horizons))
    tables.update(extra)
    for name, rows in tables.items():
        (check_csv if check else write_csv)(root / "tables" / f"{name}.csv", rows)


def compare(exact, paired, config, large_compute, accuracy):
    penalty = large_compute*config.lambda_compute+config.lambda_comm
    accuracy_delta = exact["accuracy"]-accuracy
    utility_delta = exact["utility"]-(accuracy-penalty)
    k_delta, d_delta = exact["compute"]-large_compute, exact["communication"]-1.
    network_dominates = (accuracy_delta >= -EPS and k_delta <= EPS and d_delta <= EPS
                         and (accuracy_delta > EPS or k_delta < -EPS or d_delta < -EPS))
    large_dominates = (accuracy_delta <= EPS and k_delta >= -EPS and d_delta >= -EPS
                       and (accuracy_delta < -EPS or k_delta > EPS or d_delta > EPS))
    return dict(
        exact_accuracy_delta=accuracy_delta, exact_utility_delta=utility_delta,
        large_exact_accuracy=accuracy, large_exact_utility=accuracy-penalty,
        large_exact_compute=large_compute, large_exact_communication=1,
        large_exact_calls=1, large_exact_stop_depth=1, large_violations=0,
        compute_delta=k_delta, communication_delta=d_delta,
        accuracy_outcome=sentence_status(accuracy_delta), utility_outcome=sentence_status(utility_delta),
        resource_dominance="network" if network_dominates else ("large" if large_dominates else "none"),
        sampled_accuracy_delta=paired["accuracy_difference"],
        sampled_accuracy_ci=paired["accuracy_ci"],
        sampled_utility_delta=paired["utility_difference"]+penalty,
        sampled_utility_ci=[v+penalty for v in paired["utility_ci"]],
        sampled_accuracy_evidence=uncertainty(paired["accuracy_ci"]),
        sampled_utility_evidence=uncertainty([v+penalty for v in paired["utility_ci"]]),
        large_sample_accuracy=paired["large_correct"]/paired["n"],
        network_only=paired["network_only"], large_only=paired["large_only"],
    )


def pareto(cells):
    grouped = defaultdict(dict)
    for cell in cells:
        if cell["experiment"] in ("E2", "robust"):
            key = (cell["experiment"], cell["overhead"], cell["K_L"], cell["A_L"])
            grouped[key][(cell["C"], cell["M"])] = cell
    output = []
    for (experiment, overhead, k_l, a_l), budgets in grouped.items():
        for target in (.85, .90, .95):
            for policy in ("dp", "L"):
                if policy == "dp":
                    feasible = [b for b, cell in budgets.items() if cell["dp_accuracy"]+EPS >= target]
                else:
                    feasible = [b for b in budgets if a_l+EPS >= target and b[0] >= k_l and b[1] >= 1]
                frontier = [b for b in feasible if not any(
                    o != b and o[0] <= b[0] and o[1] <= b[1] for o in feasible
                )]
                common = dict(experiment=experiment, overhead=overhead, K_L=k_l, A_L=a_l,
                              policy=policy, target=target, reachable=bool(frontier))
                for c, m in sorted(frontier):
                    cell = budgets[c, m]
                    output.append(dict(**common, C=c, M=m,
                                       actual_compute=cell["dp_compute"] if policy == "dp" else k_l,
                                       actual_communication=cell["dp_communication"] if policy == "dp" else 1,
                                       achieved=cell["dp_accuracy"] if policy == "dp" else a_l,
                                       compute_minus_L=cell["dp_compute"]-k_l if policy == "dp" and a_l+EPS >= target else None,
                                       communication_minus_L=cell["dp_communication"]-1 if policy == "dp" and a_l+EPS >= target else None))
                if not frontier:
                    output.append(common)
    return output


def verify(root, base, suites, deep=False):
    frozen_count = 0
    counts = Counter()
    logical_policy_rows = 0
    budgets = {}
    calibration_done = set()
    trains = 0
    for job in jobs(base):
        points = labels(job, suites)
        if not points:
            continue
        config = job.config
        data = result(root, job)
        graph = Protocol(config)
        audit = load_bank(root, config, "test")
        codes, correct = read_traces(root, data)
        if data["sample_n"] != TEST_N or len(audit) != TEST_N or codes.shape != correct.shape or codes.shape[1] != TEST_N:
            raise RuntimeError(f"Wrong test coverage at {job.identifier}")
        if int(codes.max()) >= 2*len(graph.states) or not np.array_equal(correct, (codes & 1) == audit["y"]):
            raise RuntimeError(f"Invalid raw record at {job.identifier}")
        if any(record["sample"]["violations"] for record in data["metrics"].values()):
            raise RuntimeError(f"Budget violation at {job.identifier}")
        for metrics in data["metrics"].values():
            sampled, exact = metrics["sample"]["accuracy"], metrics["exact"]["accuracy"]
            if abs(sampled-exact) > 6*(max(exact*(1-exact), 1/TEST_N)/TEST_N)**.5:
                raise RuntimeError(f"Accuracy replay differs by over six standard errors at {job.identifier}")
        if deep:
            audit_frozen(root, job, graph, data, audit, codes, correct)
            frozen_count += len(data["policy_records"])
        expected_policies = len(BASELINES) + (1 if job.experiment == "mismatch" else 0)
        if job.experiment in ("E5", "E7"):
            seeds = seeds_for(job)
            expected_policies += 2*len(seeds)
            if job.experiment == "E7" and job.axes["objective"] == "accuracy":
                expected_policies += 2*len(seeds)
            for seed in seeds:
                training = read_json(state_path(root, job, f"train-{seed}.json"))
                if tuple(cp["episodes"] for cp in training["checkpoints"]) != CHECKPOINTS:
                    raise RuntimeError(f"Missing Q checkpoint at {job.identifier}/{seed}")
                if any(sum(cp["root_visits"]) != cp["episodes"] for cp in training["checkpoints"]):
                    raise RuntimeError(f"Invalid root visit counts at {job.identifier}/{seed}")
                trains += 1
        if len(data["policy_records"]) != expected_policies:
            raise RuntimeError(f"Policy coverage failed at {job.identifier}")
        if job.experiment == "budgets":
            budgets[config.scheduling_compute, config.compute, config.communication] = data["metrics"]["dp"]["exact"]["accuracy"]
        if job.experiment == "E3" and config.physical_key() not in calibration_done:
            if len(load_bank(root, config, "calibration")) != CAL_N:
                raise RuntimeError(f"Wrong calibration size at {job.identifier}")
            calibration_done.add(config.physical_key())
        for suite, large_compute, _ in points:
            counts[suite] += 1
            logical_policy_rows += TEST_N*(expected_policies + int(config.compute >= large_compute and config.communication >= 1))

    for (overhead, c, m), value in budgets.items():
        for key in ((overhead, c+1, m), (overhead, c, m+1)):
            if key in budgets and budgets[key]+EPS < value:
                raise RuntimeError(f"Accuracy violates budget monotonicity at {key}")
    expected = {"E0": 483, "E1": 252, "E2": 720, "E3": 198, "E4": 416, "E5": 11,
                "mismatch": 10, "robust": 6480, "E6": 2376, "E7": 8, "E8": 36}
    if any(counts[suite] != expected[suite] for suite in suites):
        raise RuntimeError(f"Grid coverage {counts} does not match {expected}")
    if trains != 55*("E5" in suites) + 80*("E7" in suites):
        raise RuntimeError(f"Unexpected training count {trains}")
    summary = dict(cells=dict(counts), tasks_per_cell=TEST_N, logical_policy_task_rows=logical_policy_rows,
                   calibration_banks=len(calibration_done), training_runs=trains, bootstrap_repeats=BOOT_N)
    if deep:
        all_suites = read_json(root / "suites.json")
        summarize(root, base, all_suites, check=True)
        summary.update(frozen_replays=frozen_count, tables_verified=True)
    from .storage import write_json
    write_json(root / "verification.json", summary)
    return summary


def read_traces(root, data):
    with np.load(root / data["traces"], allow_pickle=False) as source:
        return source["code"], source["correct"]


def export(root, base, run_id, policy, experiment, large_accuracy, large_compute, destination):
    matches = [job for job in jobs(base) if job.identifier == run_id]
    if not matches:
        raise ValueError(f"Unknown run_id {run_id}")
    job = matches[0]
    suites = read_json(root / "suites.json")
    options = [point for point in labels(job, suites) if
               (experiment is None or point[0] == experiment)
               and (large_compute is None or point[1] == large_compute)
               and (large_accuracy is None or point[2] == large_accuracy)]
    if len(options) != 1:
        raise ValueError("Select one comparison cell using --experiment, --large-compute and --large-accuracy")
    experiment, large_compute, large_accuracy = options[0]
    data, config = result(root, job), job.config
    common = dict(run_id=run_id, experiment=experiment, policy=policy,
                  training_seed=int(policy[1:].split("_")[0]) if policy.startswith("q") else None,
                  C=config.compute, M=config.communication, H=config.horizon,
                  A_L=large_accuracy, K_L=large_compute)
    if policy == "L":
        if config.compute < large_compute or config.communication < 1:
            raise ValueError("L is infeasible in this cell")
        audit = load_bank(root, config, "test")
        correct = audit["large_u"] < large_accuracy
        rows = (dict(**common, task_id=i, correct=int(hit), prediction=int(audit["y"][i]) ^ int(not hit),
                     compute=large_compute, communication=1, actions=["L"], observations=[int(audit["y"][i]) ^ int(not hit)],
                     stop_depth=1, node_usage=[0, 0, 0, 0], large_node_compute=large_compute) for i, hit in enumerate(correct))
    else:
        codes, correct = read_traces(root, data)
        if policy not in data["policy_records"]:
            raise ValueError(f"Unknown policy {policy}")
        index = data["policy_records"][policy]
        graph = Protocol(config)
        rows = []
        for i, (code, hit) in enumerate(zip(codes[index], correct[index])):
            state = graph.states[int(code)//2]
            rows.append(dict(**common, task_id=i, correct=int(hit), prediction=int(code) % 2,
                             compute=state.spent_k/TICKS, communication=state.spent_m,
                             actions=[NAMES[a] for a, _ in state.history], observations=[o for _, o in state.history],
                             stop_depth=len(state.history), node_usage=np.subtract(config.node_compute, state.node_left).tolist(),
                             large_node_compute=0))
    write_csv(destination, rows)
