"""Run resumable exact evaluation, training, and paired experiments."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
import platform

import numpy as np

from .design import BASELINES, EXTENSIONS, MAIN, jobs, labels
from .learn import CHECKPOINTS, TRAIN_SEEDS, efficient_checkpoint, seeds_for, train
from .model import Config, Protocol, TaskBank, TICKS, digest, draw_tasks, random_stream, upper_bound
from .planner import Planner
from .replay import PairedLarge, bootstrap, replay, resources, sample_means
from .storage import read_json, write_arrays, write_csv, write_json


TEST_N = 20_000
VALID_N = 5_000
CAL_N = 20_000
BOOT_N = 2_000
VERSION = 2
EPS = 1e-12


def bank_path(root, config, split):
    return root / "audit" / f"{config.physical_key()}-{split}.npz"


def load_bank(root, config, split):
    with np.load(bank_path(root, config, split), allow_pickle=False) as source:
        return source["tasks"]


def prepare_bank(root, config, split, size):
    path = bank_path(root, config, split)
    if not path.is_file():
        write_arrays(path, tasks=draw_tasks(config, size, split))
    return path


def state_path(root, job, filename):
    return root / "runs" / job.identifier / filename


def frozen_policies(root, job):
    result = {}
    for seed in seeds_for(job):
        path = state_path(root, job, f"train-{seed}.npz")
        with np.load(path, allow_pickle=False) as data:
            result[f"q{seed}"] = data["selected"]
            if job.experiment == "E7" and job.axes["objective"] == "accuracy":
                log = read_json(state_path(root, job, f"train-{seed}.json"))["checkpoints"]
                result[f"q{seed}_efficient"] = data["checkpoints"][efficient_checkpoint(log)]
    return result


def training_job(root, job, seed):
    path = state_path(root, job, f"train-{seed}.npz")
    log_path = state_path(root, job, f"train-{seed}.json")
    if path.exists() and log_path.exists():
        return f"{job.identifier} seed {seed} (resumed)"
    protocol = Protocol(job.config)
    validation = TaskBank(job.config, load_bank(root, job.config, "validation"))
    policy, checkpoint, log, q, visits, snapshots = train(protocol, seed, validation)
    write_json(log_path, dict(seed=seed, selected_checkpoint=checkpoint, checkpoints=log))
    write_arrays(path, selected=policy, q_final=q, visits_final=visits, checkpoints=snapshots)
    return f"{job.identifier} seed {seed}"


def assess(root, job, include_q=False):
    filename = "final.json" if include_q else "exact.json"
    if state_path(root, job, filename).exists():
        return job.identifier
    config = job.config
    graph = Protocol(config)
    planner = Planner(graph)
    policies = {key: planner.solve(key) for key in BASELINES}
    if job.experiment == "mismatch":
        guessed = Protocol(replace(config, diagnostic_accuracy=job.axes["assumed_r"]))
        policies["assumed"] = Planner(guessed).solve()
    if include_q:
        for key, policy in frozen_policies(root, job).items():
            policies[key] = policy
            policies[f"{key}_bayes"] = planner.terminal_bayes(policy)

    audit = load_bank(root, config, "test")
    bank = TaskBank(config, audit)
    trace_codes, trace_correct, unique = [], [], {}
    policy_records = {}
    metrics = {}
    paired = PairedLarge(audit["large_u"])
    moment_records = {}
    large_levels = (config.large_accuracy,) if job.experiment != "budgets" else tuple(i/100 for i in range(75, 99))
    if job.experiment == "E6":
        large_levels = (.85, .90)
    for name, policy in policies.items():
        key = canonical(graph, policy)
        if key not in unique:
            unique[key] = len(trace_codes)
            codes, correct = replay(graph, bank, policy)
            trace_codes.append(codes)
            trace_correct.append(correct)
        index = unique[key]
        codes, correct = trace_codes[index], trace_correct[index]
        exact = planner.evaluate(policy)
        sample = sample_means(graph, codes, correct)
        k, d = resources(graph, codes)
        if sample["violations"]:
            raise RuntimeError(f"Budget violation in {job.identifier}/{name}")
        moments = paired.moments(correct, config.lambda_compute*k+config.lambda_comm*d)
        moment_records[name] = {str(a): paired.summary(moments, a, 0.) for a in large_levels}
        policy_records[name] = index
        metrics[name] = dict(exact=exact, sample=sample)

    upper = upper_bound(config)
    dp = metrics["dp"]["exact"]
    if job.axes["objective"] == "accuracy":
        if not metrics["fixed"]["exact"]["accuracy"] <= dp["accuracy"]+EPS <= upper+2*EPS:
            raise RuntimeError(f"Exact accuracy invariant failed in {job.identifier}")
    if not metrics["fixed_early"]["exact"]["utility"] <= dp["utility"]+EPS:
        raise RuntimeError(f"Exact utility invariant failed in {job.identifier}")
    oracle = {}
    if job.experiment in ("E3", "E5", "budgets"):
        free = replace(config, lambda_compute=0., lambda_comm=0.,
                       compute=6+4*config.scheduling_compute, communication=6)
        free_planner = Planner(Protocol(free))
        oracle["relaxed_protocol_accuracy"] = free_planner.evaluate(free_planner.solve())["accuracy"]
    if job.experiment == "E5":
        accuracy = Planner(Protocol(replace(config, lambda_compute=0., lambda_comm=0.)))
        oracle["accuracy_dp"] = accuracy.evaluate(accuracy.solve())["accuracy"]
    if job.experiment == "E0":
        verify_e0(job, dp)
    if job.experiment == "E1" and job.axes["variant"] == "two":
        verify_e1(job, dp, metrics)

    suffix = "final" if include_q else "exact"
    arrays = Path("runs") / job.identifier / f"{suffix}-traces.npz"
    policy_path = Path("runs") / job.identifier / f"{suffix}-policies.npz"
    write_arrays(root / arrays, code=np.array(trace_codes), correct=np.array(trace_correct))
    write_arrays(root / policy_path, **policies)
    data = dict(
        config=asdict(config), axes=job.axes, upper=upper, oracle=oracle, sample_n=len(audit),
        traces=arrays.as_posix(), frozen=policy_path.as_posix(), policy_records=policy_records,
        metrics=metrics, pairs=moment_records,
    )
    if include_q and job.experiment == "E5":
        data["learning"] = learning_summary(root, job, graph, audit, trace_codes, trace_correct,
                                            policy_records, metrics)
    write_json(state_path(root, job, filename), data)
    return job.identifier


def canonical(graph, policy):
    reachable = []
    def visit(i):
        action = int(policy[i])
        reachable.append((i, action))
        if action in graph.children[i]:
            for child in graph.children[i][action]:
                visit(child)
    visit(0)
    return tuple(reachable)


def verify_e0(job, result):
    eta, price = job.axes["eta"], job.axes["kappa"]
    expected = {
        "STOP0": .5, "A": .75-price, "DL": .95-.4*eta-2*price,
    }
    if abs(result["utility"]-max(expected.values())) > EPS or abs(result["utility"]-expected.get(result["first_action"], -1)) > EPS:
        raise RuntimeError(f"E0 closed form failed at {job.axes}")


def verify_e1(job, dp, metrics):
    p, q = job.axes["p"], job.axes["q"]
    f = .75+.20*(2*p-1)
    if (abs(metrics["fixed_early"]["exact"]["accuracy"]-f) > EPS
            or abs(dp["accuracy"]-f-.40*max(q-p, 0)) > EPS):
        raise RuntimeError(f"E1 closed form failed at {job.axes}")


def learning_summary(root, job, graph, audit, codes, correct, records, metrics):
    config = job.config
    chosen_metric = job.axes["objective"]
    large_ok = audit["large_u"] < config.large_accuracy
    large_pen = config.large_compute*config.lambda_compute + config.lambda_comm

    def samples(name):
        index = records[name]
        accuracy = correct[index].astype(float)
        k, d = resources(graph, codes[index])
        return accuracy, accuracy-k*config.lambda_compute-d*config.lambda_comm

    dp_a, dp_u = samples("dp")
    values, seeds = [], []
    metric_names = ("accuracy_vs_L", "utility_vs_L", "accuracy_dp_gap",
                    "utility_dp_gap", "terminal_loss", "remaining_decision_loss")
    for seed in TRAIN_SEEDS:
        key = f"q{seed}"
        a, u = samples(key)
        ba, bu = samples(f"{key}_bayes")
        term, remaining = (ba-a, dp_a-ba) if chosen_metric == "accuracy" else (bu-u, dp_u-bu)
        values.append(np.column_stack((a-large_ok, u-large_ok+large_pen, dp_a-a, dp_u-u, term, remaining)))
        checkpoint = read_json(state_path(root, job, f"train-{seed}.json"))["selected_checkpoint"]
        seeds.append(dict(seed=seed, checkpoint=checkpoint, **{
            name: float(v) for name, v in zip(metric_names, values[-1].mean(axis=0))
        }))
    values = np.array(values)
    if config.large_feasible:
        columns = range(len(metric_names))
    else:
        columns = range(2, len(metric_names))
        for seed in seeds:
            seed["accuracy_vs_L"] = seed["utility_vs_L"] = None
    selected = values[:, :, list(columns)]
    intervals = bootstrap(selected, random_stream(config.seed, job.identifier, "bootstrap"), BOOT_N)
    aggregate = {}
    for i, metric_index in enumerate(columns):
        name = metric_names[metric_index]
        means = selected[:, :, i].mean(axis=1)
        aggregate[name] = dict(mean=float(means.mean()), ci=intervals[i],
                               seed_min=float(means.min()), seed_max=float(means.max()))
    for suffix in ("accuracy", "utility"):
        aggregate[f"q_{suffix}_exact_mean"] = float(np.mean([
            metrics[f"q{seed}"]["exact"][suffix] for seed in TRAIN_SEEDS
        ]))
    mean_accuracy = aggregate["q_accuracy_exact_mean"]
    precision_limit = metrics["dp"]["exact"]["accuracy"] if chosen_metric == "accuracy" else None
    if config.large_feasible and precision_limit is not None:
        aggregate["classification"] = classify(config.large_accuracy, upper_bound(config),
                                                precision_limit, mean_accuracy)
    return dict(seeds=seeds, aggregate=aggregate)


def classify(large, upper, dp, learned):
    if upper <= large+EPS:
        return "information_limit"
    if dp <= large+EPS:
        return "budget_or_protocol"
    if learned <= large+EPS:
        return "learning_gap"
    return "network_ahead"


def calibration(root, job):
    config = job.config
    data = load_bank(root, config, "calibration")
    correct = np.array([data["y"] == data[x] for x in ("xa", "xb")], dtype=float)

    def empirical(mask):
        observations = correct[:, mask]
        if min(observations.std(axis=1)) == 0:
            return None
        return float(np.corrcoef(observations)[0, 1])

    a, b = config.mean+config.specialization, config.mean-config.specialization
    j = (1-config.shared_error)*a*b+config.shared_error*min(a, b)
    denominator = (a*(1-a)*b*(1-b))**.5
    h, g = job.axes["h"], job.axes["g"]
    return dict(h=h, g=g, n=len(data), theoretical_given_type=(j-a*b)/denominator if denominator else None,
                empirical_A=empirical(data["z"] == 0), empirical_B=empirical(data["z"] == 1),
                empirical_pooled=empirical(np.ones(len(data), dtype=bool)))


def check_signature(root, base):
    project = Path(__file__).resolve().parent
    names = ("model", "planner", "design", "learn", "replay", "run", "storage")
    source = digest({name: (project / f"{name}.py").read_text(encoding="utf-8") for name in names})
    config = dict(version=VERSION, base=asdict(base), test_n=TEST_N, validation_n=VALID_N,
                  calibration_n=CAL_N, bootstrap_repeats=BOOT_N, training_seeds=TRAIN_SEEDS, e7_seeds=list(range(10)),
                  checkpoints=CHECKPOINTS, source=source, python=platform.python_version(),
                  numpy=np.__version__)
    path = root / "experiment.json"
    if path.exists() and digest(read_json(path)) != digest(config):
        raise ValueError(f"Output {root} uses different source, config or runtime. Use a fresh output directory.")
    if not path.exists():
        write_json(path, config)


def execute(items, worker, workers, name):
    if not items:
        return
    total = len(items)
    print(f"{name} 0/{total}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, *args) for args in items]
        for n, future in enumerate(as_completed(futures), 1):
            result = future.result()
            if n == total or n % (1 if total <= 60 else 100) == 0:
                print(f"{name} {n}/{total} {result}", flush=True)


def run(root, base, suites, workers):
    from .tables import summarize
    check_signature(root, base)
    selected = [job for job in jobs(base) if labels(job, suites)]
    for job in selected:
        prepare_bank(root, job.config, "test", TEST_N)
        if job.experiment == "E3":
            prepare_bank(root, job.config, "calibration", CAL_N)
        if job.experiment in ("E5", "E7"):
            prepare_bank(root, job.config, "validation", VALID_N)
    execute([(root, job) for job in selected], assess, workers, "Exact and paired baselines")
    training = [job for job in selected if job.experiment in ("E5", "E7")]
    execute([(root, job, seed) for job in training for seed in seeds_for(job)], training_job,
            workers, "Q-learning")
    execute([(root, job, True) for job in training], assess, workers, "Frozen Q-learning evaluation")
    previous = read_json(root / "suites.json") if (root / "suites.json").exists() else []
    reported = [suite for suite in (*MAIN, *EXTENSIONS) if suite in set(suites) | set(previous)]
    summarize(root, base, reported)
    write_json(root / "suites.json", reported)
