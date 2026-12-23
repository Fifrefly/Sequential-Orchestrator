"""Run offline analyses, reusing only completed suites with matching inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from . import CACHE, OUTPUT, ROOT

SUITES = {
    "theory": ["theory.csv", "conditional.csv", "local.csv"],
    "frontier": ["frontier.csv", "mixtures.csv", "equal-calls.csv"],
    "attribution": ["attribution.csv", "nodes.csv", "losses.csv", "paired.csv"],
    "feedback": ["feedback.csv", "groups.csv", "validation.csv", "items.csv.gz"],
}


def fingerprint(paths, base):
    def digest(p):
        data = p.read_bytes()
        if p.suffix != ".gz":
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    return {p.relative_to(base).as_posix(): digest(p) for p in sorted(paths)}


def sources(suite):
    source = ROOT / "orchestrator"
    files = [source / "analysis" / f"{s}.py" for s in {"__init__", "theory", suite}]
    files.extend([
        source / "__init__.py",
        source / "selection/core.py",
        source / "learning/ddqn.py",
        source / "learning/matched.py",
    ])
    if suite == "feedback":
        files.extend(
            source / "benchmarks" / f"{name}.py"
            for name in ("llm", "llm_policy", "llm_formal", "llm_evaluation",
                         "llm_learning", "terminal", "answer_order", "pilot_format")
        )
        files.append(CACHE / "reviews/joint.csv")
        root = CACHE / "llm-formal-bf16"
        for phase in ("train", "dev", "test"):
            files.extend(root / k / f"{phase}.jsonl" for k in ("manifest", "labels"))
            files.extend((root / "records" / phase).glob("*.jsonl"))
    return fingerprint(files, ROOT)


def outputs(suite, out):
    return fingerprint([out / name for name in SUITES[suite]], out)


def execute(suite, out, workers, replace=False):
    from importlib import import_module
    from importlib.metadata import version

    module = import_module(f".{suite}", __package__)
    out.mkdir(exist_ok=True, parents=True)
    filename = out / (suite + ".json")
    inputs = sources(suite)
    if filename.exists() and not replace:
        meta = json.loads(filename.read_text(encoding="utf8"))
        if inputs != meta["inputs"] or outputs(suite, out) != meta["outputs"]:
            raise ValueError(f"{suite} changed. Use a new --output directory.")
        print("Reusing verified files:", suite)
        return
    if not replace and any((out / name).exists() for name in SUITES[suite]):
        raise FileExistsError(f"Incomplete {suite}. Use a new --output directory.")
    print("Running", suite, flush=True)
    if suite == "attribution":
        module.run(out, workers)
    else:
        module.run(out)
    env = {key: version(key) for key in ("numpy", "scipy", "scikit-learn", "matplotlib")}
    meta = dict(
        suite=suite,
        python=sys.version.split()[0],
        platform=sys.platform,
        packages=env,
        inputs=inputs,
        outputs=outputs(suite, out),
    )
    filename.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", nargs="+", choices=["all", *SUITES], default=["all"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs/analysis")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--replace", action="store_true", help="regenerate selected outputs")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output.resolve() == OUTPUT.resolve():
        parser.error("Use a fresh output directory, not the archived analysis.")
    for suite in SUITES if "all" in args.suite else dict.fromkeys(args.suite):
        execute(suite, args.output, args.workers, args.replace)


if __name__ == "__main__":
    main()
