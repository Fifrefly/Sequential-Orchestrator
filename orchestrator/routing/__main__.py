"""Command-line entry points for the experiment and its reproducibility checks."""

from argparse import ArgumentParser
from pathlib import Path

from .design import EXTENSIONS, MAIN
from .model import Config
from .run import run
from .storage import read_json


ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "plot", "verify", "export"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, default=ROOT / "runs/routing")
        command.add_argument("--config", type=Path, default=ROOT / "configs" / "base.json")
        if name in ("run", "plot", "verify"):
            default = ["all"] if name == "run" else None
            command.add_argument("--suite", nargs="+", choices=("all", *MAIN, *EXTENSIONS), default=default)
        if name == "run":
            command.add_argument("--workers", type=int, default=8)
        if name == "verify":
            command.add_argument("--deep", action="store_true")
        if name == "export":
            command.add_argument("--run-id", required=True)
            command.add_argument("--policy", required=True)
            command.add_argument("--experiment", choices=(*MAIN, *EXTENSIONS))
            command.add_argument("--large-accuracy", type=float)
            command.add_argument("--large-compute", type=float)
            command.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    base = Config.read(args.config)
    if args.command == "export":
        from .tables import export
        export(args.output, base, args.run_id, args.policy, args.experiment,
               args.large_accuracy, args.large_compute, args.csv)
        return
    if args.suite is None:
        suites = read_json(args.output / "suites.json")
    elif "all" in args.suite:
        suites = (*MAIN, *EXTENSIONS)
    else:
        suites = args.suite
    if args.command == "run":
        if args.workers < 1:
            parser.error("--workers must be positive")
        run(args.output, base, suites, args.workers)
    elif args.command == "plot":
        from .plots import plot
        plot(args.output, suites)
    elif args.command == "verify":
        from .tables import verify
        print(verify(args.output, base, suites, deep=args.deep))


if __name__ == "__main__":
    main()
