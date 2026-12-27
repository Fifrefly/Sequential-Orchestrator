"""Log Slurm state changes without taking any action on the jobs."""

import argparse
import subprocess
import time
from datetime import datetime, timezone

TERMINAL = {"BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
            "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", choices=["sist-ai-cluster"])
    parser.add_argument("jobs", type=int, nargs="+")
    parser.add_argument("--minutes", type=int, default=300)
    parser.add_argument("--interval", type=int, default=180)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if min(args.jobs) <= 0 or args.minutes <= 0 or args.interval <= 0:
        parser.error("positive job IDs, duration and interval required")
    ids = ",".join(str(j) for j in args.jobs)
    command = f"bash -lc 'sacct -X -nP -j {ids} --format=JobIDRaw,State,Elapsed,ExitCode'"
    deadline = time.monotonic() + 60 * args.minutes
    previous = None
    while time.monotonic() < deadline:
        states = {}
        lines = []
        try:
            result = subprocess.run(
                ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", args.host, command],
                capture_output=True, text=True, check=True, timeout=20,
            )
            for line in result.stdout.splitlines():
                job, state, _, _ = line.split("|")
                states[job] = state.split()[0].rstrip("+")
                lines.append(line)
            for job in map(str, args.jobs):
                if job not in states:
                    lines.append(f"{job}|UNREPORTED")
        except (subprocess.SubprocessError, ValueError, IndexError) as error:
            lines = [f"Read failed: {type(error).__name__}"]
        update = (states, not states, lines[0] if not states and lines else None)
        if update != previous:
            print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *lines, sep="\n",
                  flush=True)
            previous = update
        if len(states) == len(set(args.jobs)) and set(states.values()) <= TERMINAL:
            print("All watched jobs terminal. Watcher stopped.", flush=True)
            return
        if args.once:
            return
        time.sleep(max(0, min(args.interval, deadline - time.monotonic())))
    print("Time limit reached. Watcher stopped.", flush=True)


if __name__ == "__main__":
    main()
