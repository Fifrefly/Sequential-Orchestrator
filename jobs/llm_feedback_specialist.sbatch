#!/usr/bin/env bash
#SBATCH --job-name=si252-math-specialist
#SBATCH --account=hexm
#SBATCH --partition=hexm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=0-2%1
#SBATCH --time=01:00:00
set -euo pipefail
: "${PYTHON:?set the offline interpreter}" "${ROUND2_ROOT:?set the staged run directory}"
: "${SLURM_ARRAY_TASK_ID:?expected the wave number}"
export FORMAL_ROOT="$ROUND2_ROOT/specialist$SLURM_ARRAY_TASK_ID"
cd "$ROUND2_ROOT"
export PYTHONPATH="$ROUND2_ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
source "$ROUND2_ROOT/specialist.env"
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
time "$PYTHON" -c 'import os; from pathlib import Path; from orchestrator.benchmarks.llm_formal import collect; collect(Path(os.environ["FORMAL_ROOT"]), "dev", "M", 0)'
if [[ "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
    "$PYTHON" - "$FORMAL_ROOT" <<'PY'
from pathlib import Path
import sys

from orchestrator.benchmarks.llm import read

root = Path(sys.argv[1])
items = {row["uid"] for row in read(root / "manifest/dev.jsonl")}
rows = list(read(root / "records/dev/M.jsonl"))
parsed = sum(row["answer"] is not None for row in rows)
if len(rows) != 56 or {row["uid"] for row in rows} != items or parsed < 45:
    raise SystemExit(f"Specialist smoke failed: {len(rows)} rows, {parsed}/56 parseable")
print(f"Specialist smoke passed: {parsed}/56 parseable")
PY
fi
