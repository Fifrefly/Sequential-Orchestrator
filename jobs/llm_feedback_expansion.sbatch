#!/usr/bin/env bash
#SBATCH --job-name=si252-mmlu-round2
#SBATCH --account=hexm
#SBATCH --partition=hexm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --array=1-2%1
#SBATCH --time=01:15:00
set -euo pipefail
: "${PYTHON:?set the offline interpreter}" "${ROUND2_ROOT:?set the staged run directory}"
: "${SLURM_ARRAY_TASK_ID:?expected the wave number}"
export FORMAL_ROOT="$ROUND2_ROOT/wave$SLURM_ARRAY_TASK_ID"
cd "$ROUND2_ROOT"
exec bash "$ROUND2_ROOT/jobs/llm_formal.sbatch" dev --roles ABCL
