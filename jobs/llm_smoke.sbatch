#!/usr/bin/env bash
#SBATCH --job-name=si252-smoke
#SBATCH --account=hexm
#SBATCH --partition=hexm_l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:18:00
set -euo pipefail
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
: "${PYTHON:?set the offline interpreter}" "${FORMAL_ROOT:?set the prepared run directory}"
source "$FORMAL_ROOT/models.env"
cd "$FORMAL_ROOT"
sha256sum -c SHA256SUMS
sha256sum -c code-SHA256SUMS
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
time "$PYTHON" -m orchestrator.benchmarks.llm_smoke "$FORMAL_ROOT" "$FORMAL_ROOT/smoke"
