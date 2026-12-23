#!/usr/bin/env bash
#SBATCH --job-name=si252-pilot
#SBATCH --partition=hexm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --mem=40G
set -euo pipefail
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
: "${PYTHON:?set interpreter path}" "${PILOT_DIR:?set a prepared, dedicated run directory}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
time "$PYTHON" -m orchestrator.benchmarks.llm run "$PILOT_DIR" "$@"
