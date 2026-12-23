#!/usr/bin/env bash
#SBATCH --job-name=si252-online
#SBATCH --account=hexm
#SBATCH --partition=hexm_l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
set -euo pipefail
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
: "${PYTHON:?set the offline interpreter}" "${FORMAL_ROOT:?set the prepared run directory}"
source "$FORMAL_ROOT/models.env"
cd "$FORMAL_ROOT"
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
time "$PYTHON" -m orchestrator.benchmarks.llm_online "$FORMAL_ROOT"
