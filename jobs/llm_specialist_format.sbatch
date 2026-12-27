#!/usr/bin/env bash
#SBATCH --job-name=si252-math-format
#SBATCH --account=hexm
#SBATCH --partition=hexm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=00:20:00
set -euo pipefail
: "${PYTHON:?set the offline interpreter}" "${FORMAT_ROOT:?set the staged experiment directory}"
cd "$FORMAT_ROOT"
export PYTHONPATH="$FORMAT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
source "$FORMAT_ROOT/specialist.env"
nvidia-smi --query-gpu=name,memory.total --format=csv
time "$PYTHON" -m orchestrator.benchmarks.llm_specialist_format collect \
    "$FORMAT_ROOT/manifest/dev.jsonl" "$FORMAT_ROOT/records/M-explicit-system.jsonl"
