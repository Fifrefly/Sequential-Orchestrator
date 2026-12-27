#!/usr/bin/env bash
#SBATCH --job-name=si252-online-dev
#SBATCH --account=hexm
#SBATCH --partition=hexm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:00:00
set -euo pipefail
: "${PYTHON:?set the offline CUDA interpreter}" "${A4_OUTPUT:?set a new output directory}"
: "${MODEL_A:?set local A weights}" "${MODEL_B:?set local B weights}" \
    "${MODEL_C:?set local C weights}" "${MODEL_L:?set local L weights}"
: "${REV_A:?set A revision}" "${REV_B:?set B revision}" \
    "${REV_C:?set C revision}" "${REV_L:?set L revision}"
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export MODEL_A MODEL_B MODEL_C MODEL_L REV_A REV_B REV_C REV_L
args=("$A4_OUTPUT")
if [[ -n "${A4_DEV_ROOT:-}" ]]; then
    args+=(--dev-root "$A4_DEV_ROOT")
fi
date -u
exec "$PYTHON" -m orchestrator.benchmarks.llm_online_dev "${args[@]}"
