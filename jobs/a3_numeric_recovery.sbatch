#!/usr/bin/env bash
#SBATCH --job-name=si252-a3-number
#SBATCH --account=hexm
#SBATCH --partition=hexm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=00:15:00
set -euo pipefail
: "${PYTHON:?set offline CUDA Python}" "${A3_ROOT:?set locked development manifest directory}"
: "${A3_BASELINE:?set original run cache directory}" "${A3_OUT:?set new cache directory}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
time "$PYTHON" -m orchestrator.benchmarks.a3_numeric_recovery collect "$A3_ROOT" "$A3_BASELINE" "$A3_OUT"
