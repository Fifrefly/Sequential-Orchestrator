#!/usr/bin/env bash
#SBATCH --job-name=si252-numeric-dev
#SBATCH --account=hexm
#SBATCH --partition=hexm_l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=01:45:00
set -euo pipefail
: "${PYTHON:?set offline CUDA Python}" "${NUM_ROOT:?set locked development directory}"
: "${NUM_OUT:?set fresh cache directory}" "${NUM_MODELS_ENV:?set pinned models env file}"
: "${NUM_PROTOCOL:?set experiment module}"
case "$NUM_PROTOCOL" in a3_replication|a1_native) ;; *) exit 2 ;; esac
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
set -a
source "$NUM_MODELS_ENV"
if [[ "$NUM_PROTOCOL" == a1_native ]]; then
    : "${NUM_SPEC_ENV:?set pinned math model env file}"
    source "$NUM_SPEC_ENV"
fi
set +a
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
export NO_PROXY='*' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
test ! -e "$NUM_ROOT/labels"
test ! -e "$NUM_ROOT/labels.sha256"
sha256sum -c source.sha256
nvidia-smi --query-gpu=name,memory.total --format=csv
time "$PYTHON" -m "orchestrator.benchmarks.$NUM_PROTOCOL" collect "$NUM_ROOT" "$NUM_OUT"
