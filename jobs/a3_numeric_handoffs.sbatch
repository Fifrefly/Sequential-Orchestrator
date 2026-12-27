#!/usr/bin/env bash
#SBATCH --job-name=si252-a3-numeric
#SBATCH --account=hexm
#SBATCH --partition=hexm_l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=1
#SBATCH --mem=40G
#SBATCH --time=01:00:00
set -euo pipefail
: "${PYTHON:?set the offline interpreter}" "${A3_ROOT:?set the locked MATH dev directory}"
: "${A3_OUT:?set the output directory}" "${A3_MODELS_ENV:?set the model configuration file}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
set -a
source "$A3_MODELS_ENV"
set +a
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
"$PYTHON" -m orchestrator.benchmarks.a3_numeric_handoffs collect "$A3_ROOT" "$A3_OUT" "$@"
"$PYTHON" -m orchestrator.benchmarks.a3_numeric_handoffs score "$A3_ROOT" "$A3_OUT"
