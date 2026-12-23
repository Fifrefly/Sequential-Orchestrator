#!/usr/bin/env bash
#SBATCH --job-name=si252-gsm-order
#SBATCH --account=hexm
#SBATCH --partition=hexm_l40
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=01:15:00
set -euo pipefail
export PYTHONPATH="${SLURM_SUBMIT_DIR:-$PWD}${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
source "$1/models.env"
P="$HOME/.conda/envs/crlbpt/bin/python"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$P" -m orchestrator.benchmarks.answer_order collect "$PWD"
"$P" -m orchestrator.benchmarks.answer_order score "$PWD" "$PWD"
