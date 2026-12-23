#!/usr/bin/env bash
#SBATCH --job-name=si252-formal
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
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
: "${PYTHON:?set the offline interpreter}" "${CPU_PYTHON:?set the analysis interpreter}" "${FORMAL_ROOT:?set the prepared run directory}"
source "$FORMAL_ROOT/models.env"
cd "$FORMAL_ROOT"
date -u
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
case "$1" in
    train)
        "$CPU_PYTHON" -m orchestrator.benchmarks.llm_evaluation dev "$FORMAL_ROOT" > dev-summary.json
        time "$PYTHON" -m orchestrator.benchmarks.llm_formal collect "$FORMAL_ROOT" train --roles ABC
        if [[ ! -e frozen.json ]]; then
            "$CPU_PYTHON" -m orchestrator.benchmarks.llm_evaluation freeze "$FORMAL_ROOT"
        fi
        sha256sum frozen.json
        ;;
    test-first)
        test -s frozen.json
        time "$PYTHON" -m orchestrator.benchmarks.llm_formal collect "$FORMAL_ROOT" test --roles A
        time "$PYTHON" -m orchestrator.benchmarks.llm_formal collect "$FORMAL_ROOT" test --roles L
        ;;
    test-handoffs)
        test -s frozen.json
        for role in B C; do
            time "$PYTHON" -m orchestrator.benchmarks.llm_formal collect "$FORMAL_ROOT" test --roles "$role" --handoff-limit 64
        done
        "$CPU_PYTHON" -m orchestrator.benchmarks.llm_evaluation evaluate "$FORMAL_ROOT"
        ;;
    *) printf 'Unknown stage %s\n' "$1" >&2; exit 2 ;;
esac
