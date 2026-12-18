#!/bin/bash
# Generic GPU job for run r01_scaleup. Usage:
#   sbatch --job-name=<key> --time=02:00:00 sx_job.sh <script.py> [args...]
# One GPU per job on whichever acceptable node frees first (researcher OK'd unpinned jobs 2026-12-17).
# coc-gpu has PriorityTier 10 vs ice-gpu 2. Accepted types have native bf16 and >= 40 GB:
# A100 (40/80 GB), H100, H200, L40S, A40. Excluded: V100/RTX6000 (no native bf16), MI210/R9700 (AMD).
# The exact GPU is recorded per job by shiftlib.env_info(). Stable job key = --job-name.
#SBATCH --partition=coc-gpu,ice-gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu-a100|gpu-h100|gpu-h200|gpu-l40s|gpu-a40
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/storage/ice1/8/3/pdhawale3/HML/logs/%x-%j.out
set -euo pipefail
cd "/storage/ice1/8/3/pdhawale3/HML/HML text data/causal"
export HF_HOME=/storage/ice1/8/3/pdhawale3/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SHIFT_RUN_ID=${SHIFT_RUN_ID:-r01_scaleup}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/storage/ice1/8/3/pdhawale3/envs/shift/bin/python
LEDGER="results/$SHIFT_RUN_ID/jobs/ledger.tsv"
echo -e "$(date -Iseconds)\tSTART\t${SLURM_JOB_NAME}\t${SLURM_JOB_ID}\t$*" >> "$LEDGER"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if $PY -I "$@"; then
  echo -e "$(date -Iseconds)\tOK\t${SLURM_JOB_NAME}\t${SLURM_JOB_ID}\t$*" >> "$LEDGER"
else
  rc=$?; echo -e "$(date -Iseconds)\tFAIL($rc)\t${SLURM_JOB_NAME}\t${SLURM_JOB_ID}\t$*" >> "$LEDGER"; exit $rc
fi
