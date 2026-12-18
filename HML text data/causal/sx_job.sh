#!/bin/bash
# Generic GPU job for run r01_scaleup. Usage:
#   sbatch --job-name=<key> --time=02:00:00 sx_job.sh <script.py> [args...]
# Pinned to the designated node; one L40S per job. Stable job key = --job-name.
#SBATCH --partition=ice-gpu
#SBATCH --nodelist=atl1-1-03-004-27-0
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --output=/storage/ice1/8/3/pdhawale3/HML/logs/%x-%j.out
set -euo pipefail
cd "/storage/ice1/8/3/pdhawale3/HML/HML text data/causal"
export HF_HOME=/storage/ice1/8/3/pdhawale3/hf_cache HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export SHIFT_RUN_ID=${SHIFT_RUN_ID:-r01_scaleup}
PY=/storage/ice1/8/3/pdhawale3/envs/shift/bin/python
LEDGER="results/$SHIFT_RUN_ID/jobs/ledger.tsv"
echo -e "$(date -Iseconds)\tSTART\t${SLURM_JOB_NAME}\t${SLURM_JOB_ID}\t$*" >> "$LEDGER"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if $PY -I "$@"; then
  echo -e "$(date -Iseconds)\tOK\t${SLURM_JOB_NAME}\t${SLURM_JOB_ID}\t$*" >> "$LEDGER"
else
  rc=$?; echo -e "$(date -Iseconds)\tFAIL($rc)\t${SLURM_JOB_NAME}\t${SLURM_JOB_ID}\t$*" >> "$LEDGER"; exit $rc
fi
