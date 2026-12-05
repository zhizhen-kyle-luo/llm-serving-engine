#!/bin/bash
# usage (from the repo root, HF_HOME set): sbatch -p <partition> --gres=gpu:<type>:1 cluster/logs_test.sh
# writes fp32 acceptance logs for the held-out test prompts; resumable, so it is safe on preemptable queues
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:30:00
#SBATCH -o data/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name --format=csv,noheader || { echo bad gpu node $(hostname); exit 1; }
for T in $TARGETS; do
  .venv/bin/python -m llm_serving_engine.logs --target $T --dtype float32 --prompts prompts/test.json --out data/logs_test/$(basename $T)
done
