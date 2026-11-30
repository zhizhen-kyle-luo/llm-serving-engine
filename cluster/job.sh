#!/bin/bash
# usage (from the repo root, with HF_HOME set to a model cache): sbatch -p <partition> --gres=gpu:<type>:1 cluster/job.sh <gpu_label> [log|logonly]
# times the three model pairs on one gpu type; "log" also checks replay (fp32) and writes acceptance logs; "logonly" skips the timing
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:30:00
#SBATCH -o data/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
GPU=$1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || { echo bad gpu node $(hostname); exit 1; }
TARGETS="${TARGETS:-Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-7B-Instruct}"
if [ "${2:-}" = "log" ] || [ "${2:-}" = "logonly" ]; then
  for T in $TARGETS; do
    # logs are fp32: in bf16, hf assisted greedy output already differs from plain greedy within a few tokens,
    # so exact replay needs fp32; timings below stay bf16, which is how models are served
    REPLAY_TARGET=$T REPLAY_DTYPE=float32 $PY -m pytest tests/test_replay_matches_hf.py -q -p no:cacheprovider 2>&1 | tail -3 || true
    $PY -m llm_serving_engine.logs --target $T --dtype float32 --out data/logs/$(basename $T)
  done
fi
[ "${2:-}" = "logonly" ] && exit 0
for T in $TARGETS; do
  $PY -m llm_serving_engine.cost --target $T --dtype bfloat16 --out data/cost/${GPU}_$(basename $T).json | tail -12
done
