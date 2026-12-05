#!/bin/bash
# usage (from the repo root, with HF_HOME set):
#   sbatch -p <partition> --gres=gpu:<type>:1 cluster/confirm_wallclock.sh <gpu_label> <target> <log_root> <out_dir>
# fits the cost model, tunes the fixed baselines on the development logs in data/logs with it, and then times the rules on the same node, with 3 passes (the first is warm-up) on every 2nd prompt of <log_root>/<target name>
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 05:30:00
#SBATCH -o data/slurm/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HUB_OFFLINE=1
PY=.venv/bin/python
GPU=$1 T=$2 NAME=$(basename $2) LOGS=$3 OUT=$4
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || { echo bad gpu node $(hostname); exit 1; }
# the label names the result file, so it must match the hardware (h100p is an h100 node type)
nvidia-smi --query-gpu=name --format=csv,noheader | grep -qi "${GPU%p}" || { echo gpu is not $GPU; exit 1; }
hostname
# ties the run to the code that produced it; a run on test logs refuses code that differs from the frozen source
SRC=$(cat src/llm_serving_engine/*.py cluster/confirm_wallclock.sh scripts/*.py | sha256sum | cut -d' ' -f1)
echo source sha256 $SRC
case $LOGS in *test*)
  grep -q "^src_sha256 $SRC$" docs/research/freeze_hashes.txt || { echo source differs from the freeze; exit 1; }
  # a partly written test log folder would silently time a different prompt set
  [ "$(ls $LOGS/$NAME/*.pt | wc -l)" -eq 160 ] || { echo incomplete logs in $LOGS/$NAME; exit 1; };;
esac
mkdir -p $OUT
$PY -m llm_serving_engine.cost --target $T --dtype bfloat16 --out $OUT/cost_${GPU}_${NAME}.json | tail -12
# a node whose gpu dies after the cost fit would otherwise time the rules on cpu
$PY -c "import torch; assert torch.cuda.is_available()" || { echo gpu lost on $(hostname); exit 1; }
$PY -m llm_serving_engine.wallclock --target $T --dtype bfloat16 --logs $LOGS/$NAME --every 2 --passes 3 \
  --tune-logs data/logs/$NAME --cost $OUT/cost_${GPU}_${NAME}.json --out $OUT/wallclock_${GPU}_${NAME}.json
