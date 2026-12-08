#!/bin/bash
# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request.
# Trains the revised task attention with task-specific BN in Block 3 (masks after Block 2, conv weights of Block 3
# shared by the tasks, BN per task; sigmoid masks, seed 0) [2026-11-10]
# for RB (gamma = 1) and then D+P (gamma = 8), one after the other (2026-11-10: the parallel run was stopped for
# lack of system memory), then evaluates both with code/eval/evaluate.py. Run from project/.
set -u
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$PROJECT/code/pulp-dronet/tiny-pulp-dronet-v3
PY=$PROJECT/venv/bin/python
OUT=$PROJECT/results/attention
mkdir -p "$OUT"

train() {  # name block depth_mult bypass
    (cd "$REPO" && $PY -W ignore training.py --gpu=0 --model_name=$1 --block_type=$2 --depth_mult=$3 --bypass=$4 \
        --attention=task_b2bn --mask_mode=sigmoid --seed=0 --data_path_testing=./dataset/testing/ > "$OUT/$1_stdout.txt" 2>&1)
    echo "$(date +%T) finished $1 (exit $?)"
}

train rb_g1_taskb2bn_seed0 ResBlock 1.0 True
train dwpw_g8_taskb2bn_seed0 Depthwise 0.125 False

for run in "rb_g1_taskb2bn_seed0 ResBlock 1.0 True" "dwpw_g8_taskb2bn_seed0 Depthwise 0.125 False"; do
    set -- $run
    $PY -W ignore "$PROJECT/code/eval/evaluate.py" --name $1 --weights code/pulp-dronet/tiny-pulp-dronet-v3/training/$1/$1_100.pth \
        --block_type $2 --depth_mult $3 --bypass $4 --attention task_b2bn --mask_mode sigmoid 2>&1 | grep "RMSE" | grep -v "^  "
done
echo "$(date +%T) all done"
