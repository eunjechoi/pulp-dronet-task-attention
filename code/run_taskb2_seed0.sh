#!/bin/bash
# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request.
# Trains the revised task attention (masks after Block 2, shared Block 3 per task; sigmoid masks, seed 0)
# for RB (gamma = 1) and D+P (gamma = 8) in parallel, then evaluates both with code/eval/evaluate.py. Run from project/.
set -u
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$PROJECT/code/pulp-dronet/tiny-pulp-dronet-v3
PY=$PROJECT/venv/bin/python
OUT=$PROJECT/results/attention
mkdir -p "$OUT"

train() {  # name block depth_mult bypass
    (cd "$REPO" && $PY -W ignore training.py --gpu=0 --model_name=$1 --block_type=$2 --depth_mult=$3 --bypass=$4 \
        --attention=task_b2 --mask_mode=sigmoid --seed=0 --data_path_testing=./dataset/testing/ > "$OUT/$1_stdout.txt" 2>&1)
    echo "$(date +%T) finished $1 (exit $?)"
}

train rb_g1_taskb2_seed0 ResBlock 1.0 True &
train dwpw_g8_taskb2_seed0 Depthwise 0.125 False &
wait

for run in "rb_g1_taskb2_seed0 ResBlock 1.0 True" "dwpw_g8_taskb2_seed0 Depthwise 0.125 False"; do
    set -- $run
    $PY -W ignore "$PROJECT/code/eval/evaluate.py" --name $1 --weights code/pulp-dronet/tiny-pulp-dronet-v3/training/$1/$1_100.pth \
        --block_type $2 --depth_mult $3 --bypass $4 --attention task_b2 --mask_mode sigmoid 2>&1 | grep "RMSE" | grep -v "^  "
done
echo "$(date +%T) all done"
