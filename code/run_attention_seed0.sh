#!/bin/bash
# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request.
# Trains the four attention variants with seed 0 (two runs at a time on one GPU),
# then evaluates them with code/eval/evaluate.py. Run from project/.
set -u
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$PROJECT/code/pulp-dronet/tiny-pulp-dronet-v3
PY=$PROJECT/venv/bin/python
OUT=$PROJECT/results/attention
mkdir -p "$OUT"

train() {  # name block depth_mult bypass attention
    (cd "$REPO" && $PY -W ignore training.py --gpu=0 --model_name=$1 --block_type=$2 --depth_mult=$3 --bypass=$4 \
        --attention=$5 --seed=0 --data_path_testing=./dataset/testing/ > "$OUT/$1_stdout.txt" 2>&1)
    echo "$(date +%T) finished $1 (exit $?)"
}

# chain 1: SE, chain 2: task attention; each chain runs RB then Tiny
(train rb_g1_se_seed0 ResBlock 1.0 True se;   train dwpw_g8_se_seed0 Depthwise 0.125 False se) &
(train rb_g1_task_seed0 ResBlock 1.0 True task; train dwpw_g8_task_seed0 Depthwise 0.125 False task) &
wait

for run in "rb_g1_se_seed0 ResBlock 1.0 True se" "rb_g1_task_seed0 ResBlock 1.0 True task" \
           "dwpw_g8_se_seed0 Depthwise 0.125 False se" "dwpw_g8_task_seed0 Depthwise 0.125 False task"; do
    set -- $run
    $PY -W ignore "$PROJECT/code/eval/evaluate.py" --name $1 --weights code/pulp-dronet/tiny-pulp-dronet-v3/training/$1/$1_100.pth \
        --block_type $2 --depth_mult $3 --bypass $4 --attention $5 2>&1 | grep "RMSE" | grep -v "^  "
done
echo "$(date +%T) all done"
