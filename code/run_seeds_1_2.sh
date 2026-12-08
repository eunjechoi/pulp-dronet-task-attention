#!/bin/bash
# [CEJ-PRJ-AI] written by Claude Code (Anthropic, Claude Opus 5.5) at the author's request (2026-11-17, week 11).
# Seeds 1 and 2 of baseline, SE, task attention (7x7, sigmoid) and task_b2bn (masks after Block 2, shared Block 3
# convs, task-specific BN) for RB (gamma = 1) and D+P (gamma = 8): 16 runs, one at a time (a parallel run was
# stopped for lack of system memory on 2026-11-10). Each run is evaluated right after training. A run whose final
# weights already exist is skipped, so the script can be started again after an interruption. Run from project/.
set -u
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$PROJECT/code/pulp-dronet/tiny-pulp-dronet-v3
PY=$PROJECT/venv/bin/python
OUT=$PROJECT/results/seeds
mkdir -p "$OUT"

run() {  # name block depth_mult bypass attention seed
    local w=$REPO/training/$1/$1_100.pth
    if [ -f "$w" ]; then echo "$(date '+%m-%d %T') skip $1 (final weights exist)"; else
        rm -rf "$REPO/training/$1"  # an interrupted run starts again from the beginning
        echo "$(date '+%m-%d %T') start $1"
        (cd "$REPO" && $PY -W ignore training.py --gpu=0 --model_name=$1 --block_type=$2 --depth_mult=$3 --bypass=$4 \
            --attention=$5 --mask_mode=sigmoid --seed=$6 --data_path_testing=./dataset/testing/ > "$OUT/$1_stdout.txt" 2>&1)
        echo "$(date '+%m-%d %T') finished $1 (exit $?)"
    fi
    [ -f "$PROJECT/results/eval/$1.json" ] || $PY -W ignore "$PROJECT/code/eval/evaluate.py" --name $1 \
        --weights code/pulp-dronet/tiny-pulp-dronet-v3/training/$1/$1_100.pth --block_type $2 --depth_mult $3 \
        --bypass $4 --attention $5 --mask_mode sigmoid 2>&1 | grep "RMSE" | grep -v "^  "
}

for seed in 1 2; do
    for size in "rb_g1 ResBlock 1.0 True" "dwpw_g8 Depthwise 0.125 False"; do
        set -- $size
        run ${1}_seed$seed        $2 $3 $4 none      $seed
        run ${1}_se_seed$seed     $2 $3 $4 se        $seed
        run ${1}_task_seed$seed   $2 $3 $4 task      $seed
        run ${1}_taskb2bn_seed$seed $2 $3 $4 task_b2bn $seed
    done
done
echo "$(date '+%m-%d %T') all done"
