#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
    echo 'Usage: bash run_button_diagnostics.sh CHECKPOINT NEW_RUN_DIR [LAYOUT_COUNT [POLICY_SEED ...]]' >&2
    exit 2
fi

checkpoint=$(realpath -- "$1")
run_dir=$(realpath -m -- "$2")
layout_count=${3:-1}
policy_seeds=("${@:4}")
if (( ${#policy_seeds[@]} == 0 )); then policy_seeds=(47); fi
collection_seed=${BUTTONS_DIAG_COLLECTION_SEED:-20261130}
sim_python=${SIM_PYTHON:-python}
plan=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ ! -f "$checkpoint" || ! "$layout_count" =~ ^[1-9][0-9]*$ ]]; then
    echo 'Expected an existing checkpoint and a positive layout count.' >&2
    exit 2
fi
for seed in "$collection_seed" "${policy_seeds[@]}"; do
    if [[ ! "$seed" =~ ^[0-9]+$ ]]; then
        echo 'Collection and policy seeds must be nonnegative integers.' >&2
        exit 2
    fi
done
declare -A seen_seeds=()
for seed in "${policy_seeds[@]}"; do
    if [[ ! "$seed" =~ ^(0|[1-9][0-9]{0,9})$ ]] || (( seed >= 4294967296 )); then
        echo 'Policy seeds must be decimal integers in [0, 2^32).' >&2
        exit 2
    fi
    if [[ -n "${seen_seeds[$seed]+present}" ]]; then
        echo "Duplicate policy seed: $seed" >&2
        exit 2
    fi
    seen_seeds[$seed]=1
done
: "${MEMVLA_REPO:?Set MEMVLA_REPO to the upstream MemoryVLA checkout}"
: "${MEMVLA_PYTHON:?Set MEMVLA_PYTHON to its Python interpreter}"
if [[ ! -f "$MEMVLA_REPO/train.py" || ! -x "$MEMVLA_PYTHON" ]]; then
    echo 'Check MEMVLA_REPO and MEMVLA_PYTHON before collecting demonstrations.' >&2
    exit 2
fi

# A new directory keeps live and offline results on exactly the same validation fixtures.
mkdir -p -- "$(dirname -- "$run_dir")"
mkdir -- "$run_dir"
printf 'Run directory: %s\n' "$run_dir"
git -C "$plan" rev-parse HEAD > "$run_dir/tools_commit.txt"
data="$run_dir/data"
model=(--checkpoint "$checkpoint")
if [[ -n "${BUTTONS_DIAG_MODEL_GPU:-}" ]]; then model+=(--model-gpu "$BUTTONS_DIAG_MODEL_GPU"); fi

"$sim_python" -u "$plan/collect.py" --output "$data" --split val --shared-layout \
    --orders 0 2 5 --per-order "$layout_count" --seed "$collection_seed" \
    --layout-scale 0.5 --attempts 12 2>&1 | tee "$run_dir/collection.log"

"$sim_python" -u "$plan/diagnose_first_color.py" "$data" "$run_dir/first-color" \
    --orders 0 5 --layouts "$layout_count" --policy-seeds "${policy_seeds[@]}" \
    "${model[@]}" 2>&1 | tee "$run_dir/first-color.log"

"$sim_python" -u "$plan/diagnose_recovery.py" "$data" "$run_dir/recovery" \
    --orders 0 2 5 --layouts "$layout_count" --policy-seeds "${policy_seeds[@]}" \
    "${model[@]}" 2>&1 | tee "$run_dir/recovery.log"

"$sim_python" -u "$plan/compare_color_rollouts.py" --data "$data" \
    --first-color "$run_dir/first-color" --recovery "$run_dir/recovery" \
    --output "$run_dir/color-rollouts" 2>&1 | tee "$run_dir/color-rollouts.log"
