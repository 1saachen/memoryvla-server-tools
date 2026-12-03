#!/usr/bin/env bash
set -euo pipefail

if (( $# < 3 || $# > 4 )); then
    printf 'Usage: bash run_two_button_pipeline.sh WORK_DIR CLOSED_SINGLE_LOG_DIR NEW_LOG_DIR [EXISTING_PILOT_DIR]\n' >&2
    exit 2
fi

stage=preflight
trap 'rc=$?; if (( rc != 0 )); then printf "FAILED at %s (exit %d). See phase logs in %s.\n" "$stage" "$rc" "$3" >&2; fi' EXIT
work=$(realpath -- "$1")
old=$(realpath -- "$2")
out=$(realpath -- "$3")
pilot=${4:-}
tools=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=$(dirname -- "$work")
model_python=${MEMVLA_PYTHON:-$base/envs/memvla/bin/python}
model_repo=${MEMVLA_REPO:-$base/MemoryVLA}
layouts=${BUTTONS_TWO_LAYOUTS:-600}
workers=${BUTTONS_TWO_WORKERS:-8}
gpu_pool=${BUTTONS_GPU_POOL:-0,1,4,5,6}
run_id=$(basename -- "$out")
rlds="$work/rlds/$run_id"
single="$old/data/train"
eval_test="$work/data/center50/test"
old_checkpoints="$work/runs/$(basename -- "$old")/checkpoints"
two_dir="$out/two"
task_args=()
if [[ "${BUTTONS_PRESS_AND_RETURN:-0}" == 1 ]]; then
    task_args=(--press-and-return)
fi
extra_single_per_order=0
extra_single_args=()
if (( ${#task_args[@]} )); then
    extra_single_per_order=${BUTTONS_SINGLE_RETURNS_PER_ORDER:-200}
    if [[ ! "$extra_single_per_order" =~ ^(0|[1-9][0-9]{0,2})$ ]] || (( extra_single_per_order > 300 )); then
        printf 'BUTTONS_SINGLE_RETURNS_PER_ORDER must be between 0 and 300.\n' >&2
        exit 2
    fi
    if (( extra_single_per_order )); then
        extra_single_args=(--extra-single-returns "$out/single-returns")
    fi
fi
if [[ -n "${BUTTONS_PRESS_AND_RETURN_FROM:-}" ]]; then
    if [[ -n "$pilot" ]]; then
        printf 'Use either existing two-button demonstrations or a collection pilot.\n' >&2
        exit 2
    fi
    two_dir=$(realpath -- "$BUTTONS_PRESS_AND_RETURN_FROM")
    test -d "$two_dir"
    task_args=(--press-and-return)
fi

if [[ ! "$layouts" =~ ^[1-9][0-9]{0,2}$ || ! "$workers" =~ ^[1-9][0-9]?$ ||
      ! "$gpu_pool" =~ ^[0-9]+(,[0-9]+)*$ ]] || (( layouts < 5 || layouts > 600 )); then
    printf 'Require 5-600 layouts, a positive worker count and a comma-separated GPU pool.\n' >&2
    exit 2
fi
IFS=, read -ra gpu_ids <<< "$gpu_pool"
if (( $(printf '%s\n' "${gpu_ids[@]}" | sort -u | wc -l) < 3 )); then
    printf 'The GPU pool must contain at least three distinct devices.\n' >&2
    exit 2
fi
if [[ ! -x "$model_python" || ! -x "$(dirname -- "$model_python")/torchrun" || ! -r "$model_repo/train.py" ]]; then
    printf 'Missing MemoryVLA Python, torchrun or train.py.\n' >&2
    exit 2
fi
test -r "$old/sim.sh"
test -r "$old/collect_closed.py"
test -d "$single"
test -d "$eval_test"
shopt -s nullglob
initial=("$old_checkpoints"/step-005000-*.pt)
if (( ${#initial[@]} != 1 )) || [[ ! -s "${initial[0]}" ]]; then
    printf 'Expected one final single-button checkpoint in %s\n' "$old_checkpoints" >&2
    exit 2
fi
for sidecar in config.json dataset_statistics.json; do
    test -s "$(dirname -- "$old_checkpoints")/$sidecar"
done
for ((i=0; i<layouts; i++)); do
    printf -v fixture '%s/new_order0_episode%05d.npz' "$single" "$i"
    test -s "$fixture" || { printf 'Missing layout: %s\n' "$fixture" >&2; exit 2; }
done
mkdir -p "$out/runtime" "$out/two" "$out/workers"
exec 9>"$out/pipeline.lock"
flock -n 9
cp "$tools/"{collect_two_button_pilot,eval_closed_sequences,eval_buttons,instructions}.py "$out/runtime/"
ln -sfn "$old/collect_closed.py" "$out/runtime/collect_closed.py"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

wait_for_gpus() {
    local needed=$1 usage
    while :; do
        usage=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
        mapfile -t available < <(awk -F, -v pool=",$gpu_pool," '
            index(pool, "," ($1+0) ",") && $3+0 < 32 && $4+0 == 0 {
                gsub(/[[:space:]]/, "", $2); print $2
            }' <<< "$usage")
        if (( ${#available[@]} >= needed )); then return; fi
        sleep 60
    done
}

if [[ -z "${BUTTONS_PRESS_AND_RETURN_FROM:-}" ]]; then
    stage='five-layout pilot'
    if [[ -n "$pilot" ]]; then
        pilot=$(realpath -- "$pilot")
        if ! grep -qx 'PASS: 5 layouts, 30 verified demonstrations' "$pilot/collect.log"; then
            read -r pid < "$pilot/collect.pid"
            [[ "$pid" =~ ^[1-9][0-9]*$ ]]
            printf 'Waiting for existing pilot PID %s. Live log %s/collect.log\n' "$pid" "$pilot"
            tail --pid="$pid" -s 2 -f /dev/null
        fi
        if ! grep -qx 'PASS: 5 layouts, 30 verified demonstrations' "$pilot/collect.log"; then
            tail -n 15 "$pilot/collect.log" >&2
            exit 1
        fi
        if [[ ! -L "$out/two/pilot" ]]; then ln -s "$pilot/episodes" "$out/two/pilot"; fi
    else
        printf 'Running pilot on the first five closed-gripper layouts.\n'
        bash "$old/sim.sh" "$out/runtime/collect_two_button_pilot.py" "$single" "$out/two/pilot" \
            --layouts 5 --resume "${task_args[@]}" 2>&1 | tee "$out/pilot.log"
    fi
    pilot_episodes=("$out/two/pilot"/pair*_episode*.npz)
    test "${#pilot_episodes[@]}" = 30
    printf 'Pilot verified: 30 episodes. Target: %s two-button episodes.\n' "$((layouts * 6))"

    stage=collection
    pids=()
    stride=$(((layouts - 5 + workers - 1) / workers))
    for ((shard=0; shard<workers; shard++)); do
        start=$((5 + shard * stride))
        (( start < layouts )) || break
        count=$stride
        if (( start + count > layouts )); then count=$((layouts - start)); fi
        (
            bash "$old/sim.sh" "$out/runtime/collect_two_button_pilot.py" "$single" "$out/two/shard-$shard" \
                --start "$start" --layouts "$count" --resume --allow-skips "${task_args[@]}" 2>&1 \
                | tee "$out/workers/shard-$shard.log" \
                | awk -v shard="$shard" '/^(VERIFIED|SKIPPED|PASS|DONE)/ {print "shard " shard " " $0; fflush()}'
        ) &
        pids+=("$!")
        printf '%s\n' "$!" >"$out/workers/shard-$shard.pid"
    done
    fail=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then fail=1; fi
    done
    if (( fail )); then exit 1; fi
else
    printf 'Reusing recorded two-button demonstrations from %s.\n' "$two_dir"
fi

stage='extra single-button collection'
if (( extra_single_per_order )) && [[ ! -s "$rlds/mixture.json" ]]; then
    printf 'Recording %s independent single-button returns.\n' "$((6 * extra_single_per_order))"
    pids=()
    stride=$(((extra_single_per_order + workers - 1) / workers))
    for ((shard=0; shard<workers; shard++)); do
        start=$((shard * stride))
        (( start < extra_single_per_order )) || break
        count=$stride
        if (( start + count > extra_single_per_order )); then count=$((extra_single_per_order - start)); fi
        bash "$old/sim.sh" "$out/runtime/collect_two_button_pilot.py" "$single" "$out/single-returns/shard-$shard" \
            --single-returns --start "$start" --layouts "$count" --resume \
            >"$out/workers/single-shard-$shard.log" 2>&1 &
        pids+=("$!")
    done
    fail=0
    for pid in "${pids[@]}"; do
        if ! wait "$pid"; then fail=1; fi
    done
    if (( fail )); then exit 1; fi
    supplemental=("$out/single-returns"/*/*.npz)
    test "${#supplemental[@]}" -eq "$((6 * extra_single_per_order))"
fi

stage='RLDS export'
if [[ ! -s "$rlds/mixture.json" ]]; then
    printf 'Auditing and exporting closed-gripper single- and two-button episodes.\n'
    CUDA_VISIBLE_DEVICES='' TF_NUM_INTEROP_THREADS=3 TF_NUM_INTRAOP_THREADS=8 \
        "$model_python" -u "$tools/export_closed_sequences.py" "$single" "$two_dir" "$rlds" \
        --layouts "$layouts" "${task_args[@]}" "${extra_single_args[@]}" \
        >"$out/export.log" 2>&1
fi
test -s "$rlds/custom_finetuning/1.0.0/dataset_info.json"
if ! "$model_python" - "$rlds/mixture.json" "${task_args[0]:-}" "$((6 * extra_single_per_order))" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    mixture = json.load(stream)
return_mode = sys.argv[2] == "--press-and-return"
matches_mode = mixture.get("press_and_return", False) == return_mode
matches_returns = not return_mode or mixture.get("returns_per_button", False)
matches_count = mixture.get("extra_single_episodes", 0) == int(sys.argv[3])
sys.exit(not (matches_mode and matches_returns and matches_count))
PY
then
    printf 'Existing dataset has a different task mode or single-button count: %s\n' "$rlds" >&2
    exit 1
fi
cat "$rlds/mixture.json"
if [[ "${BUTTONS_EXPORT_ONLY:-0}" == 1 ]]; then
    printf 'RLDS READY %s\n' "$rlds"
    exit 0
fi

stage=training
checkpoints="$work/runs/$run_id/checkpoints"
final=("$checkpoints"/step-002000-*.pt)
if (( ${#final[@]} == 0 )); then
    printf 'Waiting for three idle GPUs from %s.\n' "$gpu_pool"
    wait_for_gpus 3
    gpus=$(IFS=,; printf '%s' "${available[*]:0:3}")
    printf 'Training 2000 steps from %s on %s.\n' "${initial[0]}" "$gpus"
    PATH="$(dirname -- "$model_python"):$PATH" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpus" \
        PYTHONUNBUFFERED=1 GPUS=3 GROUP_SIZE=16 MEM_LENGTH=256 DATALOADER_TYPE=stream SAVE_INTERVAL=1000 \
        bash "$tools/train.sh" "$model_repo" "$rlds" "${initial[0]}" "$work/runs" "$run_id" 2000 \
        >"$out/train.log" 2>&1
    final=("$checkpoints"/step-002000-*.pt)
fi
test "${#final[@]}" = 1
test -s "${final[0]}"
printf 'TRAINING DONE %s\n' "${final[0]}"

stage=evaluation
for label in baseline trained; do
    if [[ "$label" == baseline ]]; then checkpoint="${initial[0]}"; else checkpoint="${final[0]}"; fi
    eval_dir="$out/eval-$label"
    if [[ -s "$eval_dir/summary.json" ]]; then continue; fi
    wait_for_gpus 1
    if [[ -e "$eval_dir" ]]; then
        mv -- "$eval_dir" "$(mktemp -d "$out/eval-$label.retry.XXXXXX")/partial"
    fi
    printf 'Evaluating %s on the same held-out layouts.\n' "$label"
    bash "$old/sim.sh" "$out/runtime/eval_closed_sequences.py" --output "$eval_dir" \
        --checkpoint "$checkpoint" --test-dir "$eval_test" --model-python "$model_python" \
        --model-repo "$model_repo" --model-gpu "${available[0]}" "${task_args[@]}" 2>&1 | tee "$out/eval-$label.log"
    test -s "$eval_dir/summary.json"
done
printf 'PIPELINE DONE. Mixture: %s/mixture.json; results: %s/eval-{baseline,trained}/summary.json\n' "$rlds" "$out"
