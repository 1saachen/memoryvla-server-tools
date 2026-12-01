#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: bash train_cogact_single.sh WORK_DIR LOG_DIR\n' >&2
    exit 2
fi

work=$(realpath -- "$1")
log_dir=$(realpath -- "$2")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
base=$(dirname -- "$work")
model_python=${MEMVLA_PYTHON:-$base/envs/memvla/bin/python}
model_repo=${MEMVLA_REPO:-$base/MemoryVLA}
train_gpus=${BUTTONS_TRAIN_GPUS:-0,1,2}
run_id=$(basename -- "$log_dir")
rlds="$work/rlds/$run_id"
pretrained="$work/pretrained/CogACT-Large"
checkpoint="$pretrained/checkpoints/CogACT-Large.pt"

if [[ ! "$train_gpus" =~ ^[0-9]+,[0-9]+,[0-9]+$ ]]; then
    printf 'BUTTONS_TRAIN_GPUS must contain three comma-separated GPU indices.\n' >&2
    exit 2
fi
test -x "$model_python"
test -f "$model_repo/train.py"
test -d "$work/data/center50/train"
test -d "$work/data/buttons-shared-20/train"
shopt -s nullglob
for order in {0..5}; do
    episodes=("$work/data/center50/train"/order"$order"_episode*.npz)
    if (( ${#episodes[@]} != 300 )); then
        printf 'Expected 300 center50 training episodes for order %s, found %s.\n' \
            "$order" "${#episodes[@]}" >&2
        exit 2
    fi
done

printf 'Run=%s\nRLDS=%s\nPreparing CogACT-Large weights.\n' "$run_id" "$rlds"
"$model_python" -u - "$pretrained" <<'PY'
import sys
from huggingface_hub import hf_hub_download

for name in ("config.json", "dataset_statistics.json", "checkpoints/CogACT-Large.pt"):
    print(f"Downloading or reusing {name}", flush=True)
    print(hf_hub_download("CogACT/CogACT-Large", name, local_dir=sys.argv[1]), flush=True)
PY

printf 'Exporting three-button demonstrations and single-button prefixes.\n'
CUDA_VISIBLE_DEVICES='' "$model_python" -u "$script_dir/export_rlds.py" \
    --source "$work/data/center50" --data-root "$rlds" --single-button-prefixes \
    --shared-single-button-source "$work/data/buttons-shared-20" --shared-train-layouts 16 \
    > "$log_dir/export.log" 2>&1
tail -n 1 "$log_dir/export.log"

printf 'Training from %s on GPUs %s.\n' "$checkpoint" "$train_gpus"
PATH="$(dirname -- "$model_python"):$PATH" PYTHONUNBUFFERED=1 \
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$train_gpus" \
    GPUS=3 DATALOADER_TYPE=stream GROUP_SIZE=16 MEM_LENGTH=256 SAVE_INTERVAL=1000 \
    bash "$script_dir/train.sh" "$model_repo" "$rlds" "$checkpoint" "$work/runs" "$run_id" 5000

for final in "$work/runs/$run_id/checkpoints"/step-005000-*.pt; do
    if [[ -s "$final" ]]; then
        printf 'Training complete. Checkpoint=%s\n' "$final"
        exit 0
    fi
done
printf 'Training exited without a step-005000 checkpoint.\n' >&2
exit 1
