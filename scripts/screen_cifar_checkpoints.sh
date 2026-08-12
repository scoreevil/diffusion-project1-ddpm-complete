#!/usr/bin/env bash
set -Eeuo pipefail

# Fixed FID-1000 screening. Usage:
#   bash scripts/screen_cifar_checkpoints.sh pre
#   bash scripts/screen_cifar_checkpoints.sh post

cd "$(dirname "$0")/.."
phase="${1:-}"
case "$phase" in
    pre)
        run_name="cifar10_cosine_s123"
        epochs=(150 200)
        ema_decays=(0.9999)
        expected_count=2
        selector_extra=()
        results_dir="runs/cifar10_fid_screening/pre_e150_e200"
        ;;
    post)
        run_name="cifar10_cosine_s123_continue_e300"
        epochs=(225 250 275 300)
        ema_decays=(0.999 0.9999)
        expected_count=8
        selector_extra=(--formal_gate)
        results_dir="runs/cifar10_fid_screening/post_e225_e300_multi_ema"
        ;;
    *)
        echo "usage: bash scripts/screen_cifar_checkpoints.sh {pre|post}" >&2
        exit 2
        ;;
esac

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
batch_size="${FID_BATCH_SIZE:-256}"
num_samples=1000
sample_seed=161803
real_seed=141421
num_workers="${FID_NUM_WORKERS:-4}"
data_root="${DATA_ROOT:-./data}"
sampler="ddpm_clip_x0"
log_dir="logs/fid_screening_${phase}"
mkdir -p "$results_dir" "$log_dir" logs

trap 'code=$?; echo "[screen] FAILED phase='"$phase"' line=${LINENO} exit=${code}" >&2; exit "$code"' ERR
if pgrep -f '[t]rain.py' >/dev/null 2>&1; then
    echo '[screen] train.py is running; refusing GPU contention.' >&2
    exit 3
fi

exec 8>"logs/fid_screening_${phase}.lock"
if command -v flock >/dev/null 2>&1; then
    if ! flock -n 8; then
        echo "[screen] Another ${phase} screening process is active." >&2
        exit 4
    fi
fi

for epoch in "${epochs[@]}"; do
    checkpoint="runs/${run_name}/ckpt/epoch_$(printf '%03d' "$epoch").pt"
    if [[ ! -f "$checkpoint" ]]; then
        echo "[screen] Missing checkpoint: $checkpoint" >&2
        exit 5
    fi
    for ema_decay in "${ema_decays[@]}"; do
        tag="${run_name}_e$(printf '%03d' "$epoch")_ema${ema_decay}"
        result="${results_dir}/${tag}_fid_${num_samples}_EMA_${ema_decay}_${sampler}_seed${sample_seed}.json"
        if [[ -f "$result" ]]; then
            python - "$result" "$checkpoint" "$ema_decay" <<'PY'
import json
import math
import sys
from pathlib import Path

result_path, checkpoint, decay = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
r = json.loads(result_path.read_text(encoding='utf-8'))
assert Path(r['checkpoint']).resolve() == checkpoint.resolve()
assert abs(float(r['ema_decay']) - decay) <= 1e-12
assert r['num_samples'] == 1000 and r['sample_seed'] == 161803
assert r['real_seed'] == 141421 and r['sampler'] == 'ddpm_clip_x0'
assert r['clip_x0'] is True and math.isfinite(float(r['fid']))
print(f"[skip] valid {result_path}: FID={float(r['fid']):.4f}")
PY
            continue
        fi

        echo "[screen] phase=${phase} epoch=${epoch} EMA=${ema_decay}"
        python -u evaluate.py \
            --ckpt "$checkpoint" \
            --ema_decay "$ema_decay" \
            --num_samples "$num_samples" \
            --batch_size "$batch_size" \
            --seed "$sample_seed" \
            --real_seed "$real_seed" \
            --num_workers "$num_workers" \
            --data_root "$data_root" \
            --result_dir "$results_dir" \
            --result_tag "$tag" \
            2>&1 | tee -a "${log_dir}/${tag}.log"
    done
done

python -u -m utils.select_fid_checkpoint \
    --results_dir "$results_dir" \
    --expected_count "$expected_count" \
    --num_samples "$num_samples" \
    --sample_seed "$sample_seed" \
    --real_seed "$real_seed" \
    --sampler "$sampler" \
    "${selector_extra[@]}" \
    2>&1 | tee -a "${log_dir}/selection.log"

echo "[screen] Completed ${phase}; summary: ${results_dir}/screening_summary.md"
