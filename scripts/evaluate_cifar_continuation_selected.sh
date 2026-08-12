#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate exactly the candidate preselected by the post-continuation FID-1000 sweep.
cd "$(dirname "$0")/.."

selection="runs/cifar10_fid_screening/post_e225_e300_multi_ema/selection.json"
result_dir="runs/cifar10_cosine_s123_continue_e300/fid_formal_selected"
sample_dir="runs/cifar10_cosine_s123_continue_e300/samples_formal_selected"
log_dir="logs/fid_formal_selected"
mkdir -p "$result_dir" "$log_dir" logs

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
batch_size="${FID_BATCH_SIZE:-256}"
num_workers="${FID_NUM_WORKERS:-4}"
data_root="${DATA_ROOT:-./data}"
num_samples=5000
sample_seed=314159
real_seed=271828
sampler="ddpm_clip_x0"

trap 'code=$?; echo "[formal] FAILED line=${LINENO} exit=${code}" >&2; exit "$code"' ERR
if pgrep -f '[t]rain.py' >/dev/null 2>&1; then
    echo '[formal] train.py is running; refusing GPU contention.' >&2
    exit 3
fi
exec 8>"logs/fid_formal_selected.lock"
if command -v flock >/dev/null 2>&1; then
    if ! flock -n 8; then
        echo '[formal] Another selected-candidate evaluation is active.' >&2
        exit 4
    fi
fi

mapfile -t selected < <(python - "$selection" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
assert path.exists(), f'missing post-screen selection: {path}'
s = json.loads(path.read_text(encoding='utf-8'))
assert s['selection_rule'] == 'min_fid'
assert s['formal_gate'] is True
assert s['candidate_count'] == 8
p = s['screening_protocol']
assert p['num_samples'] == 1000 and p['sample_seed'] == 161803
assert p['real_seed'] == 141421 and p['sampler'] == 'ddpm_clip_x0'
candidate = s['selected']
checkpoint = Path(candidate['checkpoint'])
assert checkpoint.exists(), f'missing selected checkpoint: {checkpoint}'
print(checkpoint)
print(candidate['ema_decay'])
print(candidate['checkpoint_epoch'])
PY
)

checkpoint="${selected[0]}"
ema_decay="${selected[1]}"
epoch="${selected[2]}"
tag="selected_e$(printf '%03d' "$epoch")_ema${ema_decay}"
result="${result_dir}/${tag}_fid_${num_samples}_EMA_${ema_decay}_${sampler}_seed${sample_seed}.json"

if [[ -f "$result" ]]; then
    python - "$result" "$checkpoint" "$ema_decay" <<'PY'
import json
import math
import sys
from pathlib import Path
r = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
assert Path(r['checkpoint']).resolve() == Path(sys.argv[2]).resolve()
assert abs(float(r['ema_decay']) - float(sys.argv[3])) <= 1e-12
assert r['num_samples'] == 5000 and r['sample_seed'] == 314159
assert r['real_seed'] == 271828 and r['sampler'] == 'ddpm_clip_x0'
assert r['clip_x0'] is True and math.isfinite(float(r['fid']))
print(f"[skip] valid formal result already exists: FID={float(r['fid']):.4f}")
PY
else
    echo "[formal] epoch=${epoch} EMA=${ema_decay} checkpoint=${checkpoint}"
    python -u evaluate.py \
        --ckpt "$checkpoint" \
        --ema_decay "$ema_decay" \
        --num_samples "$num_samples" \
        --batch_size "$batch_size" \
        --seed "$sample_seed" \
        --real_seed "$real_seed" \
        --num_workers "$num_workers" \
        --data_root "$data_root" \
        --result_dir "$result_dir" \
        --result_tag "$tag" \
        2>&1 | tee -a "${log_dir}/${tag}.log"
fi

if [[ ! -f "${sample_dir}/grid.png" ]]; then
    python -u sample.py \
        --ckpt "$checkpoint" \
        --ema_decay "$ema_decay" \
        --num_samples 64 \
        --batch_size 64 \
        --seed 12345 \
        --output_dir "$sample_dir" \
        --save_grid \
        2>&1 | tee -a "${log_dir}/${tag}_samples.log"
fi

cp "$selection" "$result_dir/screening_selection.json"
echo "[formal] Result: $result"
echo "[formal] Grid: ${sample_dir}/grid.png"
