#!/usr/bin/env bash
set -Eeuo pipefail

# Resume the predeclared cosine-s123 pilot from epoch 200 to epoch 300.
cd "$(dirname "$0")/.."

source_checkpoint="runs/cifar10_cosine_s123/ckpt/epoch_200.pt"
run_dir="runs/cifar10_cosine_s123_continue_e300"
config="configs/cifar10_cosine_continue_s123.yaml"
log_path="logs/cifar10_cosine_s123_continue_e300.log"
mkdir -p logs

trap 'code=$?; echo "[continue] FAILED line=${LINENO} exit=${code}" >&2; exit "$code"' ERR
exec 8>"logs/cifar10_cosine_s123_continue_e300.lock"
if command -v flock >/dev/null 2>&1; then
    if ! flock -n 8; then
        echo '[continue] Another continuation driver is active.' >&2
        exit 3
    fi
fi
if pgrep -f '[t]rain.py' >/dev/null 2>&1; then
    echo '[continue] Another train.py process is running; refusing GPU contention.' >&2
    exit 5
fi

free_kb="$(df -Pk . | awk 'NR==2 {print $4}')"
required_kb=$((8 * 1024 * 1024))
if (( free_kb < required_kb )); then
    echo "[continue] Need at least 8 GiB free for multi-EMA checkpoints; available_kb=${free_kb}." >&2
    exit 6
fi

python - "$source_checkpoint" "$config" <<'PY'
import sys
from pathlib import Path
import yaml
from utils.checkpoint_io import load_full_checkpoint

checkpoint_path = Path(sys.argv[1])
config_path = Path(sys.argv[2])
assert checkpoint_path.exists(), f'missing source checkpoint: {checkpoint_path}'
assert config_path.exists(), f'missing continuation config: {config_path}'
checkpoint = load_full_checkpoint(checkpoint_path, map_location='cpu')
cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
assert checkpoint.get('epoch_complete') is True
assert int(checkpoint.get('epoch', -1)) == 199
assert int(checkpoint.get('global_step', -1)) == 78000
assert checkpoint['config']['model'] == cfg['model']
assert checkpoint['config']['diffusion'] == cfg['diffusion']
assert int(checkpoint['config']['seed']) == 123 == int(cfg['seed'])
assert checkpoint['config']['diffusion']['beta_schedule'] == 'cosine'
assert 'model' in checkpoint and 'optimizer' in checkpoint and 'ema' in checkpoint
print('[preflight] epoch-200 cosine-s123 source checkpoint is valid')
PY

final_checkpoint="${run_dir}/ckpt/final.pt"
if [[ -f "$final_checkpoint" ]]; then
    if python - "$final_checkpoint" <<'PY'
import sys
from utils.checkpoint_io import load_full_checkpoint
c = load_full_checkpoint(sys.argv[1], map_location='cpu')
assert c.get('epoch_complete') is True
assert int(c.get('epoch', -1)) == 299
assert int(c.get('global_step', -1)) == 117000
assert {'0.999', '0.9999'} <= set(c.get('emas', {}))
assert abs(float(c.get('ema_primary_decay')) - 0.9999) <= 1e-12
print('[skip] valid epoch-300 final checkpoint already exists')
PY
    then
        exit 0
    else
        echo '[continue] Existing final.pt is invalid; refusing to overwrite it.' >&2
        exit 4
    fi
fi

if [[ -f "${run_dir}/ckpt/last.pt" ]]; then
    resume_from="${run_dir}/ckpt/last.pt"
    echo "[continue] Resuming interrupted continuation from ${resume_from}"
else
    resume_from="$source_checkpoint"
    echo "[continue] Starting new continuation from ${resume_from}"
fi

python -u train.py \
    --config "$config" \
    --output_dir "$run_dir" \
    --resume "$resume_from" \
    2>&1 | tee -a "$log_path"

python - "$final_checkpoint" <<'PY'
import sys
from utils.checkpoint_io import load_full_checkpoint
c = load_full_checkpoint(sys.argv[1], map_location='cpu')
assert c.get('epoch_complete') is True
assert int(c.get('epoch', -1)) == 299
assert int(c.get('global_step', -1)) == 117000
assert {'0.999', '0.9999'} <= set(c.get('emas', {}))
assert c.get('ema_initialization', {}).get('0.999') is not None
assert c.get('ema_initialization', {}).get('0.9999') is not None
print('[done] epoch-300 final checkpoint and both EMA states are valid')
PY
