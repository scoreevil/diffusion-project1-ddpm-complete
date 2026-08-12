#!/usr/bin/env bash
set -Eeuo pipefail

# Run the six formal CIFAR-10 experiments sequentially on one GPU.
# Safe behavior:
# - abort on the first failed run;
# - resume only from an epoch-complete last.pt;
# - skip only a final.pt that passes completion/numerical checks;
# - refuse to overwrite an ambiguous partial run.

cd "$(dirname "$0")/.."
mkdir -p logs

trap 'code=$?; echo "[driver] FAILED: line=${LINENO}, exit=${code}" >&2; exit "$code"' ERR

if ! command -v flock >/dev/null 2>&1; then
    echo "[driver] Required command 'flock' is unavailable." >&2
    exit 5
fi
exec 9>logs/cifar_six.lock
if ! flock -n 9; then
    echo "[driver] Another CIFAR six-run driver is already active." >&2
    exit 5
fi

if ! command -v sha256sum >/dev/null 2>&1; then
    echo "[driver] Required command 'sha256sum' is unavailable." >&2
    exit 2
fi

source_files=(
    utils/__init__.py utils/checkpoint_io.py utils/experiment_logging.py
    dataset.py diffusion.py evaluate.py
    sample.py schedule.py train.py model/__init__.py model/embedding.py model/unet.py
    configs/cifar10.yaml configs/cifar10_cosine.yaml scripts/run_cifar_six.sh
    requirements-experiment.txt
)
for path in "${source_files[@]}"; do
    if [[ ! -f "$path" ]]; then
        echo "[driver] Required transferred file is missing: ${path}" >&2
        exit 2
    fi
done
sha256sum "${source_files[@]}" > server-source-manifest.sha256
source_digest="$(sha256sum server-source-manifest.sha256 | awk '{print $1}')"
printf '%s\n' "$source_digest" > server-source-manifest-digest.txt
python -m pip freeze > server-pip-freeze.txt
nvidia-smi > server-nvidia-smi-before.txt
echo "[driver] source_manifest_sha256=${source_digest}"

free_kb="$(df -Pk . | awk 'NR==2 {print $4}')"
required_kb=$((30 * 1024 * 1024))
if (( free_kb < required_kb )); then
    echo "[driver] Need at least 30 GiB free; available_kb=${free_kb}." >&2
    exit 3
fi

python - <<'PY'
import copy
from pathlib import Path
import yaml

def load(path):
    with Path(path).open(encoding='utf-8') as f:
        return yaml.safe_load(f)

linear = load('configs/cifar10.yaml')
cosine = load('configs/cifar10_cosine.yaml')
for cfg in (linear, cosine):
    assert cfg['dataset']['batch_size'] == 128
    assert cfg['training']['num_epochs'] == 200
    assert cfg['training']['sample_every'] == 0
    assert cfg['training']['ckpt_every'] == 0
    assert cfg['training']['epoch_ckpt_every'] == 50
    assert str(cfg['mixed_precision']).lower() == 'fp16'

def controlled(cfg):
    cfg = copy.deepcopy(cfg)
    cfg.pop('output_dir')
    cfg.pop('experiment')
    cfg['wandb'].pop('run_name')
    cfg.pop('diffusion')
    return cfg

assert controlled(linear) == controlled(cosine), (
    'Linear/cosine configs differ outside schedule and descriptive metadata.'
)
assert linear['diffusion']['beta_schedule'] == 'linear'
assert cosine['diffusion']['beta_schedule'] == 'cosine'
print('[preflight] Controlled config comparison passed.')
PY

validate_final() {
    local final_path="$1"
    local expected_seed="$2"
    python - "$final_path" "$expected_seed" <<'PY'
import math
import sys
import torch
from utils.checkpoint_io import load_full_checkpoint

path, expected_seed = sys.argv[1], int(sys.argv[2])
ckpt = load_full_checkpoint(path, map_location='cpu')
assert ckpt.get('epoch_complete') is True, 'final checkpoint is not epoch-complete'
assert ckpt.get('epoch') == 199, f"expected epoch 199, got {ckpt.get('epoch')}"
assert ckpt.get('global_step') == 78000, (
    f"expected 78000 steps, got {ckpt.get('global_step')}"
)
assert ckpt['config'].get('seed') == expected_seed, 'training seed mismatch'
assert ckpt['config']['training'].get('num_epochs') == 200
for group in ('model', 'ema'):
    bad = sum(
        (~torch.isfinite(value)).sum().item()
        for value in ckpt[group].values()
        if torch.is_tensor(value) and (value.is_floating_point() or value.is_complex())
    )
    assert bad == 0, f'{group} contains {bad} non-finite values'
print(f'[validate] {path}: complete and finite')
PY
}

run_one() {
    local config="$1"
    local run_name="$2"
    local seed="$3"
    local run_dir="runs/${run_name}"
    local final_path="${run_dir}/ckpt/final.pt"
    local last_path="${run_dir}/ckpt/last.pt"
    local log_path="logs/${run_name}.log"

    echo "[driver] source=${source_digest} run=${run_name} config=${config} seed=${seed}"

    if [[ -f "$final_path" ]]; then
        validate_final "$final_path" "$seed"
        cp server-source-manifest.sha256 server-source-manifest-digest.txt "$run_dir/"
        echo "[driver] ${run_name} already complete; skipping."
        return
    fi

    if [[ -f "$last_path" ]]; then
        cp server-source-manifest.sha256 server-source-manifest-digest.txt "$run_dir/"
        echo "[driver] Resuming ${run_name} from ${last_path}."
        python -u train.py \
            --config "$config" \
            --output_dir "$run_dir" \
            --seed "$seed" \
            --deterministic \
            --resume "$last_path" \
            2>&1 | tee -a "$log_path"
    elif [[ -e "${run_dir}/metrics.csv" || -d "${run_dir}/ckpt" ]]; then
        echo "[driver] Ambiguous partial run without last.pt: ${run_dir}. Refusing overwrite." >&2
        exit 4
    else
        mkdir -p "$run_dir"
        cp server-source-manifest.sha256 server-source-manifest-digest.txt "$run_dir/"
        python -u train.py \
            --config "$config" \
            --output_dir "$run_dir" \
            --seed "$seed" \
            --deterministic \
            2>&1 | tee -a "$log_path"
    fi

    validate_final "$final_path" "$seed"
}

# Blocked/interleaved order reduces schedule-versus-wall-clock confounding.
run_one configs/cifar10.yaml        cifar10_linear_s42    42
run_one configs/cifar10_cosine.yaml cifar10_cosine_s42    42
run_one configs/cifar10_cosine.yaml cifar10_cosine_s123   123
run_one configs/cifar10.yaml        cifar10_linear_s123   123
run_one configs/cifar10.yaml        cifar10_linear_s2026  2026
run_one configs/cifar10_cosine.yaml cifar10_cosine_s2026  2026

nvidia-smi > server-nvidia-smi-after.txt
echo "[driver] All six CIFAR-10 runs completed and validated."
