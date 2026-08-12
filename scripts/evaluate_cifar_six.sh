#!/usr/bin/env bash
set -Eeuo pipefail

# Evaluate raw and EMA FID-5000 for all six CIFAR-10 runs, aggregate across
# training seeds, then generate fixed-seed EMA milestone grids.

cd "$(dirname "$0")/.."

SAMPLER=ddpm_clip_x0
SUMMARY_DIR="runs/cifar10_fid_summary_${SAMPLER}"
LOG_DIR="logs/fid_${SAMPLER}"
mkdir -p "$LOG_DIR" "$SUMMARY_DIR"

trap 'code=$?; echo "[fid-driver] FAILED: line=${LINENO}, exit=${code}" >&2; exit "$code"' ERR

if ! command -v flock >/dev/null 2>&1; then
    echo "[fid-driver] Required command 'flock' is unavailable." >&2
    exit 5
fi
exec 8>"logs/cifar_six_fid_${SAMPLER}.lock"
if ! flock -n 8; then
    echo "[fid-driver] Another six-run FID driver is already active." >&2
    exit 5
fi

if pgrep -f '[t]rain.py' >/dev/null 2>&1; then
    echo "[fid-driver] train.py is still running; refusing GPU contention." >&2
    exit 6
fi

NUM_SAMPLES=5000
BATCH_SIZE="${FID_BATCH_SIZE:-64}"
SAMPLE_SEED=314159
REAL_SEED=271828
NUM_WORKERS=4
DATA_ROOT=./data

runs=(
    cifar10_linear_s42
    cifar10_cosine_s42
    cifar10_linear_s123
    cifar10_cosine_s123
    cifar10_linear_s2026
    cifar10_cosine_s2026
)

source_files=(
    utils/__init__.py utils/checkpoint_io.py utils/experiment_logging.py
    utils/aggregate_fid.py utils/sample_checkpoints.py
    dataset.py diffusion.py evaluate.py scripts/evaluate_cifar_six.sh train.py
    schedule.py model/__init__.py model/embedding.py model/unet.py
    requirements-experiment.txt
)
for path in "${source_files[@]}"; do
    if [[ ! -f "$path" ]]; then
        echo "[fid-driver] Required transferred file is missing: ${path}" >&2
        exit 2
    fi
done
MANIFEST="evaluation-source-manifest-${SAMPLER}.sha256"
MANIFEST_DIGEST="evaluation-source-manifest-${SAMPLER}-digest.txt"
sha256sum "${source_files[@]}" > "$MANIFEST"
evaluation_digest="$(sha256sum "$MANIFEST" | awk '{print $1}')"
printf '%s\n' "$evaluation_digest" > "$MANIFEST_DIGEST"
cp "$MANIFEST" "$MANIFEST_DIGEST" "$SUMMARY_DIR/"
python -m pip freeze > "$SUMMARY_DIR/evaluation-pip-freeze.txt"
nvidia-smi > "$SUMMARY_DIR/nvidia-smi-before.txt"
echo "[fid-driver] evaluation_source_manifest_sha256=${evaluation_digest}"

free_kb="$(df -Pk . | awk 'NR==2 {print $4}')"
required_kb=$((3 * 1024 * 1024))
if (( free_kb < required_kb )); then
    echo "[fid-driver] Need at least 3 GiB free; available_kb=${free_kb}." >&2
    exit 3
fi

python - <<'PY'
import gc
import json
from pathlib import Path
import yaml
from utils.checkpoint_io import load_full_checkpoint

specs = [
    ('cifar10_linear_s42', 'linear', 42),
    ('cifar10_cosine_s42', 'cosine', 42),
    ('cifar10_linear_s123', 'linear', 123),
    ('cifar10_cosine_s123', 'cosine', 123),
    ('cifar10_linear_s2026', 'linear', 2026),
    ('cifar10_cosine_s2026', 'cosine', 2026),
]
source_hashes = set()
for run_name, schedule, seed in specs:
    run_dir = Path('runs') / run_name
    config_path = run_dir / 'config.yaml'
    environment_path = run_dir / 'environment.json'
    final_path = run_dir / 'ckpt' / 'final.pt'
    for path in (config_path, environment_path, final_path):
        assert path.exists(), f'missing required artifact: {path}'
    for epoch in (50, 100, 150, 200):
        path = run_dir / 'ckpt' / f'epoch_{epoch:03d}.pt'
        assert path.exists(), f'missing milestone checkpoint: {path}'
    cfg = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    env = json.loads(environment_path.read_text(encoding='utf-8'))
    assert cfg['dataset']['name'].lower() == 'cifar10'
    assert cfg['diffusion']['beta_schedule'] == schedule
    assert int(cfg['seed']) == seed
    assert int(cfg['training']['num_epochs']) == 200
    source_hashes.add(env.get('source_sha256'))
    checkpoint = load_full_checkpoint(final_path, map_location='cpu')
    assert checkpoint.get('epoch_complete') is True
    assert int(checkpoint.get('epoch', -1)) == 199
    assert int(checkpoint.get('global_step', -1)) == 78000
    assert int(checkpoint['config']['seed']) == seed
    del checkpoint
    gc.collect()
    print(f'[preflight] {run_name}: final + milestone checkpoints valid')
assert None not in source_hashes and len(source_hashes) == 1, (
    f'training source hashes differ: {source_hashes}'
)
print(f'[preflight] common training source_sha256={next(iter(source_hashes))}')
PY

validate_result() {
    local result_path="$1"
    local expected_weights="$2"
    python - "$result_path" "$expected_weights" \
        "$NUM_SAMPLES" "$SAMPLE_SEED" "$REAL_SEED" "$BATCH_SIZE" \
        "$SAMPLER" <<'PY'
import hashlib
import json
import math
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected_weights = sys.argv[2]
num_samples = int(sys.argv[3])
sample_seed = int(sys.argv[4])
real_seed = int(sys.argv[5])
batch_size = int(sys.argv[6])
sampler = sys.argv[7]
result = json.loads(path.read_text(encoding='utf-8'))
expected = {
    'weights': expected_weights,
    'num_samples': num_samples,
    'sample_seed': sample_seed,
    'real_seed': real_seed,
    'batch_size': batch_size,
    'sampler': sampler,
    'clip_x0': True,
}
for key, value in expected.items():
    assert result.get(key) == value, (
        f'{path}: {key}={result.get(key)!r}, expected {value!r}'
    )
assert math.isfinite(float(result['fid'])), f'{path}: non-finite FID'
indices = result.get('real_indices')
assert isinstance(indices, list) and len(indices) == num_samples
assert len(set(indices)) == num_samples
digest = hashlib.sha256(
    json.dumps(indices, separators=(',', ':')).encode('utf-8')
).hexdigest()
assert result.get('real_indices_sha256') in (None, digest)
print(f"[validate] {path}: FID={float(result['fid']):.4f}")
PY
}

run_fid() {
    local run_name="$1"
    local weights="$2"
    local result_weights="$weights"
    local extra_args=()
    if [[ "$weights" == "raw" ]]; then
        extra_args+=(--no_ema)
    else
        result_weights="EMA"
    fi

    local checkpoint="runs/${run_name}/ckpt/final.pt"
    local result="runs/${run_name}/ckpt/fid_${NUM_SAMPLES}_${result_weights}_${SAMPLER}_seed${SAMPLE_SEED}.json"
    local log_path="${LOG_DIR}/${run_name}_${weights}.log"
    if [[ ! -f "$checkpoint" ]]; then
        echo "[fid-driver] Missing final checkpoint: ${checkpoint}" >&2
        exit 4
    fi
    if [[ -f "$result" ]]; then
        validate_result "$result" "$result_weights"
        echo "[fid-driver] Valid result already exists; skipping ${run_name}/${weights}."
        return
    fi

    echo "[fid-driver] Evaluating ${run_name}/${weights}"
    python -u evaluate.py \
        --ckpt "$checkpoint" \
        --num_samples "$NUM_SAMPLES" \
        --batch_size "$BATCH_SIZE" \
        --seed "$SAMPLE_SEED" \
        --real_seed "$REAL_SEED" \
        --num_workers "$NUM_WORKERS" \
        --data_root "$DATA_ROOT" \
        "${extra_args[@]}" \
        2>&1 | tee -a "$log_path"
    validate_result "$result" "$result_weights"
}

for run_name in "${runs[@]}"; do
    run_fid "$run_name" ema
    run_fid "$run_name" raw
done

python -u -m utils.aggregate_fid \
    --runs_root runs \
    --output_dir "$SUMMARY_DIR" \
    --num_samples "$NUM_SAMPLES" \
    --sample_seed "$SAMPLE_SEED" \
    --real_seed "$REAL_SEED" \
    --batch_size "$BATCH_SIZE" \
    --sampler "$SAMPLER" \
    --evaluation_source_digest_file "$MANIFEST_DIGEST" \
    2>&1 | tee -a "$LOG_DIR/aggregate.log"

# Match the training-time periodic protocol: 16 EMA samples, fixed seed.
python -u -m utils.sample_checkpoints \
    --runs_root runs \
    --runs "${runs[@]}" \
    --epochs 50 100 150 200 \
    --weights ema \
    --num_samples 16 \
    --batch_size 16 \
    --seed 12345 \
    2>&1 | tee -a "$LOG_DIR/milestone_samples.log"

nvidia-smi > "$SUMMARY_DIR/nvidia-smi-after.txt"
echo "[fid-driver] All 12 FID evaluations, aggregation, and milestone grids completed."
