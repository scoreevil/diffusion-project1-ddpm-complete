#!/usr/bin/env bash
set -Eeuo pipefail

# Interpretability experiment for cosine-s123 EMA 0.9999 at epochs 50/150/225.
# Computes the DDPM variational NLL upper bound (bpd), caches FID-compatible
# Inception-2048 features, fits one real-data PCA, and creates analysis figures.

cd "$(dirname "$0")/.."
mkdir -p logs

OUTPUT_DIR="${OUTPUT_DIR:-runs/cifar10_cosine_s123_interpretability}"
NLL_NUM_SAMPLES="${NLL_NUM_SAMPLES:-1000}"
FEATURE_NUM_SAMPLES="${FEATURE_NUM_SAMPLES:-5000}"
NLL_BATCH_SIZE="${NLL_BATCH_SIZE:-64}"
FEATURE_BATCH_SIZE="${FEATURE_BATCH_SIZE:-256}"
NUM_WORKERS="${NUM_WORKERS:-4}"
DATA_ROOT="${DATA_ROOT:-./data}"
EMA_DECAY="${EMA_DECAY:-0.9999}"
NLL_DATA_SEED="${NLL_DATA_SEED:-20260811}"
NLL_NOISE_SEED="${NLL_NOISE_SEED:-424242}"
FEATURE_REAL_SEED="${FEATURE_REAL_SEED:-271828}"
FEATURE_SAMPLE_SEED="${FEATURE_SAMPLE_SEED:-314159}"
PCA_SEED="${PCA_SEED:-123456}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

declare -A CHECKPOINTS=(
    [e050]="runs/cifar10_cosine_s123/ckpt/epoch_050.pt"
    [e150]="runs/cifar10_cosine_s123/ckpt/epoch_150.pt"
    [e225]="runs/cifar10_cosine_s123_continue_e300/ckpt/epoch_225.pt"
)
TAGS=(e050 e150 e225)

mkdir -p "$OUTPUT_DIR" "$OUTPUT_DIR/logs"
exec > >(tee -a "$OUTPUT_DIR/logs/run_nll_pca.log") 2>&1
trap 'code=$?; echo "[nll-pca] FAILED: line=${LINENO}, exit=${code}" >&2; exit "$code"' ERR

if ! command -v flock >/dev/null 2>&1; then
    echo "[nll-pca] Required command 'flock' is unavailable." >&2
    exit 5
fi
exec 7>"$OUTPUT_DIR/run_nll_pca.lock"
if ! flock -n 7; then
    echo "[nll-pca] Another NLL/PCA driver is already active." >&2
    exit 5
fi

if pgrep -f '[t]rain.py' >/dev/null 2>&1; then
    echo "[nll-pca] train.py is active; refusing GPU contention." >&2
    exit 6
fi

source_files=(
    dataset.py diffusion.py schedule.py model/__init__.py model/embedding.py model/unet.py
    utils/__init__.py utils/checkpoint_io.py utils/evaluate_vlb.py
    utils/analyze_nll_pca.py scripts/run_nll_pca_s123.sh
    requirements-experiment.txt
)
for path in "${source_files[@]}"; do
    if [[ ! -f "$path" ]]; then
        echo "[nll-pca] Missing required source file: $path" >&2
        exit 2
    fi
done
for tag in "${TAGS[@]}"; do
    if [[ ! -f "${CHECKPOINTS[$tag]}" ]]; then
        echo "[nll-pca] Missing checkpoint for $tag: ${CHECKPOINTS[$tag]}" >&2
        exit 2
    fi
done

python -m py_compile \
    dataset.py diffusion.py schedule.py model/embedding.py model/unet.py \
    utils/checkpoint_io.py utils/evaluate_vlb.py utils/analyze_nll_pca.py
python - <<'PY'
import matplotlib
import numpy
import scipy
import sklearn
import torch
import torchmetrics
print('[preflight] dependencies available')
print('[preflight] torch=', torch.__version__, 'torchmetrics=', torchmetrics.__version__)
PY

python - "${CHECKPOINTS[e050]}" "${CHECKPOINTS[e150]}" "${CHECKPOINTS[e225]}" <<'PY'
import sys
from utils.checkpoint_io import load_full_checkpoint, resolve_model_state_dict

expected_epochs = (50, 150, 225)
for path, expected_epoch in zip(sys.argv[1:], expected_epochs):
    checkpoint = load_full_checkpoint(path, map_location='cpu')
    actual_epoch = int(checkpoint.get('epoch', -1)) + 1
    assert actual_epoch == expected_epoch, (path, actual_epoch, expected_epoch)
    assert int(checkpoint['config']['seed']) == 123
    assert checkpoint['config']['diffusion']['beta_schedule'] == 'cosine'
    _, weight_type, decay = resolve_model_state_dict(
        checkpoint, use_ema=True, ema_decay=0.9999
    )
    assert abs(float(decay) - 0.9999) <= 1e-12
    print(f'[preflight] epoch={actual_epoch} weights={weight_type}: {path}')
PY

sha256sum "${source_files[@]}" > "$OUTPUT_DIR/source_manifest.sha256"
sha256sum "$OUTPUT_DIR/source_manifest.sha256" | awk '{print $1}' \
    > "$OUTPUT_DIR/source_manifest_digest.txt"
python -m pip freeze > "$OUTPUT_DIR/pip_freeze.txt"
nvidia-smi > "$OUTPUT_DIR/nvidia_smi_before.txt"

echo "[nll-pca] Stage 1/2: VLB/bpd on fixed CIFAR-10 test images"
for tag in "${TAGS[@]}"; do
    python -u -m utils.evaluate_vlb \
        --ckpt "${CHECKPOINTS[$tag]}" \
        --tag "$tag" \
        --output_dir "$OUTPUT_DIR" \
        --ema_decay "$EMA_DECAY" \
        --num_samples "$NLL_NUM_SAMPLES" \
        --batch_size "$NLL_BATCH_SIZE" \
        --num_workers "$NUM_WORKERS" \
        --data_root "$DATA_ROOT" \
        --data_seed "$NLL_DATA_SEED" \
        --noise_seed "$NLL_NOISE_SEED"
done

inception_args=()
if [[ -n "${INCEPTION_WEIGHTS:-}" ]]; then
    inception_args+=(--inception_weights "$INCEPTION_WEIGHTS")
elif [[ -f weights-inception-2015-12-05-6726825d.pth ]]; then
    inception_args+=(--inception_weights weights-inception-2015-12-05-6726825d.pth)
fi

echo "[nll-pca] Stage 2/2: shared Inception-feature PCA and figures"
python -u -m utils.analyze_nll_pca \
    --checkpoint "e050=${CHECKPOINTS[e050]}" \
    --checkpoint "e150=${CHECKPOINTS[e150]}" \
    --checkpoint "e225=${CHECKPOINTS[e225]}" \
    --output_dir "$OUTPUT_DIR" \
    --data_root "$DATA_ROOT" \
    --ema_decay "$EMA_DECAY" \
    --num_samples "$FEATURE_NUM_SAMPLES" \
    --batch_size "$FEATURE_BATCH_SIZE" \
    --num_workers "$NUM_WORKERS" \
    --real_seed "$FEATURE_REAL_SEED" \
    --sample_seed "$FEATURE_SAMPLE_SEED" \
    --pca_seed "$PCA_SEED" \
    "${inception_args[@]}"

nvidia-smi > "$OUTPUT_DIR/nvidia_smi_after.txt"
echo "[nll-pca] Complete. Read: $OUTPUT_DIR/analysis.md"
