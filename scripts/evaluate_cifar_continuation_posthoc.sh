#!/usr/bin/env bash
set -Eeuo pipefail

# Post-hoc FID-5000 checkpoint curve after the predeclared epoch-225 result.
# These evaluations describe training dynamics; they do not replace the formal
# selected result or retroactively change the checkpoint-selection rule.
cd "$(dirname "$0")/.."

run_dir="runs/cifar10_cosine_s123_continue_e300"
formal_dir="${run_dir}/fid_formal_selected"
result_dir="${run_dir}/fid5000_posthoc_ema09999"
summary_dir="${run_dir}/fid5000_epoch_curve_ema09999"
log_dir="logs/fid5000_posthoc_ema09999"
epochs=(250 275 300)
ema_decay=0.9999

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
num_workers="${FID_NUM_WORKERS:-4}"
data_root="${DATA_ROOT:-./data}"
num_samples=5000
sample_seed=314159
real_seed=271828
sampler="ddpm_clip_x0"

# Default to the exact batch size recorded by the formal epoch-225 result.
formal_batch_size="$(python - "$formal_dir" <<'PY'
import json
import sys
from pathlib import Path
paths = sorted(Path(sys.argv[1]).glob('*_fid_5000_EMA_0.9999_ddpm_clip_x0_seed314159.json'))
assert len(paths) == 1, f'expected one formal result, found {paths}'
print(json.loads(paths[0].read_text(encoding='utf-8'))['batch_size'])
PY
)"
batch_size="${FID_BATCH_SIZE:-$formal_batch_size}"

mkdir -p "$result_dir" "$summary_dir" "$log_dir" logs
trap 'code=$?; echo "[posthoc] FAILED line=${LINENO} exit=${code}" >&2; exit "$code"' ERR

if pgrep -f '[t]rain.py' >/dev/null 2>&1; then
    echo '[posthoc] train.py is running; refusing GPU contention.' >&2
    exit 3
fi
exec 8>"logs/fid5000_posthoc_ema09999.lock"
if command -v flock >/dev/null 2>&1; then
    if ! flock -n 8; then
        echo '[posthoc] Another post-hoc FID driver is active.' >&2
        exit 4
    fi
fi

# The formal epoch-225 result must already exist and remain separate.
python - "$formal_dir" "$batch_size" <<'PY'
import json
import math
import sys
from pathlib import Path

formal_dir = Path(sys.argv[1])
expected_batch_size = int(sys.argv[2])
paths = sorted(formal_dir.glob('*_fid_5000_EMA_0.9999_ddpm_clip_x0_seed314159.json'))
assert len(paths) == 1, f'expected exactly one formal EMA-0.9999 result, found {paths}'
r = json.loads(paths[0].read_text(encoding='utf-8'))
assert r['checkpoint_epoch'] == 225
assert abs(float(r['ema_decay']) - 0.9999) <= 1e-12
assert r['num_samples'] == 5000 and r['sample_seed'] == 314159
assert r['real_seed'] == 271828 and r['sampler'] == 'ddpm_clip_x0'
assert r['batch_size'] == expected_batch_size, (
    f"formal batch_size={r['batch_size']}, requested post-hoc batch_size={expected_batch_size}"
)
assert r['clip_x0'] is True and math.isfinite(float(r['fid']))
print(f"[preflight] formal epoch-225 FID={float(r['fid']):.4f}: {paths[0]}")
PY

for epoch in "${epochs[@]}"; do
    checkpoint="${run_dir}/ckpt/epoch_$(printf '%03d' "$epoch").pt"
    if [[ ! -f "$checkpoint" ]]; then
        echo "[posthoc] Missing checkpoint: $checkpoint" >&2
        exit 5
    fi
    tag="posthoc_e$(printf '%03d' "$epoch")_ema${ema_decay}"
    result="${result_dir}/${tag}_fid_${num_samples}_EMA_${ema_decay}_${sampler}_seed${sample_seed}.json"

    if [[ -f "$result" ]]; then
        python - "$result" "$checkpoint" "$epoch" "$batch_size" <<'PY'
import json
import math
import sys
from pathlib import Path

path, checkpoint, epoch = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
expected_batch_size = int(sys.argv[4])
r = json.loads(path.read_text(encoding='utf-8'))
assert Path(r['checkpoint']).resolve() == checkpoint.resolve()
assert r['checkpoint_epoch'] == epoch
assert abs(float(r['ema_decay']) - 0.9999) <= 1e-12
assert r['num_samples'] == 5000 and r['sample_seed'] == 314159
assert r['real_seed'] == 271828 and r['sampler'] == 'ddpm_clip_x0'
assert r['batch_size'] == expected_batch_size
assert r['clip_x0'] is True and math.isfinite(float(r['fid']))
print(f"[skip] valid epoch-{epoch} post-hoc FID={float(r['fid']):.4f}")
PY
        continue
    fi

    echo "[posthoc] Evaluating epoch=${epoch}, EMA=${ema_decay}"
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
done

# Combine the untouched formal epoch-225 result and the three post-hoc results.
python - "$formal_dir" "$result_dir" "$summary_dir" <<'PY'
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

formal_dir, result_dir, summary_dir = map(Path, sys.argv[1:])
formal_paths = sorted(formal_dir.glob('*_fid_5000_EMA_0.9999_ddpm_clip_x0_seed314159.json'))
posthoc_paths = sorted(result_dir.glob('*_fid_5000_EMA_0.9999_ddpm_clip_x0_seed314159.json'))
assert len(formal_paths) == 1
assert len(posthoc_paths) == 3, f'expected 3 post-hoc results, found {posthoc_paths}'

rows = []
real_hashes = set()
batch_sizes = set()
for status, paths in [('formal_preselected', formal_paths), ('posthoc', posthoc_paths)]:
    for path in paths:
        r = json.loads(path.read_text(encoding='utf-8'))
        assert r['num_samples'] == 5000 and r['sample_seed'] == 314159
        assert r['real_seed'] == 271828 and r['sampler'] == 'ddpm_clip_x0'
        assert abs(float(r['ema_decay']) - 0.9999) <= 1e-12
        real_hashes.add(r['real_indices_sha256'])
        batch_sizes.add(int(r['batch_size']))
        rows.append({
            'epoch': int(r['checkpoint_epoch']),
            'global_step': int(r['checkpoint_global_step']),
            'ema_decay': float(r['ema_decay']),
            'fid_5000': float(r['fid']),
            'status': status,
            'checkpoint': r['checkpoint'],
            'result_json': str(path.resolve()),
        })

rows.sort(key=lambda row: row['epoch'])
assert [row['epoch'] for row in rows] == [225, 250, 275, 300]
assert len(real_hashes) == 1, f'real subsets differ: {real_hashes}'
assert len(batch_sizes) == 1, f'evaluation batch sizes differ: {batch_sizes}'
assert rows[0]['status'] == 'formal_preselected'
summary_dir.mkdir(parents=True, exist_ok=True)

fields = ['epoch', 'global_step', 'ema_decay', 'fid_5000', 'status', 'checkpoint', 'result_json']
with (summary_dir / 'fid5000_epoch_curve.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

summary = {
    'created_at': datetime.now().astimezone().isoformat(),
    'protocol': {
        'num_samples': 5000,
        'sample_seed': 314159,
        'real_seed': 271828,
        'real_indices_sha256': next(iter(real_hashes)),
        'batch_size': next(iter(batch_sizes)),
        'ema_decay': 0.9999,
        'sampler': 'ddpm_clip_x0',
    },
    'interpretation': (
        'Epoch 225 is the predeclared formal selection. Epochs 250/275/300 are '
        'post-hoc training-dynamics measurements and do not replace it.'
    ),
    'results': rows,
}
(summary_dir / 'fid5000_epoch_curve.json').write_text(
    json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8'
)

lines = [
    '# EMA 0.9999 FID-5000 across continuation checkpoints', '',
    '- Fixed sample seed: `314159`',
    '- Fixed real seed: `271828`',
    f"- Real subset SHA-256: `{next(iter(real_hashes))}`", '',
    '| Epoch | Global step | FID-5000 | Status |',
    '|---:|---:|---:|---|',
]
for row in rows:
    lines.append(
        f"| {row['epoch']} | {row['global_step']} | {row['fid_5000']:.4f} | "
        f"{row['status']} |"
    )
lines.extend([
    '',
    '> Epoch 225 remains the predeclared formal result. Epochs 250/275/300 are '
    'post-hoc measurements used only to describe the continuation trajectory.',
])
(summary_dir / 'fid5000_epoch_curve.md').write_text(
    '\n'.join(lines) + '\n', encoding='utf-8'
)
print('\n'.join(lines))
print(f"[saved] {summary_dir / 'fid5000_epoch_curve.csv'}")
print(f"[saved] {summary_dir / 'fid5000_epoch_curve.json'}")
print(f"[saved] {summary_dir / 'fid5000_epoch_curve.md'}")
PY

echo "[posthoc] Completed epoch 250/275/300 EMA-0.9999 FID-5000 curve."
