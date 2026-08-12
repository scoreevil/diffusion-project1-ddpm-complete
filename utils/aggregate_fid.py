"""Aggregate fixed-protocol FID results from six CIFAR-10 training runs."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import statistics
from datetime import datetime
from pathlib import Path

import torch
import yaml

from diffusion import SAMPLER_NAME


RUNS = [
    ('linear', 42, 'cifar10_linear_s42'),
    ('cosine', 42, 'cifar10_cosine_s42'),
    ('linear', 123, 'cifar10_linear_s123'),
    ('cosine', 123, 'cifar10_cosine_s123'),
    ('linear', 2026, 'cifar10_linear_s2026'),
    ('cosine', 2026, 'cifar10_cosine_s2026'),
]
WEIGHTS = [('raw', 'raw'), ('ema', 'EMA')]


def read_json(path: Path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def write_csv(path: Path, rows, fieldnames):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def package_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs_root', type=Path, default=Path('runs'))
    parser.add_argument('--output_dir', type=Path,
                        default=Path(
                            f'runs/cifar10_fid_summary_{SAMPLER_NAME}'
                        ))
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--sample_seed', type=int, default=314159)
    parser.add_argument('--real_seed', type=int, default=271828)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--sampler', type=str, default=SAMPLER_NAME)
    parser.add_argument('--evaluation_source_digest_file', type=Path,
                        default=Path('evaluation-source-manifest-digest.txt'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    individual = []
    canonical_real_indices = None
    canonical_real_hash = None
    training_source_hashes = set()

    for schedule, training_seed, run_name in RUNS:
        run_dir = args.runs_root / run_name
        config_path = run_dir / 'config.yaml'
        environment_path = run_dir / 'environment.json'
        if not config_path.exists() or not environment_path.exists():
            raise FileNotFoundError(f'Missing config/environment in {run_dir}')

        with config_path.open(encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        env = read_json(environment_path)
        if cfg['dataset']['name'].lower() != 'cifar10':
            raise ValueError(f'{run_name}: expected CIFAR-10')
        if cfg['diffusion']['beta_schedule'] != schedule:
            raise ValueError(f'{run_name}: schedule mismatch')
        if int(cfg['seed']) != training_seed:
            raise ValueError(f'{run_name}: training seed mismatch')
        if int(cfg['training']['num_epochs']) != 200:
            raise ValueError(f'{run_name}: expected 200 epochs')
        source_hash = env.get('source_sha256')
        if not source_hash:
            raise ValueError(f'{run_name}: missing training source_sha256')
        training_source_hashes.add(source_hash)

        for weight_key, result_weight in WEIGHTS:
            result_path = (
                run_dir / 'ckpt' /
                f'fid_{args.num_samples}_{result_weight}_{args.sampler}_'
                f'seed{args.sample_seed}.json'
            )
            if not result_path.exists():
                raise FileNotFoundError(result_path)
            result = read_json(result_path)
            fid = float(result['fid'])
            if not math.isfinite(fid):
                raise ValueError(f'{result_path}: non-finite FID')
            expected = {
                'num_samples': args.num_samples,
                'weights': result_weight,
                'sample_seed': args.sample_seed,
                'real_seed': args.real_seed,
                'batch_size': args.batch_size,
                'sampler': args.sampler,
                'clip_x0': True,
            }
            for key, value in expected.items():
                if result.get(key) != value:
                    raise ValueError(
                        f'{result_path}: {key}={result.get(key)!r}, expected {value!r}'
                    )
            real_indices = result.get('real_indices')
            if not isinstance(real_indices, list) or len(real_indices) != args.num_samples:
                raise ValueError(f'{result_path}: invalid real_indices')
            if len(set(real_indices)) != args.num_samples:
                raise ValueError(f'{result_path}: duplicate real indices')
            real_hash = hashlib.sha256(
                json.dumps(real_indices, separators=(',', ':')).encode('utf-8')
            ).hexdigest()
            if result.get('real_indices_sha256') not in (None, real_hash):
                raise ValueError(f'{result_path}: real_indices_sha256 mismatch')
            if canonical_real_indices is None:
                canonical_real_indices = real_indices
                canonical_real_hash = real_hash
            elif real_indices != canonical_real_indices:
                raise ValueError(
                    f'{result_path}: real subset differs from another FID evaluation'
                )

            individual.append({
                'run_name': run_name,
                'schedule': schedule,
                'training_seed': training_seed,
                'weights': weight_key,
                'sampler': args.sampler,
                'fid_5000': fid,
                'sample_seed': args.sample_seed,
                'real_seed': args.real_seed,
                'real_indices_sha256': real_hash,
                'training_source_sha256': source_hash,
                'elapsed_sec': result.get('elapsed_sec', ''),
                'result_json': str(result_path),
            })

    if len(training_source_hashes) != 1:
        raise ValueError(
            f'Training source hashes differ across runs: {sorted(training_source_hashes)}'
        )

    summary = []
    for schedule in ('linear', 'cosine'):
        for weight_key, _ in WEIGHTS:
            values = [
                row['fid_5000'] for row in individual
                if row['schedule'] == schedule and row['weights'] == weight_key
            ]
            if len(values) != 3:
                raise ValueError(f'{schedule}/{weight_key}: expected 3 seeds')
            summary.append({
                'schedule': schedule,
                'weights': weight_key,
                'n_training_seeds': len(values),
                'mean_fid_5000': statistics.mean(values),
                'std_fid_5000_ddof1': statistics.stdev(values),
                'min_fid_5000': min(values),
                'max_fid_5000': max(values),
            })

    paired = []
    by_key = {
        (row['schedule'], row['training_seed'], row['weights']): row['fid_5000']
        for row in individual
    }
    for schedule in ('linear', 'cosine'):
        for training_seed in (42, 123, 2026):
            raw = by_key[(schedule, training_seed, 'raw')]
            ema = by_key[(schedule, training_seed, 'ema')]
            paired.append({
                'schedule': schedule,
                'training_seed': training_seed,
                'raw_fid_5000': raw,
                'ema_fid_5000': ema,
                'raw_minus_ema': raw - ema,
            })

    write_csv(args.output_dir / 'fid_individual.csv', individual,
              list(individual[0].keys()))
    write_csv(args.output_dir / 'fid_summary.csv', summary,
              list(summary[0].keys()))
    write_csv(args.output_dir / 'fid_paired_raw_ema.csv', paired,
              list(paired[0].keys()))

    evaluation_source_sha256 = None
    if args.evaluation_source_digest_file.exists():
        evaluation_source_sha256 = (
            args.evaluation_source_digest_file.read_text(encoding='utf-8').strip()
        )
    environment = {
        'created_at': datetime.now().astimezone().isoformat(),
        'python_platform': platform.platform(),
        'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'torchmetrics': package_version('torchmetrics'),
        'torch_fidelity': package_version('torch-fidelity'),
        'evaluation_source_manifest_sha256': evaluation_source_sha256,
        'training_source_sha256': next(iter(training_source_hashes)),
        'real_indices_sha256': canonical_real_hash,
    }
    (args.output_dir / 'evaluation_environment.json').write_text(
        json.dumps(environment, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    payload = {
        'protocol': {
            'num_samples': args.num_samples,
            'sample_seed': args.sample_seed,
            'real_seed': args.real_seed,
            'batch_size': args.batch_size,
            'sampler': args.sampler,
            'clip_x0': True,
            'feature': 2048,
            'std_ddof': 1,
        },
        'environment': environment,
        'individual': individual,
        'summary': summary,
        'paired_raw_ema': paired,
    }
    (args.output_dir / 'fid_summary.json').write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8'
    )

    lines = [
        '# CIFAR-10 FID-5000 summary', '',
        f'- Sample seed: `{args.sample_seed}`',
        f'- Real subset seed: `{args.real_seed}`',
        f'- Real subset SHA-256: `{canonical_real_hash}`',
        f'- Sampler: `{args.sampler}` (`clip_x0=True`)',
        '- Standard deviation: sample std across 3 training seeds (`ddof=1`)', '',
        '| Schedule | Weights | FID-5000 mean ± std | Min | Max |',
        '|---|---|---:|---:|---:|',
    ]
    for row in summary:
        lines.append(
            f"| {row['schedule']} | {row['weights']} | "
            f"{row['mean_fid_5000']:.4f} ± {row['std_fid_5000_ddof1']:.4f} | "
            f"{row['min_fid_5000']:.4f} | {row['max_fid_5000']:.4f} |"
        )
    lines += [
        '', '## Per-run results', '',
        '| Run | Schedule | Training seed | Raw FID | EMA FID | Raw - EMA |',
        '|---|---|---:|---:|---:|---:|',
    ]
    for schedule, training_seed, run_name in RUNS:
        raw = by_key[(schedule, training_seed, 'raw')]
        ema = by_key[(schedule, training_seed, 'ema')]
        lines.append(
            f'| {run_name} | {schedule} | {training_seed} | '
            f'{raw:.4f} | {ema:.4f} | {raw - ema:.4f} |'
        )
    (args.output_dir / 'fid_summary.md').write_text(
        '\n'.join(lines) + '\n', encoding='utf-8'
    )
    print('\n'.join(lines))
    print(f"[saved] Aggregate results: {args.output_dir}")


if __name__ == '__main__':
    main()
