"""Validate a fixed FID screening sweep and select exactly one candidate."""

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path


FIELDS = [
    'checkpoint_epoch', 'checkpoint_global_step', 'ema_decay', 'fid',
    'checkpoint', 'weights', 'num_samples', 'sample_seed', 'real_seed',
    'real_indices_sha256', 'batch_size', 'sampler', 'result_json',
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_dir', type=Path, required=True)
    parser.add_argument('--expected_count', type=int, required=True)
    parser.add_argument('--num_samples', type=int, default=1000)
    parser.add_argument('--sample_seed', type=int, default=161803)
    parser.add_argument('--real_seed', type=int, default=141421)
    parser.add_argument('--sampler', default='ddpm_clip_x0')
    parser.add_argument(
        '--selection_rule', choices=['min_fid'], default='min_fid',
        help='Predeclared selection rule; currently only minimum screening FID.',
    )
    parser.add_argument(
        '--formal_gate', action='store_true',
        help='Mark this sweep as the unique gate to formal FID-5000.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    paths = sorted(args.results_dir.glob('*_fid_*.json'))
    if len(paths) != args.expected_count:
        raise ValueError(
            f'{args.results_dir}: found {len(paths)} JSON results, '
            f'expected exactly {args.expected_count}'
        )

    rows = []
    real_hashes = set()
    candidate_keys = set()
    for path in paths:
        result = json.loads(path.read_text(encoding='utf-8'))
        expected = {
            'num_samples': args.num_samples,
            'sample_seed': args.sample_seed,
            'real_seed': args.real_seed,
            'sampler': args.sampler,
            'clip_x0': True,
            'dataset': 'cifar10',
            'training_seed': 123,
            'beta_schedule': 'cosine',
        }
        for key, value in expected.items():
            if result.get(key) != value:
                raise ValueError(
                    f'{path}: {key}={result.get(key)!r}, expected {value!r}'
                )
        fid = float(result['fid'])
        if not math.isfinite(fid):
            raise ValueError(f'{path}: non-finite FID')
        ema_decay = result.get('ema_decay')
        if ema_decay is None or not str(result.get('weights', '')).startswith('EMA'):
            raise ValueError(f'{path}: screening requires an explicit EMA decay')
        candidate_key = (
            str(Path(result['checkpoint']).resolve()), float(ema_decay)
        )
        if candidate_key in candidate_keys:
            raise ValueError(f'{path}: duplicate candidate {candidate_key}')
        candidate_keys.add(candidate_key)
        real_hashes.add(result['real_indices_sha256'])
        rows.append({
            'checkpoint_epoch': int(result['checkpoint_epoch']),
            'checkpoint_global_step': int(result['checkpoint_global_step']),
            'ema_decay': float(ema_decay),
            'fid': fid,
            'checkpoint': result['checkpoint'],
            'weights': result['weights'],
            'num_samples': int(result['num_samples']),
            'sample_seed': int(result['sample_seed']),
            'real_seed': int(result['real_seed']),
            'real_indices_sha256': result['real_indices_sha256'],
            'batch_size': int(result['batch_size']),
            'sampler': result['sampler'],
            'result_json': str(path.resolve()),
        })
    if len(real_hashes) != 1:
        raise ValueError(f'screening real subsets differ: {real_hashes}')

    rows.sort(key=lambda row: (row['fid'], row['checkpoint_epoch'], row['ema_decay']))
    selected = rows[0]
    selection = {
        'created_at': datetime.now().astimezone().isoformat(),
        'selection_rule': args.selection_rule,
        'formal_gate': args.formal_gate,
        'candidate_count': len(rows),
        'screening_protocol': {
            'num_samples': args.num_samples,
            'sample_seed': args.sample_seed,
            'real_seed': args.real_seed,
            'real_indices_sha256': next(iter(real_hashes)),
            'sampler': args.sampler,
        },
        'selected': selected,
        'candidates_ranked': rows,
    }

    csv_path = args.results_dir / 'screening_summary.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        '# FID-1000 checkpoint screening', '',
        f'- Selection rule: `{args.selection_rule}`',
        f'- Sample seed: `{args.sample_seed}` (screening only)',
        f'- Real seed: `{args.real_seed}` (screening only)',
        f'- Candidate count: `{len(rows)}`', '',
        '| Rank | Epoch | EMA decay | FID-1000 | Checkpoint |',
        '|---:|---:|---:|---:|---|',
    ]
    for rank, row in enumerate(rows, 1):
        md_lines.append(
            f"| {rank} | {row['checkpoint_epoch']} | {row['ema_decay']:.4f} | "
            f"{row['fid']:.4f} | `{row['checkpoint']}` |"
        )
    md_lines.extend([
        '', '## Selected candidate', '',
        f"Epoch `{selected['checkpoint_epoch']}`, EMA `{selected['ema_decay']:.4f}`, "
        f"screening FID `{selected['fid']:.4f}`.",
    ])
    if args.formal_gate:
        md_lines.extend([
            '',
            '> This selection used an independent FID-1000 protocol. Only this candidate '
            'may proceed to the fixed formal FID-5000 evaluation.',
        ])
    else:
        md_lines.extend([
            '',
            '> Diagnostic screening only; this selection is not a formal FID-5000 gate.',
        ])
    (args.results_dir / 'screening_summary.md').write_text(
        '\n'.join(md_lines) + '\n', encoding='utf-8'
    )
    (args.results_dir / 'selection.json').write_text(
        json.dumps(selection, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(
        f"[select] epoch={selected['checkpoint_epoch']} "
        f"ema={selected['ema_decay']:.4f} FID-1000={selected['fid']:.4f}"
    )
    print(f'[saved] {csv_path}')
    print(f"[saved] {args.results_dir / 'screening_summary.md'}")
    print(f"[saved] {args.results_dir / 'selection.json'}")


if __name__ == '__main__':
    main()
