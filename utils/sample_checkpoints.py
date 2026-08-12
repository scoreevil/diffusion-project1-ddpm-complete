"""Generate fixed-seed milestone grids from saved CIFAR-10 checkpoints."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch

from utils.checkpoint_io import load_full_checkpoint
from diffusion import SAMPLER_NAME
from model import UNet
from schedule import DDPMSchedule
from train import save_sample_grid


DEFAULT_RUNS = [
    'cifar10_linear_s42',
    'cifar10_cosine_s42',
    'cifar10_linear_s123',
    'cifar10_cosine_s123',
    'cifar10_linear_s2026',
    'cifar10_cosine_s2026',
]


def file_sha256(path: Path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_existing(image_path: Path, metadata_path: Path, expected):
    if not image_path.exists() and not metadata_path.exists():
        return False
    if not image_path.exists() or not metadata_path.exists():
        raise FileExistsError(
            f'Ambiguous existing sample artifact: {image_path} / {metadata_path}'
        )
    metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(
                f'{metadata_path}: {key}={metadata.get(key)!r}, expected {value!r}'
            )
    if metadata.get('image_sha256') != file_sha256(image_path):
        raise ValueError(f'{image_path}: SHA-256 mismatch')
    print(f'[skip] Valid existing grid: {image_path}')
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs_root', type=Path, default=Path('runs'))
    parser.add_argument('--runs', nargs='+', default=DEFAULT_RUNS)
    parser.add_argument('--epochs', nargs='+', type=int, default=[50, 100, 150, 200])
    parser.add_argument('--weights', choices=['ema', 'raw', 'both'], default='ema')
    parser.add_argument('--num_samples', type=int, default=16)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=12345)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    if args.num_samples <= 0 or args.batch_size <= 0:
        raise ValueError('num_samples and batch_size must be positive')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    weight_types = ['ema', 'raw'] if args.weights == 'both' else [args.weights]

    for run_name in args.runs:
        run_dir = args.runs_root / run_name
        environment_path = run_dir / 'environment.json'
        environment = (
            json.loads(environment_path.read_text(encoding='utf-8'))
            if environment_path.exists() else {}
        )
        samples_dir = run_dir / 'samples'
        samples_dir.mkdir(parents=True, exist_ok=True)

        for epoch in args.epochs:
            checkpoint_path = run_dir / 'ckpt' / f'epoch_{epoch:03d}.pt'
            if not checkpoint_path.exists():
                raise FileNotFoundError(checkpoint_path)

            for weights in weight_types:
                image_path = samples_dir / (
                    f'epoch_{epoch:03d}_{weights}_{SAMPLER_NAME}_seed{args.seed}.png'
                )
                metadata_path = image_path.with_suffix('.json')
                expected_metadata = {
                    'run_name': run_name,
                    'epoch': epoch,
                    'weights': weights,
                    'sample_seed': args.seed,
                    'num_samples': args.num_samples,
                    'batch_size': args.batch_size,
                    'sampler': SAMPLER_NAME,
                    'clip_x0': True,
                    'training_source_sha256': environment.get('source_sha256'),
                }
                if not args.overwrite and validate_existing(
                    image_path, metadata_path, expected_metadata
                ):
                    continue

                print(f'[load] {checkpoint_path} ({weights})')
                checkpoint = load_full_checkpoint(checkpoint_path, map_location='cpu')
                cfg = checkpoint['config']
                if checkpoint.get('epoch_complete') is not True:
                    raise ValueError(f'{checkpoint_path}: not epoch-complete')
                if int(checkpoint.get('epoch', -1)) != epoch - 1:
                    raise ValueError(f'{checkpoint_path}: epoch metadata mismatch')
                if cfg['dataset']['name'].lower() != 'cifar10':
                    raise ValueError(f'{checkpoint_path}: expected CIFAR-10')
                steps_per_epoch = 50000 // int(cfg['dataset']['batch_size'])
                expected_step = steps_per_epoch * epoch
                if int(checkpoint.get('global_step', -1)) != expected_step:
                    raise ValueError(
                        f'{checkpoint_path}: expected step {expected_step}, '
                        f"got {checkpoint.get('global_step')}"
                    )
                state_key = 'ema' if weights == 'ema' else 'model'
                if state_key not in checkpoint:
                    raise ValueError(f'{checkpoint_path}: missing {state_key} weights')
                bad = sum(
                    (~torch.isfinite(value)).sum().item()
                    for value in checkpoint[state_key].values()
                    if torch.is_tensor(value)
                    and (value.is_floating_point() or value.is_complex())
                )
                if bad:
                    raise ValueError(
                        f'{checkpoint_path}: {state_key} has {bad} non-finite values'
                    )

                model = UNet(**cfg['model'])
                model.load_state_dict(checkpoint[state_key])
                model = model.to(device).eval()
                schedule = DDPMSchedule(**cfg['diffusion']).to(device)
                del checkpoint

                save_sample_grid(
                    model=model,
                    schedule=schedule,
                    cfg=cfg,
                    device=device,
                    save_path=image_path,
                    num_samples=args.num_samples,
                    batch_size=args.batch_size,
                    seed=args.seed,
                )
                metadata = {
                    **expected_metadata,
                    'created_at': datetime.now().astimezone().isoformat(),
                    'checkpoint': str(checkpoint_path.resolve()),
                    'global_step': expected_step,
                    'schedule': cfg['diffusion']['beta_schedule'],
                    'training_seed': int(cfg['seed']),
                    'image_sha256': file_sha256(image_path),
                }
                metadata_path.write_text(
                    json.dumps(metadata, indent=2, ensure_ascii=False),
                    encoding='utf-8',
                )
                print(f'[saved] {image_path}')

                del model, schedule
                if device.type == 'cuda':
                    torch.cuda.empty_cache()

    print('[done] All requested milestone grids are present and validated.')


if __name__ == '__main__':
    main()
