"""Estimate the DDPM variational NLL upper bound in bits per dimension.

This evaluates the fixed-variance reverse process used by this project.  It is
not an exact likelihood: the reported value is the negative variational lower
bound (VLB), hence an upper bound on NLL.  The t=0 reconstruction term uses a
discretized Gaussian decoder for 8-bit images, matching standard DDPM bpd
evaluation practice.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import get_dataset
from diffusion import predict_x0_from_noise, q_sample
from model import UNet
from schedule import DDPMSchedule, extract
from utils.checkpoint_io import load_full_checkpoint, resolve_model_state_dict


LOG2 = math.log(2.0)


def normal_kl(
    mean1: torch.Tensor,
    logvar1: torch.Tensor,
    mean2: torch.Tensor,
    logvar2: torch.Tensor,
) -> torch.Tensor:
    """Elementwise KL(N(mean1,var1) || N(mean2,var2))."""
    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + torch.exp(logvar1 - logvar2)
        + (mean1 - mean2).square() * torch.exp(-logvar2)
    )


def approx_standard_normal_cdf(x: torch.Tensor) -> torch.Tensor:
    """Fast normal CDF approximation used by common DDPM implementations."""
    return 0.5 * (
        1.0
        + torch.tanh(
            math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
        )
    )


def discretized_gaussian_log_likelihood(
    x: torch.Tensor,
    *,
    means: torch.Tensor,
    log_scales: torch.Tensor,
) -> torch.Tensor:
    """Log probability mass for 8-bit values represented in [-1, 1]."""
    if x.shape != means.shape:
        raise ValueError(f'x and means must match, got {x.shape} and {means.shape}')
    centered_x = x - means
    inv_std = torch.exp(-log_scales)
    plus_in = inv_std * (centered_x + 1.0 / 255.0)
    min_in = inv_std * (centered_x - 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)
    cdf_min = approx_standard_normal_cdf(min_in)
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    log_cdf_delta = torch.log((cdf_plus - cdf_min).clamp(min=1e-12))
    return torch.where(
        x < -0.999,
        log_cdf_plus,
        torch.where(x > 0.999, log_one_minus_cdf_min, log_cdf_delta),
    )


class FixedIndexDataset(Dataset):
    """Return original index, image, and label for a fixed ordered subset."""

    def __init__(self, dataset, indices: np.ndarray):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        targets = getattr(dataset.base, 'targets', None)
        if targets is None:
            raise ValueError('Underlying dataset does not expose class labels.')
        self.targets = np.asarray(targets, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, position: int):
        index = int(self.indices[position])
        return index, self.dataset[index], int(self.targets[index])


def fixed_indices(length: int, count: int, seed: int) -> np.ndarray:
    if not 1 <= count <= length:
        raise ValueError(f'num_samples must be in [1, {length}], got {count}')
    generator = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randperm(length, generator=generator)[:count].numpy()


def reverse_model_mean(
    model: torch.nn.Module,
    xt: torch.Tensor,
    t: torch.Tensor,
    schedule: DDPMSchedule,
    *,
    amp: bool,
) -> torch.Tensor:
    autocast_context = (
        torch.autocast(device_type='cuda', dtype=torch.float16)
        if amp and xt.device.type == 'cuda'
        else nullcontext()
    )
    with autocast_context:
        pred_noise = model(xt, t)
    pred_noise = pred_noise.float()
    x0_pred = predict_x0_from_noise(xt.float(), t, pred_noise, schedule)
    x0_pred = x0_pred.clamp(-1.0, 1.0)
    return (
        extract(schedule.posterior_mean_coef1, t, xt.shape) * x0_pred
        + extract(schedule.posterior_mean_coef2, t, xt.shape) * xt.float()
    )


@torch.inference_mode()
def vlb_terms_for_batch(
    model: torch.nn.Module,
    x0: torch.Tensor,
    schedule: DDPMSchedule,
    *,
    amp: bool = False,
) -> dict[str, torch.Tensor]:
    """Return per-image VLB components and per-timestep bpd contributions."""
    batch_size = x0.shape[0]
    dims = int(np.prod(x0.shape[1:]))
    device = x0.device
    per_t_bpd = torch.empty(
        batch_size, schedule.T, dtype=torch.float64, device=device
    )

    # Fixed-small variance convention: the decoder variance at the first
    # reverse step uses posterior_variance[1], because posterior_variance[0]=0.
    if schedule.T > 1:
        decoder_logvar = schedule.posterior_log_variance[1]
    else:
        decoder_logvar = torch.log(schedule.betas[0].clamp(min=1e-20))

    for timestep in range(schedule.T):
        t = torch.full((batch_size,), timestep, device=device, dtype=torch.long)
        noise = torch.randn_like(x0)
        xt = q_sample(x0, t, schedule, noise=noise)
        model_mean = reverse_model_mean(model, xt, t, schedule, amp=amp)

        if timestep == 0:
            log_scales = 0.5 * decoder_logvar
            decoder_nll = -discretized_gaussian_log_likelihood(
                x0.float(), means=model_mean, log_scales=log_scales
            ).flatten(1).sum(1)
            term = decoder_nll
        else:
            true_mean = (
                extract(schedule.posterior_mean_coef1, t, xt.shape) * x0
                + extract(schedule.posterior_mean_coef2, t, xt.shape) * xt
            )
            true_logvar = extract(schedule.posterior_log_variance, t, xt.shape)
            model_logvar = true_logvar
            term = normal_kl(
                true_mean.float(), true_logvar.float(),
                model_mean.float(), model_logvar.float(),
            ).flatten(1).sum(1)

        per_t_bpd[:, timestep] = (term / (dims * LOG2)).double()

    alpha_bar_T = schedule.alphas_cumprod[-1]
    prior_mean = torch.sqrt(alpha_bar_T) * x0
    prior_logvar = torch.log((1.0 - alpha_bar_T).clamp(min=1e-20))
    prior_bpd = normal_kl(
        prior_mean.float(), prior_logvar.float(),
        torch.zeros_like(prior_mean), torch.zeros((), device=device),
    ).flatten(1).sum(1) / (dims * LOG2)
    prior_bpd = prior_bpd.double()

    per_t_bpd = per_t_bpd.cpu()
    prior_bpd = prior_bpd.cpu()

    return {
        'per_t_bpd': per_t_bpd,
        'decoder_bpd': per_t_bpd[:, 0],
        'transition_bpd': per_t_bpd[:, 1:].sum(1),
        'prior_bpd': prior_bpd,
        'total_bpd': per_t_bpd.sum(1) + prior_bpd,
    }


def bootstrap_ci(values: np.ndarray, *, seed: int, draws: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Estimate the DDPM VLB/NLL upper bound in bits per dimension.'
    )
    parser.add_argument('--ckpt', type=Path, required=True)
    parser.add_argument('--tag', required=True, help='Stable label such as e050.')
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--ema_decay', type=float, default=0.9999)
    parser.add_argument('--no_ema', action='store_true')
    parser.add_argument('--num_samples', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--data_root', default='./data')
    parser.add_argument('--data_seed', type=int, default=20260811)
    parser.add_argument('--noise_seed', type=int, default=424242)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--force', action='store_true')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.ckpt.exists():
        raise FileNotFoundError(args.ckpt)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    vlb_dir = args.output_dir / 'vlb'
    parts_dir = vlb_dir / f'{args.tag}_parts'
    vlb_dir.mkdir(parents=True, exist_ok=True)
    parts_dir.mkdir(parents=True, exist_ok=True)
    result_path = vlb_dir / f'vlb_{args.tag}.npz'
    summary_path = vlb_dir / f'vlb_{args.tag}.json'
    timestep_path = vlb_dir / f'vlb_{args.tag}_timesteps.csv'

    if result_path.exists() and summary_path.exists() and not args.force:
        completed = json.loads(summary_path.read_text(encoding='utf-8'))
        expected_completed = {
            'checkpoint': str(args.ckpt.resolve()),
            'tag': args.tag,
            'num_samples': args.num_samples,
            'batch_size': args.batch_size,
            'data_seed': args.data_seed,
            'noise_seed': args.noise_seed,
            'amp': args.amp,
        }
        mismatches = {
            key: (completed.get(key), value)
            for key, value in expected_completed.items()
            if completed.get(key) != value
        }
        if mismatches:
            raise RuntimeError(
                f'Existing VLB output has incompatible settings: {mismatches}. '
                'Use --force to recompute.'
            )
        print(f'[skip] completed VLB result exists: {result_path}')
        return

    random.seed(args.noise_seed)
    np.random.seed(args.noise_seed)
    torch.manual_seed(args.noise_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.noise_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint = load_full_checkpoint(args.ckpt, map_location='cpu')
    cfg = checkpoint['config']
    checkpoint_epoch = int(checkpoint.get('epoch', -1)) + 1
    checkpoint_global_step = int(checkpoint.get('global_step', -1))
    model = UNet(**cfg['model']).to(device)
    state, weight_type, selected_decay = resolve_model_state_dict(
        checkpoint,
        use_ema=not args.no_ema,
        ema_decay=None if args.no_ema else args.ema_decay,
    )
    model.load_state_dict(state)
    model.eval()
    schedule = DDPMSchedule(**cfg['diffusion']).to(device)
    del state, checkpoint

    parts_metadata = {
        'checkpoint': str(args.ckpt.resolve()),
        'checkpoint_size': args.ckpt.stat().st_size,
        'checkpoint_mtime_ns': args.ckpt.stat().st_mtime_ns,
        'checkpoint_epoch': checkpoint_epoch,
        'weights': weight_type,
        'ema_decay': selected_decay,
        'tag': args.tag,
        'num_samples': args.num_samples,
        'batch_size': args.batch_size,
        'data_seed': args.data_seed,
        'noise_seed': args.noise_seed,
        'timesteps': schedule.T,
        'amp': args.amp,
    }
    parts_metadata_path = parts_dir / 'metadata.json'
    if parts_metadata_path.exists() and not args.force:
        existing = json.loads(parts_metadata_path.read_text(encoding='utf-8'))
        if existing != parts_metadata:
            raise RuntimeError(
                f'VLB part cache metadata differs at {parts_metadata_path}. '
                'Use --force to recompute.'
            )
    parts_metadata_path.write_text(
        json.dumps(parts_metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    dataset = get_dataset(
        cfg['dataset']['name'],
        root=args.data_root,
        image_size=cfg['model']['image_size'],
        train=False,
        augment=False,
    )
    indices = fixed_indices(len(dataset), args.num_samples, args.data_seed)
    loader = DataLoader(
        FixedIndexDataset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=args.num_workers > 0,
    )

    print(
        f'[VLB] tag={args.tag} checkpoint_epoch={checkpoint_epoch} '
        f'weights={weight_type} samples={args.num_samples} T={schedule.T} device={device}'
    )
    started = time.time()
    part_paths: list[Path] = []
    for batch_index, (batch_indices, images, labels) in enumerate(loader):
        start = batch_index * args.batch_size
        stop = start + len(images)
        part_path = parts_dir / f'part_{start:05d}_{stop:05d}.npz'
        part_paths.append(part_path)
        batch_seed = args.noise_seed + batch_index
        if part_path.exists() and not args.force:
            with np.load(part_path) as cached:
                if (
                    np.array_equal(cached['indices'], batch_indices.numpy())
                    and int(cached['batch_seed']) == batch_seed
                ):
                    print(f'[VLB] cached {stop}/{args.num_samples}: {part_path.name}')
                    continue

        random.seed(batch_seed)
        np.random.seed(batch_seed)
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)
        images = images.to(device, non_blocking=True)
        terms = vlb_terms_for_batch(model, images, schedule, amp=args.amp)
        temp = part_path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.savez(
                f,
                indices=batch_indices.numpy(),
                labels=labels.numpy(),
                total_bpd=terms['total_bpd'].numpy(),
                decoder_bpd=terms['decoder_bpd'].numpy(),
                transition_bpd=terms['transition_bpd'].numpy(),
                prior_bpd=terms['prior_bpd'].numpy(),
                per_t_bpd=terms['per_t_bpd'].numpy(),
                batch_seed=np.asarray(batch_seed, dtype=np.int64),
            )
        os.replace(temp, part_path)
        print(f'[VLB] computed {stop}/{args.num_samples}: {part_path.name}')

    arrays: dict[str, list[np.ndarray]] = {
        key: [] for key in (
            'indices', 'labels', 'total_bpd', 'decoder_bpd',
            'transition_bpd', 'prior_bpd', 'per_t_bpd',
        )
    }
    for part_path in part_paths:
        with np.load(part_path) as part:
            for key in arrays:
                arrays[key].append(part[key])
    merged = {key: np.concatenate(value, axis=0) for key, value in arrays.items()}
    if not np.array_equal(merged['indices'], indices):
        raise RuntimeError('Merged VLB parts do not match the fixed test indices.')

    temp_result = result_path.with_suffix('.tmp')
    with temp_result.open('wb') as f:
        np.savez(f, **merged)
    os.replace(temp_result, result_path)

    ci_low, ci_high = bootstrap_ci(
        merged['total_bpd'], seed=args.noise_seed + 99991
    )
    elapsed = time.time() - started
    metadata = {
        'schema_version': 1,
        'metric': 'variational_nll_upper_bound_bits_per_dim',
        'is_exact_nll': False,
        'decoder': 'discretized_gaussian_8bit_fixed_small_variance',
        'reverse_mean': 'ddpm_clip_x0',
        'checkpoint': str(args.ckpt.resolve()),
        'checkpoint_epoch': checkpoint_epoch,
        'checkpoint_global_step': checkpoint_global_step,
        'tag': args.tag,
        'weights': weight_type,
        'ema_decay': selected_decay,
        'dataset': cfg['dataset']['name'],
        'split': 'test',
        'num_samples': args.num_samples,
        'batch_size': args.batch_size,
        'data_seed': args.data_seed,
        'noise_seed': args.noise_seed,
        'timesteps': schedule.T,
        'amp': args.amp,
        'mean_bpd': float(merged['total_bpd'].mean()),
        'std_bpd': float(merged['total_bpd'].std(ddof=1)),
        'median_bpd': float(np.median(merged['total_bpd'])),
        'bootstrap_95ci_mean_bpd': [ci_low, ci_high],
        'mean_decoder_bpd': float(merged['decoder_bpd'].mean()),
        'mean_transition_bpd': float(merged['transition_bpd'].mean()),
        'mean_prior_bpd': float(merged['prior_bpd'].mean()),
        'elapsed_sec': elapsed,
        'created_at': datetime.now(timezone.utc).astimezone().isoformat(),
        'result_npz': str(result_path.resolve()),
    }
    summary_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    mean_per_t = merged['per_t_bpd'].mean(axis=0)
    with timestep_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['timestep', 'term', 'mean_bpd'])
        writer.writeheader()
        for t, value in enumerate(mean_per_t):
            writer.writerow({
                'timestep': t,
                'term': 'decoder' if t == 0 else 'transition_kl',
                'mean_bpd': float(value),
            })
        writer.writerow({
            'timestep': schedule.T,
            'term': 'prior_kl',
            'mean_bpd': float(merged['prior_bpd'].mean()),
        })

    print(
        f'[VLB] {args.tag}: mean={metadata["mean_bpd"]:.6f} bpd '
        f'95% CI=[{ci_low:.6f}, {ci_high:.6f}] elapsed={elapsed:.1f}s'
    )
    print(f'[saved] {result_path}')
    print(f'[saved] {summary_path}')
    print(f'[saved] {timestep_path}')


if __name__ == '__main__':
    main()
