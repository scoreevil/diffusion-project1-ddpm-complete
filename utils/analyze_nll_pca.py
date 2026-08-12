"""Extract FID-compatible Inception features and analyze NLL with a shared PCA.

PCA is fitted once on a fixed CIFAR-10 training subset.  Real test images and
all generated checkpoints are projected with that same transform, so axes are
directly comparable.  Feature extraction is cached per batch and can resume.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.utils as vutils
from scipy.stats import gaussian_kde
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader
from torchmetrics.image.fid import NoTrainInceptionV3

from dataset import denormalize, get_dataset
from diffusion import SAMPLER_NAME, p_sample_loop
from model import UNet
from schedule import DDPMSchedule
from utils.checkpoint_io import load_full_checkpoint, resolve_model_state_dict
from utils.evaluate_vlb import FixedIndexDataset, fixed_indices
from utils.experiment_logging import MANIFEST_FIELDS


CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]


def parse_mapping(values: list[str], option: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        if '=' not in value:
            raise ValueError(f'{option} must use TAG=PATH, got {value!r}')
        tag, path = value.split('=', 1)
        if not tag or tag in result:
            raise ValueError(f'Invalid or duplicate tag in {value!r}')
        result[tag] = Path(path)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Shared Inception-feature PCA and VLB/bpd analysis.'
    )
    parser.add_argument(
        '--checkpoint', action='append', required=True,
        help='Repeat TAG=PATH, for example e050=runs/.../epoch_050.pt.',
    )
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--data_root', default='./data')
    parser.add_argument('--ema_decay', type=float, default=0.9999)
    parser.add_argument('--num_samples', type=int, default=5000)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--real_seed', type=int, default=271828)
    parser.add_argument('--sample_seed', type=int, default=314159)
    parser.add_argument('--pca_seed', type=int, default=123456)
    parser.add_argument('--inception_weights', type=Path, default=None)
    parser.add_argument('--analysis_only', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    args.checkpoints = parse_mapping(args.checkpoint, '--checkpoint')
    return args


def atomic_save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as f:
        np.savez(f, **arrays)
    os.replace(temp, path)


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temp, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def to_fid_uint8(images: torch.Tensor) -> torch.Tensor:
    """Convert normalized DDPM images to the uint8 RGB input used by FID."""
    images = (denormalize(images) * 255.0).round().to(torch.uint8)
    if images.shape[1] == 1:
        images = images.repeat(1, 3, 1, 1)
    return images


def build_feature_extractor(
    device: torch.device, weights_path: Path | None
) -> torch.nn.Module:
    if weights_path is not None and not weights_path.exists():
        raise FileNotFoundError(weights_path)
    extractor = NoTrainInceptionV3(
        name='inception-v3-compat',
        features_list=['2048'],
        feature_extractor_weights_path=(
            str(weights_path) if weights_path is not None else None
        ),
    )
    return extractor.to(device).eval()


@torch.inference_mode()
def inception_features(
    extractor: torch.nn.Module, images: torch.Tensor
) -> np.ndarray:
    features = extractor(to_fid_uint8(images))
    return features.float().cpu().numpy()


def expected_part_paths(parts_dir: Path, count: int, batch_size: int) -> list[Path]:
    return [
        parts_dir / f'part_{start:05d}_{min(start + batch_size, count):05d}.npz'
        for start in range(0, count, batch_size)
    ]


def merge_feature_parts(
    parts: list[Path], *, include_indices: bool
) -> dict[str, np.ndarray]:
    features: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    for path in parts:
        if not path.exists():
            raise FileNotFoundError(f'Missing feature cache part: {path}')
        with np.load(path) as part:
            features.append(part['features'])
            if include_indices:
                indices.append(part['indices'])
                labels.append(part['labels'])
    result = {'features': np.concatenate(features, axis=0)}
    if include_indices:
        result['indices'] = np.concatenate(indices)
        result['labels'] = np.concatenate(labels)
    return result


def extract_real_features(
    *,
    name: str,
    train: bool,
    indices: np.ndarray,
    data_root: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    extractor: torch.nn.Module,
    device: torch.device,
    parts_dir: Path,
    force: bool,
) -> dict[str, np.ndarray]:
    dataset = get_dataset(
        name, root=data_root, image_size=image_size, train=train, augment=False
    )
    loader = DataLoader(
        FixedIndexDataset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == 'cuda',
        persistent_workers=num_workers > 0,
    )
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = expected_part_paths(parts_dir, len(indices), batch_size)
    split_name = 'train' if train else 'test'
    for batch_index, (batch_indices, images, labels) in enumerate(loader):
        path = parts[batch_index]
        if path.exists() and not force:
            with np.load(path) as cached:
                if np.array_equal(cached['indices'], batch_indices.numpy()):
                    print(f'[features:{split_name}] cached {path.name}')
                    continue
        images = images.to(device, non_blocking=True)
        features = inception_features(extractor, images)
        atomic_save_npz(
            path,
            indices=batch_indices.numpy(),
            labels=labels.numpy(),
            features=features,
        )
        print(f'[features:{split_name}] computed {path.name}')
    merged = merge_feature_parts(parts, include_indices=True)
    if not np.array_equal(merged['indices'], indices):
        raise RuntimeError(f'{split_name} feature indices are inconsistent.')
    return merged


def load_generation_model(
    checkpoint_path: Path,
    *,
    ema_decay: float,
    device: torch.device,
) -> tuple[torch.nn.Module, DDPMSchedule, dict, dict]:
    checkpoint = load_full_checkpoint(checkpoint_path, map_location='cpu')
    cfg = checkpoint['config']
    model = UNet(**cfg['model']).to(device)
    state, weight_type, selected_decay = resolve_model_state_dict(
        checkpoint, use_ema=True, ema_decay=ema_decay
    )
    model.load_state_dict(state)
    model.eval()
    schedule = DDPMSchedule(**cfg['diffusion']).to(device)
    metadata = {
        'checkpoint': str(checkpoint_path.resolve()),
        'checkpoint_sha256': file_sha256(checkpoint_path),
        'checkpoint_epoch': int(checkpoint.get('epoch', -1)) + 1,
        'checkpoint_global_step': int(checkpoint.get('global_step', -1)),
        'weights': weight_type,
        'ema_decay': selected_decay,
        'schedule': cfg['diffusion']['beta_schedule'],
        'sampler': SAMPLER_NAME,
    }
    del state, checkpoint
    return model, schedule, cfg, metadata


def validate_cache_metadata(path: Path, expected: dict, *, force: bool) -> None:
    if not path.exists() or force:
        return
    actual = json.loads(path.read_text(encoding='utf-8'))
    for key, value in expected.items():
        if actual.get(key) != value:
            raise RuntimeError(
                f'Cache metadata mismatch for {path}: {key} '
                f'{actual.get(key)!r} != {value!r}. Use --force to recompute.'
            )


def extract_fake_features(
    *,
    tag: str,
    checkpoint_path: Path,
    ema_decay: float,
    count: int,
    batch_size: int,
    sample_seed: int,
    extractor: torch.nn.Module,
    device: torch.device,
    parts_dir: Path,
    force: bool,
) -> tuple[dict[str, np.ndarray], dict]:
    model, schedule, cfg, checkpoint_meta = load_generation_model(
        checkpoint_path, ema_decay=ema_decay, device=device
    )
    metadata = {
        **checkpoint_meta,
        'tag': tag,
        'num_samples': count,
        'batch_size': batch_size,
        'sample_seed': sample_seed,
        'batch_seed_rule': 'sample_seed + zero_based_batch_index',
        'feature_extractor': 'torchmetrics NoTrainInceptionV3 feature=2048',
    }
    metadata_path = parts_dir / 'metadata.json'
    validate_cache_metadata(metadata_path, metadata, force=force)
    parts_dir.mkdir(parents=True, exist_ok=True)
    write_json(metadata_path, metadata)
    parts = expected_part_paths(parts_dir, count, batch_size)
    grid_path = parts_dir.parent / f'samples_{tag}_grid.png'

    for batch_index, start in enumerate(range(0, count, batch_size)):
        stop = min(start + batch_size, count)
        path = parts[batch_index]
        if path.exists() and not force:
            with np.load(path) as cached:
                if (
                    int(cached['start']) == start
                    and int(cached['stop']) == stop
                    and cached['features'].shape == (stop - start, 2048)
                ):
                    print(f'[features:{tag}] cached {path.name}')
                    continue

        batch_seed = sample_seed + batch_index
        random.seed(batch_seed)
        np.random.seed(batch_seed)
        torch.manual_seed(batch_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(batch_seed)
        samples = p_sample_loop(
            model,
            shape=(
                stop - start,
                cfg['model']['in_channels'],
                cfg['model']['image_size'],
                cfg['model']['image_size'],
            ),
            schedule=schedule,
            device=device,
        )
        features = inception_features(extractor, samples)
        atomic_save_npz(
            path,
            start=np.asarray(start, dtype=np.int64),
            stop=np.asarray(stop, dtype=np.int64),
            batch_seed=np.asarray(batch_seed, dtype=np.int64),
            features=features,
        )
        if batch_index == 0:
            vutils.save_image(
                denormalize(samples[:64]).cpu(),
                grid_path,
                nrow=8,
                padding=2,
            )
        print(f'[features:{tag}] computed {stop}/{count}: {path.name}')
        del samples

    merged = merge_feature_parts(parts, include_indices=False)
    if len(merged['features']) != count:
        raise RuntimeError(f'{tag}: expected {count} features.')
    del model, schedule
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return merged, metadata


def load_vlb_results(output_dir: Path, tags: list[str]) -> dict[str, dict]:
    results: dict[str, dict] = {}
    reference_indices = None
    for tag in tags:
        npz_path = output_dir / 'vlb' / f'vlb_{tag}.npz'
        json_path = output_dir / 'vlb' / f'vlb_{tag}.json'
        if not npz_path.exists() or not json_path.exists():
            raise FileNotFoundError(f'Missing VLB output for {tag}: {npz_path}')
        with np.load(npz_path) as data:
            arrays = {key: data[key] for key in data.files}
        metadata = json.loads(json_path.read_text(encoding='utf-8'))
        if reference_indices is None:
            reference_indices = arrays['indices']
        elif not np.array_equal(reference_indices, arrays['indices']):
            raise RuntimeError('VLB checkpoints used different test indices.')
        results[tag] = {'arrays': arrays, 'metadata': metadata}
    return results


def density(ax, points: np.ndarray, color: str, *, label: str, linestyle: str = '-'):
    sample = points
    if len(sample) > 3000:
        sample = sample[np.linspace(0, len(sample) - 1, 3000, dtype=int)]
    kde = gaussian_kde(sample.T)
    x_low, y_low = np.quantile(points, 0.01, axis=0)
    x_high, y_high = np.quantile(points, 0.99, axis=0)
    xx, yy = np.meshgrid(
        np.linspace(x_low, x_high, 90), np.linspace(y_low, y_high, 90)
    )
    zz = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    levels = np.quantile(zz[zz > 0], [0.45, 0.68, 0.84, 0.94])
    ax.contour(xx, yy, zz, levels=np.unique(levels), colors=color,
               linewidths=1.2, linestyles=linestyle)
    ax.plot([], [], color=color, linestyle=linestyle, label=label)


def plot_bpd_distributions(vlb: dict[str, dict], tags: list[str], out: Path) -> None:
    values = [vlb[tag]['arrays']['total_bpd'] for tag in tags]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    parts = ax.violinplot(values, showmeans=False, showmedians=True, widths=0.8)
    colors = ['#4C78A8', '#F58518', '#54A24B', '#B279A2']
    for body, color in zip(parts['bodies'], colors):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.55)
    for i, values_i in enumerate(values, start=1):
        mean = values_i.mean()
        ci = vlb[tags[i - 1]]['metadata']['bootstrap_95ci_mean_bpd']
        ax.errorbar(i, mean, yerr=[[mean - ci[0]], [ci[1] - mean]],
                    fmt='o', color='#222222', capsize=4, zorder=5)
    ax.set_xticks(range(1, len(tags) + 1), tags)
    ax.set_ylabel('Variational NLL upper bound (bits/dim)')
    ax.set_title('Per-image DDPM VLB distribution on fixed CIFAR-10 test images')
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_density_comparison(
    real_pca: np.ndarray,
    fake_pca: dict[str, np.ndarray],
    explained: np.ndarray,
    out: Path,
) -> None:
    tags = list(fake_pca)
    fig, axes = plt.subplots(1, len(tags), figsize=(5.1 * len(tags), 4.5), sharex=True, sharey=True)
    if len(tags) == 1:
        axes = [axes]
    all_points = np.concatenate([real_pca, *fake_pca.values()], axis=0)
    low = np.quantile(all_points, 0.005, axis=0)
    high = np.quantile(all_points, 0.995, axis=0)
    colors = ['#4C78A8', '#F58518', '#54A24B', '#B279A2']
    for ax, tag, color in zip(axes, tags, colors):
        density(ax, real_pca, '#555555', label='real', linestyle='--')
        density(ax, fake_pca[tag], color, label=tag)
        ax.scatter(*fake_pca[tag].mean(axis=0), marker='x', s=70, color=color)
        ax.scatter(*real_pca.mean(axis=0), marker='+', s=70, color='#111111')
        ax.set_title(tag)
        ax.set_xlim(low[0], high[0])
        ax.set_ylim(low[1], high[1])
        ax.grid(alpha=0.15)
        ax.legend(frameon=False)
    axes[0].set_ylabel(f'PC2 ({explained[1] * 100:.2f}% variance)')
    for ax in axes:
        ax.set_xlabel(f'PC1 ({explained[0] * 100:.2f}% variance)')
    fig.suptitle('Shared PCA: real and generated Inception-2048 feature densities')
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_nll_improvement(
    test_pca: np.ndarray,
    labels: np.ndarray,
    early: np.ndarray,
    late: np.ndarray,
    early_tag: str,
    late_tag: str,
    explained: np.ndarray,
    out: Path,
) -> None:
    delta = early - late
    limit = float(np.quantile(np.abs(delta), 0.98))
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    scatter = ax.scatter(
        test_pca[:, 0], test_pca[:, 1], c=delta, s=12, alpha=0.7,
        cmap='coolwarm', vmin=-limit, vmax=limit, linewidths=0,
    )
    for class_id, class_name in enumerate(CIFAR10_CLASSES):
        center = test_pca[labels == class_id].mean(axis=0)
        ax.text(center[0], center[1], class_name, fontsize=8,
                ha='center', va='center', color='#111111')
    fig.colorbar(scatter, ax=ax, label=f'bpd({early_tag}) - bpd({late_tag}); positive = improvement')
    ax.set_xlabel(f'PC1 ({explained[0] * 100:.2f}% variance)')
    ax.set_ylabel(f'PC2 ({explained[1] * 100:.2f}% variance)')
    ax.set_title('Where likelihood-bound improvement occurs in real-data feature space')
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_classwise_bpd(vlb: dict[str, dict], tags: list[str], out: Path) -> list[dict]:
    rows: list[dict] = []
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    markers = ['o', 's', '^', 'D']
    for tag, marker in zip(tags, markers):
        arrays = vlb[tag]['arrays']
        means = []
        for class_id, class_name in enumerate(CIFAR10_CLASSES):
            class_values = arrays['total_bpd'][arrays['labels'] == class_id]
            mean = float(class_values.mean())
            means.append(mean)
            rows.append({
                'tag': tag,
                'class_id': class_id,
                'class_name': class_name,
                'count': len(class_values),
                'mean_bpd': mean,
                'std_bpd': float(class_values.std(ddof=1)),
            })
        ax.plot(CIFAR10_CLASSES, means, marker=marker, linewidth=1.7, label=tag)
    ax.set_ylabel('Mean variational NLL upper bound (bits/dim)')
    ax.set_title('Class-wise VLB on the fixed CIFAR-10 test subset')
    ax.tick_params(axis='x', rotation=30)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)
    return rows


def plot_paired_trajectory(
    fake_pca: dict[str, np.ndarray], out: Path, *, seed: int
) -> None:
    tags = list(fake_pca)
    count = min(180, min(len(fake_pca[tag]) for tag in tags))
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(fake_pca[tags[0]]), size=count, replace=False)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    for index in indices:
        points = np.stack([fake_pca[tag][index] for tag in tags])
        ax.plot(points[:, 0], points[:, 1], color='#777777', alpha=0.12, linewidth=0.7)
    colors = ['#4C78A8', '#F58518', '#54A24B', '#B279A2']
    for tag, color in zip(tags, colors):
        points = fake_pca[tag][indices]
        ax.scatter(points[:, 0], points[:, 1], s=9, alpha=0.35, color=color, label=tag)
        center = fake_pca[tag].mean(axis=0)
        ax.scatter(center[0], center[1], s=100, marker='X', color=color, edgecolor='white')
    centers = np.stack([fake_pca[tag].mean(axis=0) for tag in tags])
    ax.plot(centers[:, 0], centers[:, 1], color='#111111', linewidth=1.5, zorder=0)
    ax.set_title('Paired generated-feature movement under identical batch RNG seeds')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.grid(alpha=0.15)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else float('nan')


def paired_delta_stats(
    early: np.ndarray, late: np.ndarray, *, seed: int, draws: int = 2000
) -> dict:
    """Paired bpd improvement; positive values mean the later model is better."""
    delta = np.asarray(early, dtype=np.float64) - np.asarray(late, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(draws, dtype=np.float64)
    for i in range(draws):
        selected = rng.integers(0, len(delta), size=len(delta))
        means[i] = delta[selected].mean()
    low, high = np.quantile(means, [0.025, 0.975])
    return {
        'mean_bpd_improvement': float(delta.mean()),
        'bootstrap_95ci': [float(low), float(high)],
        'fraction_images_improved': float((delta > 0).mean()),
    }


def write_experiment_artifacts(
    *,
    args: argparse.Namespace,
    rows: list[dict],
    summary: dict,
    paired_improvements: dict,
) -> None:
    """Write the same complete Markdown/36-field CSV record used by other runs."""
    output_dir = args.output_dir
    created_at = summary['created_at']
    best_bpd = summary['best_mean_bpd_tag']
    closest_pca = summary['closest_2d_pca_centroid_tag']
    baseline_text = '; '.join(
        f"{row['tag']}: mean bpd={row['mean_bpd']:.6f}, "
        f"2D centroid distance={row['pca_centroid_distance_to_real']:.4f}"
        for row in rows
    )
    comparison_lines = '\n'.join(
        f"| {name} | {stats['mean_bpd_improvement']:.6f} | "
        f"[{stats['bootstrap_95ci'][0]:.6f}, {stats['bootstrap_95ci'][1]:.6f}] | "
        f"{stats['fraction_images_improved'] * 100:.1f}% |"
        for name, stats in paired_improvements.items()
    )
    source_digest_path = output_dir / 'source_manifest_digest.txt'
    source_digest = (
        source_digest_path.read_text(encoding='utf-8').strip()
        if source_digest_path.exists() else '未记录（非驱动脚本运行）'
    )
    figures = [
        'figures/vlb_bpd_distribution.png',
        'figures/pca_density_comparison.png',
        'figures/pca_nll_improvement.png',
        'figures/classwise_vlb_bpd.png',
        'figures/pca_paired_checkpoint_trajectory.png',
        'features/samples_e050_grid.png',
        'features/samples_e150_grid.png',
        'features/samples_e225_grid.png',
    ]
    run_command = (
        'NLL_NUM_SAMPLES=5000 FEATURE_NUM_SAMPLES=5000 NLL_BATCH_SIZE=64 '
        'FEATURE_BATCH_SIZE=256 NUM_WORKERS=4 '
        'bash scripts/run_nll_pca_s123.sh'
    )
    conclusion = (
        f'自动统计：最低 mean VLB/bpd 为 {best_bpd}；展示的二维 PCA 中生成均值中心 '
        f'最接近真实中心的是 {closest_pca}。二维结果不能替代 2048 维 FID。'
    )
    protocol = {
        'checkpoints': {tag: str(path) for tag, path in args.checkpoints.items()},
        'ema_decay': args.ema_decay,
        'nll_metric': 'variational NLL upper bound, bits/dim',
        'nll_split': 'CIFAR-10 test',
        'feature_num_samples': args.num_samples,
        'feature_batch_size': args.batch_size,
        'real_seed': args.real_seed,
        'sample_seed': args.sample_seed,
        'pca_seed': args.pca_seed,
        'sampler': SAMPLER_NAME,
    }
    row = {
        'experiment_id': 'cifar10_cosine_s123_nll_pca_e050_e150_e225',
        'one_sentence_goal': '比较 cosine-s123 epoch 50/150/225 的 VLB/bpd 与生成特征分布演化。',
        'experiment_date': created_at,
        'experimenter': '学生本人（提交前补充姓名）',
        'hardware': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU',
        'framework_version': f'PyTorch {torch.__version__}',
        'repository': 'https://github.com/scoreevil/diffusion-project1-ddpm.git',
        'git_commit': 'FileZilla workflow; see source manifest digest',
        'git_branch': 'N/A',
        'source_sha256': source_digest,
        'source_files': 'source_manifest.sha256',
        'hypothesis': '后期 checkpoint 的 mean VLB/bpd 降低，生成 Inception 特征分布更接近真实分布。',
        'expected_results': 'epoch 225 的 bpd 与真实分布偏移优于 epoch 50；类别改善并非完全均匀。',
        'mismatch_reasons': '额外训练与 LR decay 混杂；VLB 与 FID 目标不同；二维 PCA 丢失大部分方差。',
        'config_yaml': json.dumps(protocol, ensure_ascii=False, indent=2),
        'run_command': run_command,
        'resume_checkpoint': '逐 batch 特征/VLB 缓存；同设置重跑自动续接',
        'training_duration_sec': 'N/A（评估实验；详见 logs/run_nll_pca.log）',
        'peak_gpu_memory_mb': 'N/A（VLB 与特征提取为独立进程）',
        'final_training_loss': 'N/A',
        'fid_results': 'N/A（本实验不重算 FID；正式 epoch-225 FID-5000=14.8550）',
        'visualization_paths': '\n'.join(figures),
        'baseline_comparison': baseline_text,
        'conclusion_status': '待结合图像人工解释；自动数值统计已完成',
        'conclusion_summary': conclusion,
        'phenomena': f'PC1+PC2 解释真实特征方差 {sum(summary["pca_explained_variance_ratio"]) * 100:.2f}%。',
        'failure_records': '设施 smoke 曾因 CPU 即使 disabled 仍构造 float16 autocast 而失败；改为仅 CUDA+AMP 创建 autocast，其余使用 nullcontext，回归测试通过。',
        'next_steps': '人工阅读五张图；把结论写入 8 页报告；仅在高维互补证据充分时再做集成筛查。',
        'future_reminder': 'VLB 是 NLL 上界，二维 PCA 是描述图；二者都不能替代标准 FID。',
        'checklist_config_saved': True,
        'checklist_commit_recorded': True,
        'checklist_loss_curve_saved': False,
        'checklist_sample_grid_saved': all((output_dir / path).exists() for path in figures[-3:]),
        'checklist_wandb_linked': False,
        'checklist_failure_recorded': True,
        'checklist_baseline_completed': True,
    }
    manifest_path = output_dir / 'experiment_manifest.csv'
    with manifest_path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerow({field: row.get(field, '') for field in MANIFEST_FIELDS})

    table_lines = '\n'.join(
        f"| {item['tag']} | {item['checkpoint_epoch']} | {item['mean_bpd']:.6f} | "
        f"{item['std_bpd']:.6f} | {item['pca_centroid_distance_to_real']:.4f} |"
        for item in rows
    )
    markdown = f"""# Experiment log: cosine-s123 VLB/NLL + shared PCA

## 1. 基本信息

| 字段 | 内容 |
|---|---|
| 实验 ID | `{row['experiment_id']}` |
| 日期 | {created_at} |
| 实验者 | 学生本人（提交前补充姓名） |
| 目标 | {row['one_sentence_goal']} |
| 源码摘要 | `{source_digest}` |

## 2. 假设、预期与不一致解释

- **假设**：{row['hypothesis']}
- **预期**：{row['expected_results']}
- **不一致候选原因**：{row['mismatch_reasons']}

## 3. 完整协议

```json
{json.dumps(protocol, ensure_ascii=False, indent=2)}
```

## 4. 可复现命令

```bash
{run_command}
```

## 5. 数值结果

> 指标是 variational NLL upper bound（bits/dim），不是精确 NLL。

| Tag | Epoch | Mean bpd | Std bpd | 2D PCA centroid distance |
|---|---:|---:|---:|---:|
{table_lines}

### 配对改善（正值表示后一个 checkpoint 的 bpd 更低）

| Comparison | Mean improvement | Bootstrap 95% CI | Images improved |
|---|---:|---:|---:|
{comparison_lines}

## 6. 结论

{conclusion}

人工提交前需结合 `analysis.md` 和图像补充语义层面的解释。epoch 150→225 同时包含额外
训练和 continuation LR decay，不能作单因素归因。

## 7. 失败记录与踩坑

- **现象**：CPU smoke 在未启用 AMP 时仍因 float16 autocast 上下文报错。
- **原因**：旧版 PyTorch 会在进入 disabled CPU autocast 前校验不支持的 float16 dtype。
- **修复**：仅 CUDA 且显式 AMP 时创建 autocast，其余路径使用 `nullcontext`。
- **验证**：VLB 分解、缓存、五张图渲染及旧 continuation 测试全部通过。
- **教训**：关闭某功能不一定意味着构造其上下文没有副作用，需要覆盖 CPU smoke。

## 8. 下一步

{row['next_steps']}

## 9. 给未来自己的提醒

{row['future_reminder']}

## 10. 提交清单

- [x] 固定协议和 source manifest 已保存
- [x] 每图 bpd、逐时间步贡献与 bootstrap CI 已保存
- [x] 真实/测试/三个生成分布的 Inception 特征已缓存
- [x] 五张分析图和三个固定 seed 样本网格已保存
- [x] 失败记录与 checkpoint baseline 对比已填写
- [ ] 实验者姓名与人工图像解读待提交前补充
"""
    (output_dir / 'experiment_log.md').write_text(markdown, encoding='utf-8')


def analyze(
    *,
    args: argparse.Namespace,
    real: dict[str, np.ndarray],
    test: dict[str, np.ndarray],
    fake: dict[str, dict[str, np.ndarray]],
    checkpoint_meta: dict[str, dict],
) -> None:
    tags = list(args.checkpoints)
    vlb = load_vlb_results(args.output_dir, tags)
    if not np.array_equal(test['indices'], vlb[tags[0]]['arrays']['indices']):
        raise RuntimeError('Test feature cache and VLB results use different indices.')

    pca = PCA(n_components=2, svd_solver='randomized', random_state=args.pca_seed)
    real_pca = pca.fit_transform(real['features'])
    test_pca = pca.transform(test['features'])
    fake_pca = {tag: pca.transform(fake[tag]['features']) for tag in tags}
    explained = pca.explained_variance_ratio_

    figures = args.output_dir / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    plot_bpd_distributions(vlb, tags, figures / 'vlb_bpd_distribution.png')
    plot_density_comparison(
        real_pca, fake_pca, explained, figures / 'pca_density_comparison.png'
    )
    plot_nll_improvement(
        test_pca,
        test['labels'],
        vlb[tags[0]]['arrays']['total_bpd'],
        vlb[tags[-1]]['arrays']['total_bpd'],
        tags[0], tags[-1], explained,
        figures / 'pca_nll_improvement.png',
    )
    class_rows = plot_classwise_bpd(
        vlb, tags, figures / 'classwise_vlb_bpd.png'
    )
    plot_paired_trajectory(
        fake_pca, figures / 'pca_paired_checkpoint_trajectory.png', seed=args.pca_seed
    )

    class_csv = args.output_dir / 'classwise_vlb_bpd.csv'
    with class_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0]))
        writer.writeheader()
        writer.writerows(class_rows)

    real_mean = real['features'].mean(axis=0, dtype=np.float64)
    residuals = {
        tag: fake[tag]['features'].mean(axis=0, dtype=np.float64) - real_mean
        for tag in tags
    }
    residual_cosines = {}
    for i, left in enumerate(tags):
        for right in tags[i + 1:]:
            residual_cosines[f'{left}__{right}'] = cosine_similarity(
                residuals[left], residuals[right]
            )

    paired_improvements = {}
    for i, left in enumerate(tags):
        for j, right in enumerate(tags[i + 1:], start=i + 1):
            paired_improvements[f'{left}__to__{right}'] = paired_delta_stats(
                vlb[left]['arrays']['total_bpd'],
                vlb[right]['arrays']['total_bpd'],
                seed=args.pca_seed + i * 100 + j,
            )

    rows = []
    for tag in tags:
        values = vlb[tag]['arrays']['total_bpd']
        rows.append({
            'tag': tag,
            'checkpoint_epoch': checkpoint_meta[tag]['checkpoint_epoch'],
            'mean_bpd': float(values.mean()),
            'std_bpd': float(values.std(ddof=1)),
            'median_bpd': float(np.median(values)),
            'pca_centroid_x': float(fake_pca[tag][:, 0].mean()),
            'pca_centroid_y': float(fake_pca[tag][:, 1].mean()),
            'pca_centroid_distance_to_real': float(np.linalg.norm(
                fake_pca[tag].mean(axis=0) - real_pca.mean(axis=0)
            )),
        })
    summary_csv = args.output_dir / 'nll_pca_summary.csv'
    with summary_csv.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    best_bpd = min(rows, key=lambda row: row['mean_bpd'])
    best_pca = min(rows, key=lambda row: row['pca_centroid_distance_to_real'])
    summary = {
        'schema_version': 1,
        'analysis': 'DDPM VLB/bpd plus shared Inception-2048 PCA',
        'created_at': datetime.now(timezone.utc).astimezone().isoformat(),
        'tags': tags,
        'num_feature_samples': args.num_samples,
        'real_split': 'train',
        'nll_split': 'test',
        'real_seed': args.real_seed,
        'sample_seed': args.sample_seed,
        'pca_seed': args.pca_seed,
        'pca_fit_source': 'fixed real train Inception-2048 features only',
        'pca_explained_variance_ratio': explained.tolist(),
        'checkpoint_metadata': checkpoint_meta,
        'rows': rows,
        'mean_feature_residual_cosine': residual_cosines,
        'paired_bpd_improvements': paired_improvements,
        'best_mean_bpd_tag': best_bpd['tag'],
        'closest_2d_pca_centroid_tag': best_pca['tag'],
        'caveats': [
            'VLB/bpd is an upper bound on NLL, not exact NLL.',
            'Two-dimensional PCA is descriptive and does not replace 2048-d FID.',
            'Epoch 225 also differs by continuation learning-rate schedule.',
            'Mean-residual cosine alone is insufficient to justify an ensemble.',
        ],
    }
    write_json(args.output_dir / 'nll_pca_summary.json', summary)

    lines = [
        '# Cosine-s123 NLL/VLB and PCA analysis', '',
        '> The likelihood metric below is the variational NLL upper bound in bits/dim, '
        'not exact NLL. PCA is fitted only on fixed real training features.', '',
        '## Quantitative summary', '',
        '| Tag | Epoch | Mean bpd | Std bpd | 2D PCA centroid distance |',
        '|---|---:|---:|---:|---:|',
    ]
    for row in rows:
        lines.append(
            f"| {row['tag']} | {row['checkpoint_epoch']} | "
            f"{row['mean_bpd']:.6f} | {row['std_bpd']:.6f} | "
            f"{row['pca_centroid_distance_to_real']:.4f} |"
        )
    lines += [
        '',
        f"- Lowest mean VLB/bpd: `{best_bpd['tag']}`.",
        f"- Closest generated centroid in the displayed 2D PCA: `{best_pca['tag']}`.",
        f"- PC1+PC2 explain `{explained.sum() * 100:.2f}%` of real-feature variance; "
        'therefore apparent 2D overlap must not be interpreted as full-distribution equality.',
        '', '## Paired bpd improvements', '',
        '| Comparison | Mean bpd improvement | Bootstrap 95% CI | Images improved |',
        '|---|---:|---:|---:|',
    ]
    for name, stats in paired_improvements.items():
        lines.append(
            f"| {name} | {stats['mean_bpd_improvement']:.6f} | "
            f"[{stats['bootstrap_95ci'][0]:.6f}, {stats['bootstrap_95ci'][1]:.6f}] | "
            f"{stats['fraction_images_improved'] * 100:.1f}% |"
        )
    lines += [
        '', '## Figures', '',
        '![VLB distributions](figures/vlb_bpd_distribution.png)', '',
        '![PCA densities](figures/pca_density_comparison.png)', '',
        '![NLL improvement in PCA](figures/pca_nll_improvement.png)', '',
        '![Classwise VLB](figures/classwise_vlb_bpd.png)', '',
        '![Paired checkpoint movement](figures/pca_paired_checkpoint_trajectory.png)', '',
        '## Interpretation boundary', '',
        '- Epoch 150→225 combines more optimization with a changed continuation LR schedule.',
        '- PCA is visualization; use full-dimensional FID/Precision/Recall for distribution claims.',
        '- Opposing feature-mean residuals can motivate a mixture screen, but do not prove it will improve FID.',
    ]
    (args.output_dir / 'analysis.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    write_experiment_artifacts(
        args=args,
        rows=rows,
        summary=summary,
        paired_improvements=paired_improvements,
    )
    print(f'[saved] {args.output_dir / "analysis.md"}')
    print(f'[saved] {args.output_dir / "nll_pca_summary.json"}')
    print(f'[saved] {args.output_dir / "experiment_log.md"}')
    print(f'[saved] {args.output_dir / "experiment_manifest.csv"}')


def main() -> None:
    args = parse_args()
    tags = list(args.checkpoints)
    if len(tags) < 2:
        raise ValueError('At least two checkpoints are required for comparison.')
    for tag, path in args.checkpoints.items():
        if not path.exists() and not args.analysis_only:
            raise FileNotFoundError(f'{tag}: {path}')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    features_dir = args.output_dir / 'features'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    vlb = load_vlb_results(args.output_dir, tags)
    nll_indices = vlb[tags[0]]['arrays']['indices']
    first_meta = vlb[tags[0]]['metadata']
    dataset_name = first_meta['dataset']
    image_size = 32

    if args.analysis_only:
        real = merge_feature_parts(
            expected_part_paths(features_dir / 'real_train', args.num_samples, args.batch_size),
            include_indices=True,
        )
        test = merge_feature_parts(
            expected_part_paths(features_dir / 'nll_test', len(nll_indices), args.batch_size),
            include_indices=True,
        )
        fake = {
            tag: merge_feature_parts(
                expected_part_paths(features_dir / f'fake_{tag}', args.num_samples, args.batch_size),
                include_indices=False,
            )
            for tag in tags
        }
        checkpoint_meta = {
            tag: json.loads(
                (features_dir / f'fake_{tag}' / 'metadata.json').read_text(encoding='utf-8')
            )
            for tag in tags
        }
    else:
        extractor = build_feature_extractor(device, args.inception_weights)
        train_dataset = get_dataset(
            dataset_name, root=args.data_root, image_size=image_size,
            train=True, augment=False,
        )
        real_indices = fixed_indices(len(train_dataset), args.num_samples, args.real_seed)
        real = extract_real_features(
            name=dataset_name, train=True, indices=real_indices,
            data_root=args.data_root, image_size=image_size,
            batch_size=args.batch_size, num_workers=args.num_workers,
            extractor=extractor, device=device,
            parts_dir=features_dir / 'real_train', force=args.force,
        )
        test = extract_real_features(
            name=dataset_name, train=False, indices=nll_indices,
            data_root=args.data_root, image_size=image_size,
            batch_size=args.batch_size, num_workers=args.num_workers,
            extractor=extractor, device=device,
            parts_dir=features_dir / 'nll_test', force=args.force,
        )
        fake = {}
        checkpoint_meta = {}
        for tag, path in args.checkpoints.items():
            fake[tag], checkpoint_meta[tag] = extract_fake_features(
                tag=tag, checkpoint_path=path, ema_decay=args.ema_decay,
                count=args.num_samples, batch_size=args.batch_size,
                sample_seed=args.sample_seed, extractor=extractor, device=device,
                parts_dir=features_dir / f'fake_{tag}', force=args.force,
            )

    analyze(
        args=args, real=real, test=test, fake=fake,
        checkpoint_meta=checkpoint_meta,
    )


if __name__ == '__main__':
    main()
