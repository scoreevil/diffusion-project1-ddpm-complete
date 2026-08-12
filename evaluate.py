"""
DDPM 评估脚本：FID 计算

使用 torchmetrics 的 FrechetInceptionDistance 计算生成样本与真实样本的 FID。

依赖：
    pip install torchmetrics[image] torch-fidelity

用法：
    # 评估 checkpoint 上的 FID（生成 5000 张样本对比真实数据）
    python evaluate.py \
        --ckpt runs/exp_cifar10/ckpt/final.pt \
        --num_samples 5000 \
        --batch_size 64
"""

import argparse
import hashlib
import importlib.metadata
import json
import random
import time
from pathlib import Path
import torch

from schedule import DDPMSchedule
from diffusion import SAMPLER_NAME, p_sample_loop
from model import UNet
from dataset import get_dataset, denormalize
from utils.experiment_logging import record_fid_artifact
from utils.checkpoint_io import load_full_checkpoint, resolve_model_state_dict


def compute_fid(
    model,
    schedule,
    real_dataset,
    num_samples: int,
    batch_size: int,
    device: torch.device,
    image_size: int,
    in_channels: int,
    sample_seed: int = 42,
    real_seed: int = 0,
    num_workers: int = 4,
):
    """
    计算 FID（Frechet Inception Distance）。

    FID 衡量生成分布与真实分布在 Inception 特征空间上的距离，越低越好。
    建议至少 5000 样本以获得稳定值；CIFAR-10 论文标准是 50000。

    Returns:
        FID score (float)
    """
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError:
        raise ImportError(
            "需要安装 torchmetrics[image]:\n"
            "  pip install torchmetrics[image] torch-fidelity"
        )

    # FID 要求输入是 uint8 的 [0, 255] RGB 图（即使是灰度也要扩展到 3 通道）
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    fid.reset()

    # ─────────── 1. 喂入真实样本 ───────────
    print(f"[FID] Loading {num_samples} real samples...")
    if num_samples > len(real_dataset):
        raise ValueError(
            f"num_samples={num_samples} exceeds real dataset size={len(real_dataset)}"
        )

    # 固定真实样本子集。不同模型只要 real_seed 相同，就使用完全相同的真实图像。
    real_generator = torch.Generator().manual_seed(real_seed)
    real_indices = torch.randperm(
        len(real_dataset), generator=real_generator
    )[:num_samples].tolist()
    real_subset = torch.utils.data.Subset(real_dataset, real_indices)
    real_loader = torch.utils.data.DataLoader(
        real_subset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, drop_last=False,
        persistent_workers=num_workers > 0,
    )

    n_real_loaded = 0
    for batch in real_loader:
        x = batch.to(device)
        # [-1,1] → [0, 255] uint8
        x = denormalize(x)
        if in_channels == 1:
            x = x.repeat(1, 3, 1, 1)
        x_uint8 = (x * 255).clamp(0, 255).to(torch.uint8)
        fid.update(x_uint8, real=True)
        n_real_loaded += x.shape[0]
    print(f"[FID] Real samples loaded: {n_real_loaded}")
    assert n_real_loaded == num_samples

    # ─────────── 2. 生成样本 ───────────
    print(f"[FID] Generating {num_samples} fake samples...")
    # 真实数据加载不应影响生成随机数；每次评估都从明确的采样 seed 开始。
    random.seed(sample_seed)
    torch.manual_seed(sample_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(sample_seed)
    n_generated = 0
    while n_generated < num_samples:
        bs = min(batch_size, num_samples - n_generated)
        with torch.no_grad():
            samples = p_sample_loop(
                model,
                shape=(bs, in_channels, image_size, image_size),
                schedule=schedule,
                device=device,
            )
        samples = denormalize(samples)
        if in_channels == 1:
            samples = samples.repeat(1, 3, 1, 1)
        samples_uint8 = (samples * 255).clamp(0, 255).to(torch.uint8)
        fid.update(samples_uint8, real=False)
        n_generated += bs
        if n_generated % (batch_size * 10) == 0 or n_generated >= num_samples:
            print(f"  generated {n_generated}/{num_samples}")

    # ─────────── 3. 计算 FID ───────────
    score = fid.compute().item()
    return score, real_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=5000,
                        help='Samples for FID (recommend >=5000)')
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--no_ema', action='store_true')
    parser.add_argument(
        '--ema_decay', type=float, default=None,
        help='Select a specific EMA decay from a multi-EMA checkpoint',
    )
    parser.add_argument(
        '--result_dir', type=Path, default=None,
        help='Optional result directory (default: checkpoint directory)',
    )
    parser.add_argument(
        '--result_tag', type=str, default=None,
        help='Optional filename prefix needed when sweeping multiple checkpoints',
    )
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--real_seed', type=int, default=0,
                        help='Seed selecting the fixed real-image subset')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--data_root', type=str, default='./data')
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载 checkpoint
    ckpt = load_full_checkpoint(args.ckpt, map_location='cpu')
    cfg = ckpt['config']

    model = UNet(**cfg['model']).to(device)
    schedule = DDPMSchedule(**cfg['diffusion']).to(device)

    state_dict, weight_type, selected_ema_decay = resolve_model_state_dict(
        ckpt,
        use_ema=not args.no_ema,
        ema_decay=args.ema_decay,
    )
    model.load_state_dict(state_dict)
    model.eval()
    print(f"[model] Loaded {weight_type} weights from {args.ckpt}")

    # 真实数据集
    image_size = cfg['model']['image_size']
    in_channels = cfg['model']['in_channels']
    real_dataset = get_dataset(
        cfg['dataset']['name'],
        root=args.data_root,
        image_size=image_size,
        train=True,
        augment=False,
    )

    # 计算 FID
    evaluation_start = time.time()
    fid_score, real_indices = compute_fid(
        model=model,
        schedule=schedule,
        real_dataset=real_dataset,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        device=device,
        image_size=image_size,
        in_channels=in_channels,
        sample_seed=args.seed,
        real_seed=args.real_seed,
        num_workers=args.num_workers,
    )
    elapsed_sec = time.time() - evaluation_start

    print("\n" + "=" * 50)
    print(f"FID @ {args.num_samples} samples: {fid_score:.4f}")
    print(f"Weights: {weight_type}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Elapsed: {elapsed_sec:.1f} s")
    print("=" * 50)

    # 保存到文件（便于实验日志）
    result_stem = f'fid_{args.num_samples}_{weight_type}_{SAMPLER_NAME}_seed{args.seed}'
    if args.result_tag:
        result_stem = f'{args.result_tag}_{result_stem}'
    result_dir = args.result_dir or Path(args.ckpt).parent
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f'{result_stem}.txt'
    with open(result_path, 'w', encoding='utf-8') as f:
        f.write(f"FID: {fid_score:.4f}\n")
        f.write(f"num_samples: {args.num_samples}\n")
        f.write(f"weights: {weight_type}\n")
        f.write(f"ema_decay: {selected_ema_decay}\n")
        f.write(f"ckpt: {args.ckpt}\n")
        f.write(f"seed: {args.seed}\n")
        f.write(f"real_seed: {args.real_seed}\n")
        f.write(f"sampler: {SAMPLER_NAME}\n")
    metadata_path = result_dir / f'{result_stem}.json'
    run_dir = Path(args.ckpt).resolve().parent.parent
    environment_path = run_dir / 'environment.json'
    training_environment = (
        json.loads(environment_path.read_text(encoding='utf-8'))
        if environment_path.exists() else {}
    )
    real_indices_sha256 = hashlib.sha256(
        json.dumps(real_indices, separators=(',', ':')).encode('utf-8')
    ).hexdigest()
    package_versions = {}
    for package in ('torchmetrics', 'torch-fidelity'):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump({
            'fid': fid_score,
            'num_samples': args.num_samples,
            'weights': weight_type,
            'ema_decay': selected_ema_decay,
            'checkpoint': str(Path(args.ckpt).resolve()),
            'checkpoint_epoch': int(ckpt.get('epoch', -1)) + 1,
            'checkpoint_global_step': int(ckpt.get('global_step', -1)),
            'sample_seed': args.seed,
            'real_seed': args.real_seed,
            'real_indices': real_indices,
            'real_indices_sha256': real_indices_sha256,
            'batch_size': args.batch_size,
            'num_workers': args.num_workers,
            'elapsed_sec': elapsed_sec,
            'dataset': cfg['dataset']['name'],
            'training_seed': cfg.get('seed'),
            'beta_schedule': cfg['diffusion'].get('beta_schedule'),
            'sampler': SAMPLER_NAME,
            'clip_x0': True,
            'training_source_sha256': training_environment.get('source_sha256'),
            'torch': torch.__version__,
            'package_versions': package_versions,
            'fid_protocol': (
                'torchmetrics FrechetInceptionDistance feature=2048 '
                f'normalize=False sampler={SAMPLER_NAME}'
            ),
        }, f, indent=2)
    print(f"[saved] {result_path}")
    print(f"[saved] {metadata_path}")
    record_fid_artifact(
        output_dir=run_dir,
        fid=fid_score,
        num_samples=args.num_samples,
        weight_type=weight_type,
        sample_seed=args.seed,
        sampler=SAMPLER_NAME,
    )


if __name__ == '__main__':
    main()
