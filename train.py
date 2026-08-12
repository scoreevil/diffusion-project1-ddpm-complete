"""
DDPM 训练脚本

完整训练流程，包含：
- 混合精度（fp16/bf16）
- EMA（指数移动平均）
- 梯度裁剪
- WandB 日志
- 周期性采样可视化
- Checkpoint 保存与恢复

用法：
    python train.py --config configs/mnist.yaml

学生不需要修改本文件即可运行，但建议读懂训练循环结构。
"""

import argparse
import csv
import copy
import hashlib
import json
import math
import platform
import random
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
import torchvision.utils as vutils

from schedule import DDPMSchedule
from diffusion import p_losses, p_sample_loop
from model import UNet
from dataset import get_dataloader, denormalize
from utils.checkpoint_io import ema_decay_key, load_full_checkpoint
from utils.experiment_logging import (
    finalize_training_artifacts,
    initialize_experiment_artifacts,
)


METRIC_FIELDS = [
    'timestamp', 'epoch', 'batch_idx', 'global_step', 'loss', 'lr',
    'grad_norm', 'steps_per_sec', 'elapsed_sec', 'peak_gpu_memory_mb',
]
EPOCH_METRIC_FIELDS = [
    'timestamp', 'epoch', 'global_step', 'mean_loss', 'epoch_time_sec',
    'lr', 'peak_gpu_memory_mb',
]


def set_seed(seed: int, deterministic: bool = False):
    """设置训练涉及的主要随机源。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


def capture_rng_state() -> Dict[str, Any]:
    state = {
        'python': random.getstate(),
        'numpy': np.random.get_state(),
        'torch': torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]):
    if not state:
        return
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if torch.cuda.is_available() and 'cuda' in state:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def append_csv(path: Path, row: Dict[str, Any], fieldnames):
    write_header = not path.exists() or path.stat().st_size == 0
    with open(path, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def plot_loss_curve(metrics_path: Path, output_path: Path):
    """由持久化 CSV 重建曲线，恢复训练后也能得到完整图。"""
    if not metrics_path.exists():
        return
    steps, losses = [], []
    with open(metrics_path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            steps.append(int(row['global_step']))
            losses.append(float(row['loss']))
    if not losses:
        return

    import matplotlib.pyplot as plt

    values = np.asarray(losses, dtype=np.float64)
    window = min(20, len(values))
    smooth = np.convolve(values, np.ones(window) / window, mode='valid')
    smooth_steps = steps[window - 1:]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(steps, values, alpha=0.3, linewidth=1, label='logged loss')
    ax.plot(smooth_steps, smooth, linewidth=2, label=f'moving average ({window})')
    ax.set_xlabel('global step')
    ax.set_ylabel('noise-prediction MSE')
    ax.set_title('DDPM training loss')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def save_environment(output_dir: Path, device: torch.device):
    def git_value(args):
        try:
            return subprocess.check_output(
                ['git', *args], text=True, stderr=subprocess.DEVNULL
            ).strip() or None
        except Exception:
            return None

    project_root = Path(__file__).resolve().parent
    source_paths = sorted(
        [p for p in project_root.glob('*.py') if p.name != 'test.py']
        + list((project_root / 'model').glob('*.py'))
        + [
            p for p in (
                project_root / 'utils' / '__init__.py',
                project_root / 'utils' / 'checkpoint_io.py',
                project_root / 'utils' / 'experiment_logging.py',
                project_root / 'scripts' / 'run_cifar_six.sh',
                project_root / 'scripts' / 'train_cifar_continuation.sh',
                project_root / 'scripts' / 'screen_cifar_checkpoints.sh',
                project_root / 'scripts' / 'evaluate_cifar_continuation_selected.sh',
                project_root / 'scripts' / 'evaluate_cifar_continuation_posthoc.sh',
                project_root / 'requirements-experiment.txt',
            ) if p.exists()
        ],
        key=lambda p: p.relative_to(project_root).as_posix(),
    )
    source_hasher = hashlib.sha256()
    source_files = []
    for path in source_paths:
        relative = path.relative_to(project_root).as_posix()
        source_files.append(relative)
        source_hasher.update(relative.encode('utf-8'))
        source_hasher.update(b'\0')
        source_hasher.update(path.read_bytes())
        source_hasher.update(b'\0')

    commit = git_value(['rev-parse', 'HEAD'])
    try:
        tracked_status = subprocess.check_output(
            ['git', 'status', '--porcelain', '--untracked-files=no'],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_tracked_dirty = bool(tracked_status)
    except Exception:
        git_tracked_dirty = None
    info = {
        'created_at': datetime.now().astimezone().isoformat(),
        'python': sys.version,
        'platform': platform.platform(),
        'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'device': str(device),
        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'git_commit': commit,
        'git_branch': git_value(['branch', '--show-current']),
        'git_remote': git_value(['config', '--get', 'remote.origin.url']),
        'git_tracked_dirty': git_tracked_dirty,
        'source_sha256': source_hasher.hexdigest(),
        'source_files': source_files,
    }
    with open(output_dir / 'environment.json', 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return info


@torch.no_grad()
def save_sample_grid(
    model, schedule, cfg, device, save_path: Path,
    num_samples: int, batch_size: int, seed: int,
):
    """固定 seed 采样，且不改变后续训练的随机数状态。"""
    rng_state = capture_rng_state()
    was_training = model.training
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model.eval()
    chunks = []
    remaining = num_samples
    while remaining > 0:
        bs = min(batch_size, remaining)
        chunk = p_sample_loop(
            model,
            shape=(
                bs,
                cfg['model']['in_channels'],
                cfg['model']['image_size'],
                cfg['model']['image_size'],
            ),
            schedule=schedule,
            device=device,
        )
        chunks.append(denormalize(chunk).cpu())
        remaining -= bs

    samples = torch.cat(chunks, dim=0)
    nrow = max(1, int(math.sqrt(num_samples)))
    grid = vutils.make_grid(samples, nrow=nrow, padding=2)
    vutils.save_image(grid, save_path)
    if was_training:
        model.train()
    restore_rng_state(rng_state)
    return grid


# ============================================================================
# EMA helper
# ============================================================================
class EMA:
    """
    Exponential Moving Average for model parameters.

    用法：
        ema = EMA(model, decay=0.9999)
        # 训练循环中：
        loss.backward(); optimizer.step()
        ema.update(model)
        # 采样时：
        ema_model = ema.copy_to(model)
        samples = sample(ema_model, ...)
    """

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        # 用 deepcopy 而非 state_dict，确保 buffer 也被复制
        self.ema_model = copy.deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.mul_(self.decay).add_(p.data, alpha=1 - self.decay)
        # buffer（如 batchnorm running stats）直接复制
        for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, sd):
        self.ema_model.load_state_dict(sd)


class MultiEMA:
    """Maintain one or more EMA models while preserving the legacy ``ema`` key."""

    def __init__(self, model: nn.Module, decays, primary_decay: float):
        normalized = []
        for decay in decays:
            value = float(decay)
            if not 0.0 < value < 1.0:
                raise ValueError(f'EMA decay must be in (0, 1), got {value}')
            if ema_decay_key(value) not in {ema_decay_key(x) for x in normalized}:
                normalized.append(value)
        self.primary_decay = float(primary_decay)
        if ema_decay_key(self.primary_decay) not in {
            ema_decay_key(x) for x in normalized
        }:
            normalized.append(self.primary_decay)
        self.emas = {
            ema_decay_key(decay): EMA(model, decay=decay)
            for decay in normalized
        }
        self.initialization = {
            key: 'model_initialization' for key in self.emas
        }

    @property
    def primary_key(self):
        return ema_decay_key(self.primary_decay)

    @property
    def ema_model(self):
        return self.emas[self.primary_key].ema_model

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema in self.emas.values():
            ema.update(model)

    def state_dict(self):
        """Legacy-compatible primary EMA state."""
        return self.emas[self.primary_key].state_dict()

    def all_state_dicts(self):
        return {key: ema.state_dict() for key, ema in self.emas.items()}

    def load_from_checkpoint(self, checkpoint, resume_step: int):
        """Load matching EMA states; initialize newly requested decays from raw."""
        saved_multi = checkpoint.get('emas', {})
        saved_initialization = checkpoint.get('ema_initialization', {})
        configured_decay = checkpoint.get('config', {}).get('ema_decay')
        for key, ema in self.emas.items():
            state = saved_multi.get(key)
            source = None
            if state is None:
                for saved_key, saved_state in saved_multi.items():
                    if abs(float(saved_key) - float(key)) <= 1e-12:
                        state = saved_state
                        break
            if state is not None:
                source = saved_initialization.get(key, f'checkpoint:emas[{key}]')
            elif (
                'ema' in checkpoint
                and configured_decay is not None
                and abs(float(configured_decay) - float(key)) <= 1e-12
            ):
                state = checkpoint['ema']
                source = 'checkpoint:legacy_ema'

            if state is not None:
                ema.load_state_dict(state)
                self.initialization[key] = source
            else:
                # EMA was constructed after loading the raw model, so its current
                # state is exactly the raw checkpoint state.
                self.initialization[key] = f'raw_model_at_resume_step_{resume_step}'


class ContinuationCosineScheduler:
    """Cosine LR defined by absolute global step for interruption-safe continuation."""

    def __init__(
        self,
        optimizer,
        *,
        start_step: int,
        end_step: int,
        start_lr: float,
        end_lr: float,
    ):
        if not 0 <= start_step < end_step:
            raise ValueError('continuation cosine requires 0 <= start_step < end_step')
        if not 0 <= end_lr <= start_lr:
            raise ValueError('continuation cosine requires 0 <= end_lr <= start_lr')
        self.optimizer = optimizer
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        self.start_lr = float(start_lr)
        self.end_lr = float(end_lr)
        self.last_step = self.start_step

    def _lr_at(self, global_step: int):
        progress = (global_step - self.start_step) / (
            self.end_step - self.start_step
        )
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.end_lr + (self.start_lr - self.end_lr) * cosine

    def step(self, global_step: int):
        self.last_step = int(global_step)
        lr = self._lr_at(self.last_step)
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        return lr

    def state_dict(self):
        return {
            'type': 'continuation_cosine_absolute_step',
            'start_step': self.start_step,
            'end_step': self.end_step,
            'start_lr': self.start_lr,
            'end_lr': self.end_lr,
            'last_step': self.last_step,
        }


def build_checkpoint(
    *, model, optimizer, cfg, epoch, batch_idx, global_step,
    epoch_complete, elapsed_sec, ema=None, scaler=None, scheduler_lr=None,
    data_generator=None,
):
    checkpoint = {
        'epoch': epoch,
        'batch_idx': batch_idx,
        'epoch_complete': epoch_complete,
        'global_step': global_step,
        'elapsed_sec': elapsed_sec,
        'model': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'config': cfg,
        'rng_state': capture_rng_state(),
    }
    if ema is not None:
        if isinstance(ema, MultiEMA):
            all_ema_states = ema.all_state_dicts()
            checkpoint['emas'] = all_ema_states
            # Reference the same primary mapping instead of serializing a third
            # EMA copy solely for backward compatibility.
            checkpoint['ema'] = all_ema_states[ema.primary_key]
            checkpoint['ema_decays'] = [float(key) for key in ema.emas]
            checkpoint['ema_primary_decay'] = ema.primary_decay
            checkpoint['ema_initialization'] = dict(ema.initialization)
        else:
            checkpoint['ema'] = ema.state_dict()
    if scaler is not None and scaler.is_enabled():
        checkpoint['scaler'] = scaler.state_dict()
    if scheduler_lr is not None:
        checkpoint['lr_scheduler'] = scheduler_lr.state_dict()
    if data_generator is not None:
        checkpoint['data_generator_state'] = data_generator.get_state()
    return checkpoint


def save_checkpoint(path: Path, **kwargs):
    torch.save(build_checkpoint(**kwargs), path)
    print(f"  [ckpt] saved to {path}")


# ============================================================================
# 主训练函数
# ============================================================================
def train(cfg: Dict[str, Any], resume_path: str = None):
    # ─────────── 准备工作 ───────────
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(cfg['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'samples').mkdir(exist_ok=True)
    (output_dir / 'ckpt').mkdir(exist_ok=True)

    # 随机种子
    seed = cfg.get('seed', 42)
    deterministic = cfg.get('deterministic', False)
    set_seed(seed, deterministic=deterministic)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # 保存配置
    with open(output_dir / 'config.yaml', 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    environment = save_environment(output_dir, device)
    initialize_experiment_artifacts(
        output_dir=output_dir,
        cfg=cfg,
        environment=environment,
        run_command=shlex.join([sys.executable, *sys.argv]),
        resume_checkpoint=resume_path,
    )

    # ─────────── 数据 ───────────
    data_generator = torch.Generator()
    data_generator.manual_seed(seed)
    loader = get_dataloader(
        name=cfg['dataset']['name'],
        batch_size=cfg['dataset']['batch_size'],
        root=cfg['dataset'].get('root', './data'),
        image_size=cfg['dataset'].get('image_size', None),
        num_workers=cfg['dataset'].get('num_workers', 4),
        pin_memory=device.type == 'cuda',
        generator=data_generator,
        # 重启 worker 会使 epoch 边界恢复可复现；正式 deterministic 实验使用。
        persistent_workers=(
            cfg['dataset'].get('num_workers', 4) > 0 and not deterministic
        ),
    )
    print(f"[data] {cfg['dataset']['name']}: {len(loader.dataset)} samples")

    # ─────────── 模型 ───────────
    model = UNet(**cfg['model']).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] UNet param count: {n_params/1e6:.2f}M")

    # ─────────── Schedule ───────────
    schedule = DDPMSchedule(**cfg['diffusion']).to(device)
    print(f"[schedule] T={schedule.T}, type={cfg['diffusion'].get('beta_schedule', 'linear')}")

    # ─────────── Optimizer ───────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg['optimizer']['lr'],
        weight_decay=cfg['optimizer'].get('weight_decay', 0.0),
        betas=(0.9, 0.999),
    )

    # 常规训练沿用 warmup；续训实验使用按绝对 global step 定义的 cosine。
    continuation_lr_cfg = cfg['optimizer'].get('continuation_cosine')
    warmup_steps = cfg['optimizer'].get('warmup_steps', 0)
    if continuation_lr_cfg is not None and warmup_steps > 0:
        raise ValueError('continuation_cosine and warmup_steps cannot both be enabled')
    if continuation_lr_cfg is None and warmup_steps > 0:
        def lr_lambda(step):
            return min(step / warmup_steps, 1.0)
        scheduler_lr = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        scheduler_lr = None

    # ─────────── 混合精度 ───────────
    precision = str(cfg.get('mixed_precision', 'no')).lower()
    use_amp = precision in ['fp16', 'bf16']
    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    scaler = GradScaler(enabled=(use_amp and amp_dtype == torch.float16))

    # ─────────── 恢复训练 ───────────
    global_step = 0
    start_epoch = 0
    elapsed_before_resume = 0.0
    checkpoint = None
    if resume_path is not None:
        checkpoint = load_full_checkpoint(resume_path, map_location=device)
        saved_cfg = checkpoint.get('config', {})
        for key in ('model', 'diffusion'):
            if saved_cfg.get(key) != cfg.get(key):
                raise ValueError(
                    f"Resume config mismatch in '{key}'. Use the checkpoint's original config."
                )
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        if scaler.is_enabled() and 'scaler' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler'])
        if (
            continuation_lr_cfg is None
            and scheduler_lr is not None
            and 'lr_scheduler' in checkpoint
        ):
            scheduler_lr.load_state_dict(checkpoint['lr_scheduler'])

        global_step = checkpoint.get('global_step', 0)
        saved_epoch = checkpoint.get('epoch', -1)
        if checkpoint.get('epoch_complete', False):
            start_epoch = saved_epoch + 1
        else:
            start_epoch = saved_epoch
            print(
                "[resume] WARNING: this is a mid-epoch checkpoint; the saved epoch "
                "will restart from its beginning. Prefer ckpt/last.pt for rigorous runs."
            )
        if cfg['training'].get('inherit_elapsed_on_resume', True):
            elapsed_before_resume = checkpoint.get('elapsed_sec', 0.0)
        if 'data_generator_state' in checkpoint:
            data_generator.set_state(checkpoint['data_generator_state'].cpu())
        restore_rng_state(checkpoint.get('rng_state'))
        print(
            f"[resume] loaded {resume_path}; start_epoch={start_epoch}, "
            f"global_step={global_step}"
        )

    # ─────────── EMA ───────────
    primary_ema_decay = float(cfg.get('ema_decay', 0))
    configured_ema_decays = cfg.get('ema_decays')
    if configured_ema_decays is None:
        configured_ema_decays = [primary_ema_decay] if primary_ema_decay > 0 else []
    use_ema = primary_ema_decay > 0 or bool(configured_ema_decays)
    if use_ema and primary_ema_decay <= 0:
        primary_ema_decay = float(configured_ema_decays[-1])
    ema = (
        MultiEMA(model, configured_ema_decays, primary_ema_decay)
        if use_ema else None
    )
    if ema is not None and checkpoint is not None:
        ema.load_from_checkpoint(checkpoint, resume_step=global_step)
    if ema is not None:
        print(
            f"[ema] primary={ema.primary_key}; decays={list(ema.emas)}; "
            f"initialization={ema.initialization}"
        )

    # 续训 LR 不继承旧 warmup scheduler，而由当前绝对 step 唯一决定。因此从
    # epoch-200 源 checkpoint 或本续训目录的 last.pt 恢复会得到相同 LR。
    if continuation_lr_cfg is not None:
        if resume_path is None:
            raise ValueError('continuation_cosine requires --resume')
        start_lr_epoch = int(continuation_lr_cfg['start_epoch'])
        end_lr_epoch = int(continuation_lr_cfg['end_epoch'])
        if int(cfg['training']['num_epochs']) != end_lr_epoch:
            raise ValueError('training.num_epochs must equal continuation_cosine.end_epoch')
        start_step = start_lr_epoch * len(loader)
        end_step = end_lr_epoch * len(loader)
        if global_step < start_step or global_step > end_step:
            raise ValueError(
                f'resume global_step={global_step} is outside continuation range '
                f'[{start_step}, {end_step}]'
            )
        scheduler_lr = ContinuationCosineScheduler(
            optimizer,
            start_step=start_step,
            end_step=end_step,
            start_lr=float(continuation_lr_cfg.get('start_lr', cfg['optimizer']['lr'])),
            end_lr=float(continuation_lr_cfg['end_lr']),
        )
        lr_now = scheduler_lr.step(global_step)
        print(
            f'[lr] continuation cosine: steps {start_step}->{end_step}, '
            f'lr {scheduler_lr.start_lr:.2e}->{scheduler_lr.end_lr:.2e}; '
            f'current={lr_now:.2e}'
        )

    # ─────────── WandB（可选） ───────────
    use_wandb = cfg.get('wandb', {}).get('enabled', False)
    if use_wandb:
        import wandb
        wandb.init(
            project=cfg['wandb'].get('project', 'ddpm-course'),
            name=cfg['wandb'].get('run_name', None),
            config=cfg,
        )

    # ─────────── 训练循环 ───────────
    num_epochs = cfg['training']['num_epochs']
    log_every = cfg['training'].get('log_every', 50)
    sample_every = cfg['training'].get('sample_every', 1000)
    ckpt_every = cfg['training'].get('ckpt_every', 5000)
    epoch_ckpt_every = cfg['training'].get('epoch_ckpt_every', 10)
    grad_clip = cfg['training'].get('grad_clip', 1.0)
    max_steps = cfg['training'].get('max_steps', None)
    sample_seed = cfg.get('sample_seed', 12345)
    metrics_path = output_dir / 'metrics.csv'
    epoch_metrics_path = output_dir / 'epoch_metrics.csv'

    session_start = time.time()
    resume_step = global_step
    last_epoch = start_epoch - 1
    last_epoch_complete = False
    final_epoch_loss = float('nan')
    stop_training = False
    print(
        f"[train] Starting at epoch {start_epoch}; target={num_epochs} epochs, "
        f"global_step={global_step}"
    )

    for epoch in range(start_epoch, num_epochs):
        model.train()
        epoch_start = time.time()
        epoch_loss_sum = torch.zeros((), device=device)
        epoch_batches = 0
        for batch_idx, x0 in enumerate(loader):
            x0 = x0.to(device, non_blocking=True)
            B = x0.shape[0]

            # 随机时间步
            t = torch.randint(0, schedule.T, (B,), device=device).long()

            # Forward + Loss
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp, dtype=amp_dtype):
                loss = p_losses(model, x0, t, schedule)

            # Backward
            if use_amp and amp_dtype == torch.float16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            if scheduler_lr is not None:
                if isinstance(scheduler_lr, ContinuationCosineScheduler):
                    scheduler_lr.step(global_step + 1)
                else:
                    scheduler_lr.step()

            # EMA update
            if ema is not None:
                ema.update(model)

            global_step += 1
            epoch_loss_sum += loss.detach()
            epoch_batches += 1

            # ─────────── Logging ───────────
            if global_step % log_every == 0:
                session_elapsed = time.time() - session_start
                elapsed = elapsed_before_resume + session_elapsed
                steps_per_sec = (global_step - resume_step) / max(session_elapsed, 1e-9)
                lr_now = optimizer.param_groups[0]['lr']
                loss_value = loss.detach().item()
                grad_norm_value = float(grad_norm.detach().item())
                peak_memory_mb = (
                    torch.cuda.max_memory_allocated() / 1024 ** 2
                    if device.type == 'cuda' else 0.0
                )
                print(f"[ep {epoch:03d} step {global_step:06d}] "
                      f"loss={loss_value:.4f} lr={lr_now:.2e} "
                      f"({steps_per_sec:.1f} step/s)")
                append_csv(metrics_path, {
                    'timestamp': datetime.now().astimezone().isoformat(),
                    'epoch': epoch,
                    'batch_idx': batch_idx,
                    'global_step': global_step,
                    'loss': loss_value,
                    'lr': lr_now,
                    'grad_norm': grad_norm_value,
                    'steps_per_sec': steps_per_sec,
                    'elapsed_sec': elapsed,
                    'peak_gpu_memory_mb': peak_memory_mb,
                }, METRIC_FIELDS)
                if use_wandb:
                    wandb.log({
                        'loss': loss_value,
                        'lr': lr_now,
                        'epoch': epoch,
                        'grad_norm': grad_norm_value,
                        'steps_per_sec': steps_per_sec,
                        'peak_gpu_memory_mb': peak_memory_mb,
                    }, step=global_step)

            # ─────────── Sampling ───────────
            if sample_every > 0 and global_step % sample_every == 0:
                sample_model = ema.ema_model if ema is not None else model
                save_path = output_dir / 'samples' / f'step_{global_step:06d}.png'
                grid = save_sample_grid(
                    sample_model, schedule, cfg, device, save_path,
                    num_samples=16, batch_size=16, seed=sample_seed,
                )
                print(f"  [sample] saved to {save_path}")
                if use_wandb:
                    wandb.log({'samples': wandb.Image(grid)}, step=global_step)

            # ─────────── Checkpoint ───────────
            if ckpt_every > 0 and global_step % ckpt_every == 0:
                ckpt_path = output_dir / 'ckpt' / f'step_{global_step:06d}.pt'
                save_checkpoint(
                    ckpt_path, model=model, optimizer=optimizer, cfg=cfg,
                    epoch=epoch, batch_idx=batch_idx, global_step=global_step,
                    epoch_complete=False,
                    elapsed_sec=elapsed_before_resume + time.time() - session_start,
                    ema=ema, scaler=scaler, scheduler_lr=scheduler_lr,
                    data_generator=data_generator,
                )

            if max_steps is not None and global_step >= max_steps:
                stop_training = True
                break

        if epoch_batches == 0:
            break

        last_epoch = epoch
        last_epoch_complete = epoch_batches == len(loader)
        epoch_mean_loss = (epoch_loss_sum / epoch_batches).item()
        final_epoch_loss = epoch_mean_loss
        epoch_time = time.time() - epoch_start
        lr_now = optimizer.param_groups[0]['lr']
        peak_memory_mb = (
            torch.cuda.max_memory_allocated() / 1024 ** 2
            if device.type == 'cuda' else 0.0
        )
        append_csv(epoch_metrics_path, {
            'timestamp': datetime.now().astimezone().isoformat(),
            'epoch': epoch,
            'global_step': global_step,
            'mean_loss': epoch_mean_loss,
            'epoch_time_sec': epoch_time,
            'lr': lr_now,
            'peak_gpu_memory_mb': peak_memory_mb,
        }, EPOCH_METRIC_FIELDS)
        plot_loss_curve(metrics_path, output_dir / 'loss_curve.png')
        print(
            f"[epoch {epoch:03d}] mean_loss={epoch_mean_loss:.4f}, "
            f"time={epoch_time / 60:.1f} min"
        )

        # last.pt 是推荐的恢复点：它总是在完整 epoch 结束后生成。
        checkpoint_kwargs = dict(
            model=model, optimizer=optimizer, cfg=cfg,
            epoch=epoch, batch_idx=epoch_batches - 1, global_step=global_step,
            epoch_complete=last_epoch_complete,
            elapsed_sec=elapsed_before_resume + time.time() - session_start,
            ema=ema, scaler=scaler, scheduler_lr=scheduler_lr,
            data_generator=data_generator,
        )
        resume_name = 'last.pt' if last_epoch_complete else 'stopped_mid_epoch.pt'
        save_checkpoint(output_dir / 'ckpt' / resume_name, **checkpoint_kwargs)
        if (
            last_epoch_complete
            and epoch_ckpt_every > 0
            and (epoch + 1) % epoch_ckpt_every == 0
        ):
            save_checkpoint(
                output_dir / 'ckpt' / f'epoch_{epoch + 1:03d}.pt',
                **checkpoint_kwargs,
            )

        if stop_training:
            print(f"[train] max_steps={max_steps} reached")
            break

    # ─────────── 训练结束 ───────────
    final_ckpt = output_dir / 'ckpt' / 'final.pt'
    save_checkpoint(
        final_ckpt, model=model, optimizer=optimizer, cfg=cfg,
        epoch=last_epoch, batch_idx=-1, global_step=global_step,
        epoch_complete=last_epoch_complete,
        elapsed_sec=elapsed_before_resume + time.time() - session_start,
        ema=ema, scaler=scaler, scheduler_lr=scheduler_lr,
        data_generator=data_generator,
    )
    plot_loss_curve(metrics_path, output_dir / 'loss_curve.png')

    # 交付要求中的最终 64 图网格；分批生成以避免显存峰值过高。
    final_num_samples = cfg['training'].get('final_num_samples', 64)
    if final_num_samples > 0:
        sample_model = ema.ema_model if ema is not None else model
        final_grid_path = output_dir / 'samples_final.png'
        save_sample_grid(
            sample_model, schedule, cfg, device, final_grid_path,
            num_samples=final_num_samples,
            batch_size=cfg['training'].get('final_sample_batch_size', 16),
            seed=sample_seed,
        )
        print(f"[done] Final sample grid saved to {final_grid_path}")

    print(f"\n[done] Final checkpoint saved to {final_ckpt}")
    total_elapsed = elapsed_before_resume + time.time() - session_start
    peak_memory_mb = (
        torch.cuda.max_memory_allocated() / 1024 ** 2
        if device.type == 'cuda' else 0.0
    )
    finalize_training_artifacts(
        output_dir=output_dir,
        duration_sec=total_elapsed,
        peak_gpu_memory_mb=peak_memory_mb,
        final_training_loss=final_epoch_loss,
    )
    print(f"[done] Total recorded training time: {total_elapsed/60:.1f} min")

    if use_wandb:
        wandb.finish()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='YAML config file')
    parser.add_argument('--output_dir', type=str, default=None, help='覆盖配置中的 output_dir')
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--resume', type=str, default=None, help='checkpoint to resume from')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='Optional smoke-test limit')
    parser.add_argument('--deterministic', action='store_true',
                        help='Prefer deterministic CUDA algorithms (may be slower)')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)

    if args.output_dir:
        cfg['output_dir'] = args.output_dir
    if args.seed is not None:
        cfg['seed'] = args.seed
    if args.max_steps is not None:
        cfg['training']['max_steps'] = args.max_steps
    if args.deterministic:
        cfg['deterministic'] = True

    output_dir = Path(cfg['output_dir'])
    if args.resume is None and (
        (output_dir / 'metrics.csv').exists()
        or (output_dir / 'ckpt' / 'final.pt').exists()
    ):
        raise FileExistsError(
            f"Output directory already contains a run: {output_dir}. "
            "Choose a new --output_dir or resume from ckpt/last.pt."
        )

    print("=" * 60)
    print("DDPM Training")
    print("=" * 60)
    print(yaml.safe_dump(cfg, default_flow_style=False, allow_unicode=True, sort_keys=False))
    print("=" * 60)

    train(cfg, resume_path=args.resume)


if __name__ == '__main__':
    main()
