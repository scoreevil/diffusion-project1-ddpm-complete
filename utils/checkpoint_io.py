"""Checkpoint I/O helpers shared by training, sampling, and evaluation."""

from pathlib import Path
from typing import Optional, Tuple, Union

import torch


def ema_decay_key(decay: float) -> str:
    """Return the stable string key used by multi-EMA checkpoints."""
    return f'{float(decay):.10g}'


def resolve_model_state_dict(
    checkpoint,
    *,
    use_ema: bool = True,
    ema_decay: Optional[float] = None,
) -> Tuple[dict, str, Optional[float]]:
    """Resolve raw, legacy EMA, or a requested multi-EMA state dict.

    Old project checkpoints contain only ``ema``. New checkpoints additionally
    contain ``emas`` keyed by a canonical decay string. Explicitly requesting
    the legacy checkpoint's configured decay remains supported.
    """
    if not use_ema:
        return checkpoint['model'], 'raw', None

    configured_decay = checkpoint.get('config', {}).get('ema_decay')
    multi_ema = checkpoint.get('emas', {})

    if ema_decay is None:
        if 'ema' in checkpoint:
            actual = float(configured_decay) if configured_decay is not None else None
            return checkpoint['ema'], 'EMA', actual
        if len(multi_ema) == 1:
            key, state = next(iter(multi_ema.items()))
            actual = float(key)
            return state, f'EMA_{ema_decay_key(actual)}', actual
        if len(multi_ema) > 1:
            raise ValueError(
                'Checkpoint contains multiple EMA states; pass --ema_decay explicitly.'
            )
        raise ValueError('Checkpoint has no EMA weights; use raw weights explicitly.')

    requested = float(ema_decay)
    requested_key = ema_decay_key(requested)
    if requested_key in multi_ema:
        return multi_ema[requested_key], f'EMA_{requested_key}', requested

    # Tolerate keys written by other float formatting conventions.
    for key, state in multi_ema.items():
        if abs(float(key) - requested) <= 1e-12:
            return state, f'EMA_{ema_decay_key(float(key))}', float(key)

    if (
        'ema' in checkpoint
        and configured_decay is not None
        and abs(float(configured_decay) - requested) <= 1e-12
    ):
        return checkpoint['ema'], f'EMA_{requested_key}', requested

    available = sorted(str(key) for key in multi_ema)
    if 'ema' in checkpoint and configured_decay is not None:
        available.append(f'legacy:{ema_decay_key(float(configured_decay))}')
    raise ValueError(
        f'Requested EMA decay {requested_key} is unavailable; available={available}'
    )


def load_full_checkpoint(
    path: Union[str, Path],
    map_location='cpu',
):
    """Load this project's trusted full-state checkpoint.

    PyTorch 2.6+ defaults ``torch.load`` to ``weights_only=True``. Our own
    checkpoints intentionally contain optimizer/scaler/config/RNG state in
    addition to tensors, so they require the legacy full unpickler. Never use
    this helper for an untrusted or downloaded checkpoint.
    """
    return torch.load(
        path,
        map_location=map_location,
        weights_only=False,
    )
