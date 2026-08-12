"""CPU-only regression tests for continuation LR and multi-EMA checkpoint I/O."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

from utils.checkpoint_io import resolve_model_state_dict
from utils.select_fid_checkpoint import main as select_fid_main
from train import ContinuationCosineScheduler, MultiEMA, build_checkpoint


class ContinuationFacilityTests(unittest.TestCase):
    def test_absolute_step_cosine_is_resume_invariant(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        scheduler = ContinuationCosineScheduler(
            optimizer,
            start_step=78000,
            end_step=117000,
            start_lr=5e-5,
            end_lr=5e-6,
        )
        self.assertAlmostEqual(scheduler.step(78000), 5e-5)
        midpoint = scheduler.step(97500)
        self.assertAlmostEqual(midpoint, 2.75e-5)
        self.assertAlmostEqual(scheduler.step(117000), 5e-6)

        resumed_optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
        resumed = ContinuationCosineScheduler(
            resumed_optimizer,
            start_step=78000,
            end_step=117000,
            start_lr=5e-5,
            end_lr=5e-6,
        )
        self.assertEqual(resumed.step(97500), midpoint)

    def test_legacy_ema_continues_and_new_ema_starts_from_raw(self):
        raw_model = nn.Linear(2, 2)
        with torch.no_grad():
            raw_model.weight.fill_(2.0)
            raw_model.bias.fill_(3.0)
        legacy_ema = nn.Linear(2, 2)
        with torch.no_grad():
            legacy_ema.weight.fill_(7.0)
            legacy_ema.bias.fill_(11.0)
        checkpoint = {
            'model': raw_model.state_dict(),
            'ema': legacy_ema.state_dict(),
            'config': {'ema_decay': 0.9999},
        }

        loaded_raw = nn.Linear(2, 2)
        loaded_raw.load_state_dict(checkpoint['model'])
        emas = MultiEMA(loaded_raw, [0.999, 0.9999], primary_decay=0.9999)
        emas.load_from_checkpoint(checkpoint, resume_step=78000)

        self.assertTrue(torch.equal(
            emas.emas['0.999'].ema_model.weight, raw_model.weight
        ))
        self.assertTrue(torch.equal(
            emas.emas['0.9999'].ema_model.weight, legacy_ema.weight
        ))
        self.assertEqual(
            emas.initialization['0.999'], 'raw_model_at_resume_step_78000'
        )
        self.assertEqual(
            emas.initialization['0.9999'], 'checkpoint:legacy_ema'
        )

    def test_new_checkpoint_resolves_both_ema_decays(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
        emas = MultiEMA(model, [0.999, 0.9999], primary_decay=0.9999)
        cfg = {'ema_decay': 0.9999}
        checkpoint = build_checkpoint(
            model=model,
            optimizer=optimizer,
            cfg=cfg,
            epoch=224,
            batch_idx=389,
            global_step=87750,
            epoch_complete=True,
            elapsed_sec=1.0,
            ema=emas,
        )
        self.assertEqual(set(checkpoint['emas']), {'0.999', '0.9999'})
        _, label_fast, decay_fast = resolve_model_state_dict(
            checkpoint, ema_decay=0.999
        )
        _, label_slow, decay_slow = resolve_model_state_dict(
            checkpoint, ema_decay=0.9999
        )
        self.assertEqual(label_fast, 'EMA_0.999')
        self.assertEqual(label_slow, 'EMA_0.9999')
        self.assertEqual(decay_fast, 0.999)
        self.assertEqual(decay_slow, 0.9999)

    def test_screening_selector_is_rerunnable_and_selects_minimum(self):
        with tempfile.TemporaryDirectory() as tmp:
            results_dir = Path(tmp)
            common = {
                'num_samples': 1000,
                'sample_seed': 161803,
                'real_seed': 141421,
                'real_indices_sha256': 'same-real-subset',
                'batch_size': 256,
                'sampler': 'ddpm_clip_x0',
                'clip_x0': True,
                'dataset': 'cifar10',
                'training_seed': 123,
                'beta_schedule': 'cosine',
            }
            for epoch, decay, fid in [(225, 0.999, 20.0), (250, 0.9999, 14.5)]:
                payload = {
                    **common,
                    'fid': fid,
                    'weights': f'EMA_{decay}',
                    'ema_decay': decay,
                    'checkpoint': str(results_dir / f'epoch_{epoch:03d}.pt'),
                    'checkpoint_epoch': epoch,
                    'checkpoint_global_step': epoch * 390,
                }
                (results_dir / f'e{epoch}_fid_candidate.json').write_text(
                    json.dumps(payload), encoding='utf-8'
                )
            argv = [
                'utils.select_fid_checkpoint',
                '--results_dir', str(results_dir),
                '--expected_count', '2',
            ]
            with patch.object(sys, 'argv', argv):
                select_fid_main()
            # A second invocation must ignore its own selection.json.
            with patch.object(sys, 'argv', argv):
                select_fid_main()
            selection = json.loads(
                (results_dir / 'selection.json').read_text(encoding='utf-8')
            )
            self.assertEqual(selection['selected']['checkpoint_epoch'], 250)
            self.assertEqual(selection['selected']['ema_decay'], 0.9999)


if __name__ == '__main__':
    unittest.main()
