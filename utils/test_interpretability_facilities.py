"""CPU-only regression tests for VLB mathematics and feature-cache helpers."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from schedule import DDPMSchedule
from utils.analyze_nll_pca import (
    atomic_save_npz,
    expected_part_paths,
    merge_feature_parts,
    paired_delta_stats,
    parse_mapping,
    plot_bpd_distributions,
    plot_classwise_bpd,
    plot_density_comparison,
    plot_nll_improvement,
    plot_paired_trajectory,
    write_experiment_artifacts,
)
from utils.experiment_logging import MANIFEST_FIELDS
from utils.evaluate_vlb import (
    discretized_gaussian_log_likelihood,
    normal_kl,
    vlb_terms_for_batch,
)


class ZeroNoiseModel(nn.Module):
    def forward(self, x, t):
        return torch.zeros_like(x)


class InterpretabilityFacilityTests(unittest.TestCase):
    def test_normal_kl_is_zero_for_identical_gaussians(self):
        mean = torch.randn(3, 2)
        logvar = torch.randn(3, 2)
        value = normal_kl(mean, logvar, mean, logvar)
        self.assertTrue(torch.allclose(value, torch.zeros_like(value), atol=1e-6))

    def test_discretized_decoder_is_finite(self):
        x = torch.tensor([[[[-1.0, 0.0, 1.0]]]])
        log_prob = discretized_gaussian_log_likelihood(
            x, means=torch.zeros_like(x), log_scales=torch.zeros(())
        )
        self.assertTrue(torch.isfinite(log_prob).all())
        self.assertTrue((log_prob <= 0).all())

    def test_small_schedule_vlb_is_finite_and_decomposes(self):
        torch.manual_seed(7)
        schedule = DDPMSchedule(
            T=4, beta_schedule='linear', beta_start=1e-3, beta_end=2e-2
        )
        x0 = torch.rand(2, 3, 4, 4) * 2 - 1
        terms = vlb_terms_for_batch(ZeroNoiseModel(), x0, schedule)
        self.assertEqual(terms['per_t_bpd'].shape, (2, 4))
        self.assertTrue(torch.isfinite(terms['total_bpd']).all())
        reconstructed = (
            terms['decoder_bpd']
            + terms['transition_bpd']
            + terms['prior_bpd']
        )
        self.assertTrue(torch.allclose(terms['total_bpd'], reconstructed))

    def test_feature_parts_round_trip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            parts = expected_part_paths(root, count=5, batch_size=3)
            atomic_save_npz(
                parts[0],
                indices=np.array([4, 1, 3]),
                labels=np.array([0, 1, 2]),
                features=np.ones((3, 2048), dtype=np.float32),
            )
            atomic_save_npz(
                parts[1],
                indices=np.array([2, 0]),
                labels=np.array([3, 4]),
                features=np.zeros((2, 2048), dtype=np.float32),
            )
            merged = merge_feature_parts(parts, include_indices=True)
            self.assertEqual(merged['features'].shape, (5, 2048))
            np.testing.assert_array_equal(merged['indices'], [4, 1, 3, 2, 0])

    def test_tag_path_parser(self):
        parsed = parse_mapping(['e050=a.pt', 'e225=b.pt'], '--checkpoint')
        self.assertEqual(parsed['e050'], Path('a.pt'))
        with self.assertRaises(ValueError):
            parse_mapping(['missing-separator'], '--checkpoint')

    def test_paired_delta_uses_positive_as_later_improvement(self):
        stats = paired_delta_stats(
            np.array([3.0, 4.0, 5.0]),
            np.array([2.0, 3.0, 4.0]),
            seed=1,
            draws=100,
        )
        self.assertAlmostEqual(stats['mean_bpd_improvement'], 1.0)
        self.assertEqual(stats['fraction_images_improved'], 1.0)

    def test_all_analysis_figures_render_from_synthetic_features(self):
        rng = np.random.default_rng(5)
        tags = ['e050', 'e150', 'e225']
        count = 100
        labels = np.tile(np.arange(10), 10)
        fake_pca = {
            tag: rng.normal(loc=i * 0.15, size=(count, 2))
            for i, tag in enumerate(tags)
        }
        vlb = {
            tag: {
                'arrays': {
                    'total_bpd': rng.normal(4.0 - i * 0.1, 0.2, count),
                    'labels': labels,
                },
                'metadata': {'bootstrap_95ci_mean_bpd': [3.8 - i * 0.1, 4.2 - i * 0.1]},
            }
            for i, tag in enumerate(tags)
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            plot_bpd_distributions(vlb, tags, root / 'bpd.png')
            plot_density_comparison(
                rng.normal(size=(count, 2)), fake_pca,
                np.array([0.12, 0.08]), root / 'density.png',
            )
            plot_nll_improvement(
                rng.normal(size=(count, 2)), labels,
                vlb['e050']['arrays']['total_bpd'],
                vlb['e225']['arrays']['total_bpd'],
                'e050', 'e225', np.array([0.12, 0.08]), root / 'improvement.png',
            )
            plot_classwise_bpd(vlb, tags, root / 'classwise.png')
            plot_paired_trajectory(fake_pca, root / 'trajectory.png', seed=9)
            for name in ('bpd', 'density', 'improvement', 'classwise', 'trajectory'):
                self.assertGreater((root / f'{name}.png').stat().st_size, 0)

    def test_complete_experiment_log_and_36_field_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / 'features').mkdir()
            for tag in ('e050', 'e150', 'e225'):
                (root / 'features' / f'samples_{tag}_grid.png').write_bytes(b'png')
            (root / 'source_manifest_digest.txt').write_text('abc123', encoding='utf-8')
            args = SimpleNamespace(
                output_dir=root,
                checkpoints={tag: Path(f'{tag}.pt') for tag in ('e050', 'e150', 'e225')},
                ema_decay=0.9999,
                num_samples=5000,
                batch_size=256,
                real_seed=271828,
                sample_seed=314159,
                pca_seed=123456,
            )
            rows = [
                {
                    'tag': tag,
                    'checkpoint_epoch': epoch,
                    'mean_bpd': 4.0 - i * 0.1,
                    'std_bpd': 0.2,
                    'pca_centroid_distance_to_real': 1.0 - i * 0.1,
                }
                for i, (tag, epoch) in enumerate((('e050', 50), ('e150', 150), ('e225', 225)))
            ]
            summary = {
                'created_at': '2026-08-12T00:00:00+08:00',
                'best_mean_bpd_tag': 'e225',
                'closest_2d_pca_centroid_tag': 'e225',
                'pca_explained_variance_ratio': [0.1, 0.05],
            }
            paired = {
                'e050__to__e225': {
                    'mean_bpd_improvement': 0.2,
                    'bootstrap_95ci': [0.1, 0.3],
                    'fraction_images_improved': 0.75,
                }
            }
            write_experiment_artifacts(
                args=args, rows=rows, summary=summary, paired_improvements=paired
            )
            with (root / 'experiment_manifest.csv').open(encoding='utf-8') as f:
                manifest = next(csv.DictReader(f))
            self.assertEqual(list(manifest), MANIFEST_FIELDS)
            self.assertTrue(manifest['failure_records'])
            log = (root / 'experiment_log.md').read_text(encoding='utf-8')
            for section in range(1, 11):
                self.assertIn(f'## {section}.', log)


if __name__ == '__main__':
    unittest.main()
