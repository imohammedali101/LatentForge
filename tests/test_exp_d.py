"""Tests for Experiment D helper functions using fake arrays only."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp_d_posterior_collapse import (
    active_units_by_variance,
    collect_posterior_stats,
    compute_kl_per_dim,
    count_active_units,
    plot_au_vs_beta,
    plot_kl_heatmap,
    plot_kl_per_dim,
    plot_recon_and_samples,
    write_metrics_table,
)

TEST_OUTPUT_DIR = Path(__file__).resolve().parent / "test_outputs"


class FixedPosteriorModel(nn.Module):
    def __init__(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        output_mapping: bool = False,
        with_decoder: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("fixed_mu", mu)
        self.register_buffer("fixed_logvar", logvar)
        self.output_mapping = output_mapping
        self.with_decoder = with_decoder
        self.decoded_inputs = []

    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]
        mu = self.fixed_mu.expand(batch_size, -1)
        logvar = self.fixed_logvar.expand(batch_size, -1)
        logits = torch.zeros(batch_size, 28 * 28, device=x.device)
        if self.output_mapping:
            return {"logits": logits, "mu": mu, "logvar": logvar}
        return logits, mu, logvar

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if not self.with_decoder:
            raise AttributeError("decoder disabled")
        self.decoded_inputs.append(z.detach().clone())
        return z[:, :1].expand(-1, 28 * 28)


class ExperimentDTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_normal_kl = np.array(
            [2.4, 1.7, 3.1, 0.8, 2.2, 1.3, 0.004, 2.8, 1.9, 0.01,
             0.003, 1.5, 2.0, 0.002, 1.1, 0.006]
        )
        self.fake_collapsed_kl = np.linspace(0.0001, 0.0049, 16)
        self.fake_mu_normal = np.random.default_rng(1628).normal(
            0, 1.5, (5000, 16)
        )
        self.inactive_dimensions = (6, 9, 10, 13, 15)
        self.fake_mu_normal[:, self.inactive_dimensions] = 0
        self.fake_mu_collapsed = np.zeros((5000, 16), dtype=np.float64)

    def test_active_unit_count(self) -> None:
        self.assertEqual(
            count_active_units([0.0, 0.005, 0.5, 2.0]),
            2,
        )
        self.assertEqual(
            count_active_units(self.fake_normal_kl),
            11,
        )
        self.assertEqual(count_active_units(self.fake_collapsed_kl), 0)

    def test_active_units_by_variance_constant_mu(self) -> None:
        self.assertEqual(active_units_by_variance(self.fake_mu_collapsed), 0)

    def test_fake_normal_variance_matches_kl_active_dimensions(self) -> None:
        active = active_units_by_variance(self.fake_mu_normal)
        self.assertEqual(active, 11)

    def test_compute_kl_per_dim_at_prior(self) -> None:
        mu = torch.zeros(4, 3)
        logvar = torch.zeros_like(mu)
        torch.testing.assert_close(compute_kl_per_dim(mu, logvar), torch.zeros(3))

    def test_collect_posterior_stats_for_constant_nonzero_mu(self) -> None:
        mu = torch.tensor([1.0, -2.0])
        logvar = torch.zeros_like(mu)
        model = FixedPosteriorModel(mu, logvar, output_mapping=True)
        loader = DataLoader(
            TensorDataset(torch.zeros(5, 1)),
            batch_size=2,
        )

        mu_all, logvar_all, kl_per_dim = collect_posterior_stats(model, loader)

        self.assertEqual(mu_all.shape, (5, 2))
        self.assertEqual(logvar_all.shape, (5, 2))
        torch.testing.assert_close(kl_per_dim, torch.tensor([0.5, 2.0]))

    def test_collect_posterior_stats_at_prior(self) -> None:
        model = FixedPosteriorModel(torch.zeros(2), torch.zeros(2))
        loader = DataLoader(
            TensorDataset(torch.zeros(3, 1)),
            batch_size=2,
        )

        _, _, kl_per_dim = collect_posterior_stats(model, loader)

        torch.testing.assert_close(kl_per_dim, torch.zeros(2))

    def test_kl_plot_creates_file(self) -> None:
        path = plot_kl_per_dim(
            self.fake_normal_kl,
            self.fake_collapsed_kl,
            TEST_OUTPUT_DIR / "kl_per_dim.png",
        )
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 0)

    def test_heatmap_creates_file(self) -> None:
        history = np.vstack(
            [np.linspace(2.0, 0.0, 16) * (1 - epoch / 5) for epoch in range(5)]
        )
        path = plot_kl_heatmap(history, TEST_OUTPUT_DIR / "heatmap.png")
        self.assertTrue(path.is_file())

    def test_recon_plot_requires_decoder(self) -> None:
        model = nn.Identity()
        with self.assertRaisesRegex(ValueError, "model must provide decode"):
            plot_recon_and_samples(
                model,
                torch.zeros(3, 1, 28, 28),
                TEST_OUTPUT_DIR / "recon_without_decoder.png",
            )

    def test_recon_plot_decodes_mu_and_handles_short_input(self) -> None:
        model = FixedPosteriorModel(
            torch.tensor([1.0, -1.0]),
            torch.zeros(2),
            with_decoder=True,
        )
        images = torch.zeros(3, 1, 28, 28)
        path = plot_recon_and_samples(
            model,
            images,
            TEST_OUTPUT_DIR / "recon_samples.png",
            fixed_images=8,
            seed=1628,
        )

        self.assertTrue(path.is_file())
        self.assertEqual(model.decoded_inputs[0].shape, (3, 2))
        torch.testing.assert_close(
            model.decoded_inputs[0],
            torch.tensor([[1.0, -1.0]]).expand(3, -1),
        )
        self.assertEqual(model.decoded_inputs[1].shape, (3, 2))

    def test_recon_plot_handles_single_image(self) -> None:
        model = FixedPosteriorModel(
            torch.tensor([1.0, -1.0]),
            torch.zeros(2),
            with_decoder=True,
        )
        path = plot_recon_and_samples(
            model,
            torch.zeros(1, 1, 28, 28),
            TEST_OUTPUT_DIR / "recon_single_image.png",
        )

        self.assertTrue(path.is_file())
        self.assertEqual(model.decoded_inputs[0].shape, (1, 2))
        self.assertEqual(model.decoded_inputs[1].shape, (1, 2))

    def test_beta_plot_and_metrics_table_create_files(self) -> None:
        results = [
            {
                "beta": 1,
                "seed": 1628,
                "reconstruction": 180.25,
                "kl": 15.34,
                "elbo": 195.59,
                "active_units": 11,
                "active_units_variance": 11,
                "epochs": 5,
                "training_time": 42.2,
                "device": "cpu",
            },
            {
                "beta": 100,
                "seed": 1628,
                "reconstruction": 382.10,
                "kl": 0.01,
                "elbo": 382.60,
                "active_units": 0,
                "active_units_variance": 0,
                "epochs": 5,
                "training_time": 40.1,
                "device": "cpu",
            },
            {
                "beta": 1,
                "seed": 1629,
                "reconstruction": 181.25,
                "kl": 14.34,
                "elbo": 195.59,
                "active_units": 10,
                "active_units_variance": 10,
                "epochs": 5,
                "training_time": 41.2,
                "device": "cpu",
            },
            {
                "beta": 100,
                "seed": 1629,
                "reconstruction": 383.10,
                "kl": 0.01,
                "elbo": 383.60,
                "active_units": 0,
                "active_units_variance": 0,
                "epochs": 5,
                "training_time": 39.1,
                "device": "cpu",
            },
        ]
        beta_path = plot_au_vs_beta(
            results, TEST_OUTPUT_DIR / "au_vs_beta.png"
        )
        metrics_path = write_metrics_table(
            results, TEST_OUTPUT_DIR / "metrics.md"
        )
        self.assertTrue(beta_path.is_file())
        self.assertTrue(metrics_path.is_file())
        self.assertIn("| β |", metrics_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
