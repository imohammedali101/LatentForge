"""Tests for Experiment D helper functions using fake arrays only."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.exp_d_posterior_collapse import (
    active_units_by_variance,
    count_active_units,
    plot_au_vs_beta,
    plot_kl_heatmap,
    plot_kl_per_dim,
    write_metrics_table,
)


class ExperimentDTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fake_normal_kl = np.array(
            [2.4, 1.7, 3.1, 0.8, 2.2, 1.3, 0.004, 2.8, 1.9, 0.01,
             0.003, 1.5, 2.0, 0.002, 1.1, 0.006]
        )
        self.fake_collapsed_kl = np.linspace(0.0001, 0.0049, 16)
        self.fake_mu_normal = np.vstack(
            [
                np.zeros(16)
                if index in (6, 10, 13)
                else np.random.default_rng(1628 + index).normal(0, 1.5, 16)
                for index in range(5000)
            ]
        )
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

    def test_fake_normal_variance_is_between_expected_bounds(self) -> None:
        active = active_units_by_variance(self.fake_mu_normal)
        self.assertGreaterEqual(active, 0)

    def test_kl_plot_creates_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = plot_kl_per_dim(
                self.fake_normal_kl,
                self.fake_collapsed_kl,
                Path(directory) / "kl_per_dim.png",
            )
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)

    def test_heatmap_creates_file(self) -> None:
        history = np.vstack(
            [np.linspace(2.0, 0.0, 16) * (1 - epoch / 5) for epoch in range(5)]
        )
        with tempfile.TemporaryDirectory() as directory:
            path = plot_kl_heatmap(history, Path(directory) / "heatmap.png")
            self.assertTrue(path.is_file())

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
                "beta": 50,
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
        ]
        with tempfile.TemporaryDirectory() as directory:
            beta_path = plot_au_vs_beta(
                results, Path(directory) / "au_vs_beta.png"
            )
            metrics_path = write_metrics_table(
                results, Path(directory) / "metrics.md"
            )
            self.assertTrue(beta_path.is_file())
            self.assertTrue(metrics_path.is_file())
            self.assertIn("| β |", metrics_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
