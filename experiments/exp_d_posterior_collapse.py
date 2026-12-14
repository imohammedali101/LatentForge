"""Experiment D: posterior-collapse posterior statistics and plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader


def count_active_units(
    kl_per_dim: Sequence[float] | np.ndarray,
    threshold: float = 0.01,
) -> int:
    values = np.asarray(kl_per_dim, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("kl_per_dim must be a one-dimensional array")
    return int(np.count_nonzero(values > threshold))


def active_units_by_variance(
    mu_all: np.ndarray | torch.Tensor,
    threshold: float = 0.01,
) -> int:
    if isinstance(mu_all, torch.Tensor):
        mu_all = mu_all.detach().cpu().numpy()
    values = np.asarray(mu_all, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("mu_all must be a two-dimensional array")
    return int(np.count_nonzero(values.var(axis=0) > threshold))


def _model_posterior(model: torch.nn.Module, x: torch.Tensor):
    output = model(x)
    if isinstance(output, Mapping):
        mu = output["mu"]
        logvar = output["logvar"]
    elif isinstance(output, (tuple, list)):
        if len(output) == 3:
            _, mu, logvar = output
        elif len(output) == 2:
            mu, logvar = output
        else:
            raise ValueError("model output must contain mu and logvar")
    else:
        raise TypeError("model output must be a mapping or tuple")
    return mu, logvar


def collect_posterior_stats(
    model: torch.nn.Module,
    val_loader: DataLoader,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect validation posterior values and mean per-dimension KL."""
    model.eval()
    mu_batches = []
    logvar_batches = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for batch in val_loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device)
            mu, logvar = _model_posterior(model, x)
            mu_batches.append(mu.detach().cpu())
            logvar_batches.append(logvar.detach().cpu())

    if not mu_batches:
        raise ValueError("val_loader contains no batches")

    mu_all = torch.cat(mu_batches, dim=0)
    logvar_all = torch.cat(logvar_batches, dim=0)
    kl_per_image_dim = -0.5 * (
        1.0 + logvar_all - mu_all.pow(2) - logvar_all.exp()
    )
    kl_per_dim = kl_per_image_dim.mean(dim=0)
    if torch.any(kl_per_dim < -1e-5):
        raise RuntimeError("computed a negative per-dimension KL")
    return mu_all, logvar_all, kl_per_dim


def plot_kl_per_dim(
    normal_kl: Sequence[float] | np.ndarray,
    collapsed_kl: Sequence[float] | np.ndarray,
    path: str | Path,
    threshold: float = 0.01,
    normal_beta: float = 1,
    collapsed_beta: float = 50,
) -> Path:
    normal = np.asarray(normal_kl, dtype=np.float64)
    collapsed = np.asarray(collapsed_kl, dtype=np.float64)
    if normal.shape != collapsed.shape or normal.ndim != 1:
        raise ValueError("normal_kl and collapsed_kl must be one-dimensional arrays of equal shape")

    dimensions = np.arange(len(normal))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, values, beta in (
        (axes[0], normal, normal_beta),
        (axes[1], collapsed, collapsed_beta),
    ):
        ax.bar(dimensions, values, color="#4C78A8")
        ax.axhline(threshold, color="#D62728", linestyle="--", linewidth=1)
        active = count_active_units(values, threshold)
        ax.set_title(f"β = {beta:g} · {active} active units")
        ax.set_xticks(dimensions)
        ax.set_xlabel("latent dimension")
    axes[0].set_ylabel("KL per dimension (nats / image)")
    fig.suptitle("Per-dimension posterior KL")
    fig.tight_layout()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_recon_and_samples(
    model: torch.nn.Module,
    images: torch.Tensor,
    path: str | Path,
    fixed_images: int = 8,
    seed: int = 1628,
) -> Path:
    model.eval()
    device = next(model.parameters()).device
    images = images[:fixed_images].to(device)

    with torch.no_grad():
        output = model(images)
        if isinstance(output, Mapping):
            logits = output["logits"]
            mu = output["mu"]
        else:
            logits = output[0]
            mu = output[1]
        reconstructions = torch.sigmoid(logits).detach().cpu()

        if hasattr(model, "decode"):
            generator = torch.Generator(device=device).manual_seed(seed)
            z = torch.randn(grid_size if "grid_size" in locals() else fixed_images, mu.shape[1], generator=generator, device=device)
            samples = torch.sigmoid(model.decode(z)).detach().cpu()
        else:
            samples = reconstructions.clone()

    grid_size = min(fixed_images, 8)
    fig, axes = plt.subplots(3, grid_size, figsize=(1.4 * grid_size, 4.8))
    for i in range(grid_size):
        axes[0, i].imshow(images[i].detach().cpu().squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(reconstructions[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        axes[2, i].imshow(samples[i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
        for ax in axes[:, i]:
            ax.axis("off")
    axes[0, 0].set_title("validation inputs")
    axes[1, 0].set_title("μ reconstructions")
    axes[2, 0].set_title("prior samples")
    fig.tight_layout()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_kl_heatmap(
    history: np.ndarray | Sequence[Sequence[float]],
    path: str | Path,
) -> Path:
    values = np.asarray(history, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("history must be an epochs-by-dimensions array")
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(values, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xlabel("latent dimension")
    ax.set_ylabel("epoch")
    ax.set_xticks(np.arange(values.shape[1]))
    ax.set_yticks(np.arange(values.shape[0]))
    fig.colorbar(image, ax=ax, label="KL (nats / image)")
    fig.tight_layout()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_au_vs_beta(
    results: Iterable[Mapping[str, object]],
    path: str | Path,
) -> Path:
    rows = list(results)
    betas = np.asarray([float(row["beta"]) for row in rows])
    active = np.asarray([int(row["active_units"]) for row in rows])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(betas, active, marker="o", linewidth=2)
    ax.set_xscale("log")
    ax.set_xlabel("β")
    ax.set_ylabel("active units")
    ax.set_ylim(bottom=0)
    ax.set_title("Active units versus β")
    fig.tight_layout()

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output


def write_metrics_table(
    results: Iterable[Mapping[str, object]],
    path: str | Path,
) -> Path:
    columns = [
        ("β", "beta"),
        ("seed", "seed"),
        ("reconstruction (nats/image)", "reconstruction"),
        ("KL (nats/image)", "kl"),
        ("-ELBO", "elbo"),
        ("active units (KL)", "active_units"),
        ("active units (μ variance)", "active_units_variance"),
        ("epochs", "epochs"),
        ("training time (s)", "training_time"),
        ("device", "device"),
    ]
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = ["| " + " | ".join(label for label, _ in columns) + " |"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in results:
        cells = []
        for label, key in columns:
            value = row.get(key, "")
            if isinstance(value, float):
                value = f"{value:.2f}"
            cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def load_config(path: str | Path) -> dict:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def run(config_path: str | Path, quick: bool = False) -> dict:
    """Prepare an Experiment D run; shared training is required once code is merged."""
    config = load_config(config_path)
    return {
        "config": config,
        "quick": quick,
        "status": "waiting-for-shared-pipeline",
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Experiment D posterior-collapse analysis")
    parser.add_argument(
        "--config",
        default="configs/exp_d_posterior_collapse.json",
        type=str,
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    result = run(args.config, args.quick)
    print(json.dumps(result, indent=2))
