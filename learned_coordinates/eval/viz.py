from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from learned_coordinates.common import ensure_dir


METHOD_LABELS = {
    "raw_xgb": "Raw XGBoost",
    "budget_xgb": "Budget XGBoost",
    "random_rotation": "Random Rotation + Budget XGBoost",
    "pca": "PCA + Budget XGBoost",
    "learned_transform": "Learned Transform + Budget XGBoost",
}


def _save_figure(fig: plt.Figure, output_path: Path) -> None:
    ensure_dir(output_path.parent)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pca_projection(
    original_features: np.ndarray,
    transformed_features: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    *,
    title: str,
) -> None:
    original_2d = PCA(n_components=2, random_state=0).fit_transform(original_features)
    transformed_2d = PCA(n_components=2, random_state=0).fit_transform(transformed_features)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, points, subtitle in (
        (axes[0], original_2d, "Original features"),
        (axes[1], transformed_2d, "Learned transform features"),
    ):
        scatter = axis.scatter(points[:, 0], points[:, 1], c=labels, s=8, alpha=0.55, cmap="coolwarm")
        axis.set_title(subtitle)
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")
    fig.colorbar(scatter, ax=axes.tolist(), shrink=0.8, label="Class")
    fig.suptitle(title)
    _save_figure(fig, output_path)


def plot_tradeoff_curves(tradeoff_df: pd.DataFrame, output_path: Path, *, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    x_col = "cumulative_leaves_mean" if "cumulative_leaves_mean" in tradeoff_df.columns else "cumulative_leaves"
    y_col = "test_auc_mean" if "test_auc_mean" in tradeoff_df.columns else "test_auc"
    y_std_col = "test_auc_std" if "test_auc_std" in tradeoff_df.columns else None
    for method, method_df in tradeoff_df.groupby("method", sort=False):
        ordered = method_df.sort_values(x_col)
        ax.plot(
            ordered[x_col],
            ordered[y_col],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=METHOD_LABELS.get(method, method),
        )
        if y_std_col is not None:
            lower = ordered[y_col] - ordered[y_std_col].fillna(0.0)
            upper = ordered[y_col] + ordered[y_std_col].fillna(0.0)
            ax.fill_between(ordered[x_col], lower, upper, alpha=0.12)
    ax.set_xlabel("Cumulative leaves")
    ax.set_ylabel("Test AUC")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    _save_figure(fig, output_path)


def plot_learned_history(history_df: pd.DataFrame, output_path: Path, *, title: str) -> None:
    fig, ax_left = plt.subplots(figsize=(8, 5))
    ax_right = ax_left.twinx()

    ordered = history_df.sort_values("epoch")
    val_col = "val_loss_mean" if "val_loss_mean" in ordered.columns else "val_loss"
    val_std_col = "val_loss_std" if "val_loss_std" in ordered.columns else None
    leaves_col = "total_leaves_mean" if "total_leaves_mean" in ordered.columns else "total_leaves"
    leaves_std_col = "total_leaves_std" if "total_leaves_std" in ordered.columns else None

    ax_left.plot(ordered["epoch"], ordered[val_col], color="#1f77b4", marker="o", label="Val loss")
    ax_right.plot(ordered["epoch"], ordered[leaves_col], color="#d62728", marker="s", label="Total leaves")
    if val_std_col is not None:
        ax_left.fill_between(
            ordered["epoch"],
            ordered[val_col] - ordered[val_std_col].fillna(0.0),
            ordered[val_col] + ordered[val_std_col].fillna(0.0),
            color="#1f77b4",
            alpha=0.12,
        )
    if leaves_std_col is not None:
        ax_right.fill_between(
            ordered["epoch"],
            ordered[leaves_col] - ordered[leaves_std_col].fillna(0.0),
            ordered[leaves_col] + ordered[leaves_std_col].fillna(0.0),
            color="#d62728",
            alpha=0.08,
        )

    ax_left.set_xlabel("Alternating epoch")
    ax_left.set_ylabel("Validation log loss", color="#1f77b4")
    ax_right.set_ylabel("Total leaves", color="#d62728")
    ax_left.set_title(title)
    ax_left.grid(alpha=0.25)
    _save_figure(fig, output_path)


def plot_rotated_feature_analysis(
    sensitivity_heatmap: np.ndarray,
    cosine_similarities: np.ndarray,
    output_path: Path,
    *,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    im0 = axes[0].imshow(sensitivity_heatmap, aspect="auto", cmap="viridis")
    axes[0].set_title("Average absolute Jacobian")
    axes[0].set_xlabel("Input feature")
    axes[0].set_ylabel("Lifted feature")
    fig.colorbar(im0, ax=axes[0], shrink=0.8)

    im1 = axes[1].imshow(cosine_similarities, aspect="auto", cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].set_title("Cosine vs true rotated directions")
    axes[1].set_xlabel("True rotated direction")
    axes[1].set_ylabel("Lifted feature")
    fig.colorbar(im1, ax=axes[1], shrink=0.8)

    fig.suptitle(title)
    _save_figure(fig, output_path)


def plot_ring_feature_analysis(
    radius_sq: np.ndarray,
    lifted_features: np.ndarray,
    correlations: np.ndarray,
    output_path: Path,
    *,
    title: str,
) -> None:
    n_lift = lifted_features.shape[1]
    fig, axes = plt.subplots(1, n_lift, figsize=(4.5 * n_lift, 4), squeeze=False)
    for idx in range(n_lift):
        axis = axes[0, idx]
        axis.scatter(radius_sq, lifted_features[:, idx], s=8, alpha=0.35, color="#1f77b4")
        axis.set_xlabel(r"$x_1^2 + x_2^2 + x_3^2$")
        axis.set_ylabel(f"Lifted feature {idx}")
        axis.set_title(f"corr={correlations[idx]:.3f}")
        axis.grid(alpha=0.2)
    fig.suptitle(title)
    _save_figure(fig, output_path)


def plot_tree_native_feature_analysis(
    raw_features: np.ndarray,
    lifted_features: np.ndarray,
    output_path: Path,
    *,
    title: str,
) -> None:
    centered_raw = raw_features - raw_features.mean(axis=0, keepdims=True)
    centered_lifted = lifted_features - lifted_features.mean(axis=0, keepdims=True)
    raw_scale = centered_raw.std(axis=0, keepdims=True) + 1e-8
    lifted_scale = centered_lifted.std(axis=0, keepdims=True) + 1e-8
    correlation = (centered_raw.T @ centered_lifted) / float(raw_features.shape[0])
    correlation = correlation / raw_scale.T / lifted_scale
    mean_abs = np.mean(np.abs(lifted_features), axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].bar(np.arange(lifted_features.shape[1]), mean_abs, color="#2ca02c")
    axes[0].set_title("Mean absolute lifted magnitude")
    axes[0].set_xlabel("Lifted feature")
    axes[0].set_ylabel("Mean |value|")

    im = axes[1].imshow(correlation, aspect="auto", cmap="coolwarm", vmin=-1.0, vmax=1.0)
    axes[1].set_title("Raw vs lifted correlation")
    axes[1].set_xlabel("Lifted feature")
    axes[1].set_ylabel("Raw feature")
    fig.colorbar(im, ax=axes[1], shrink=0.8)

    fig.suptitle(title)
    _save_figure(fig, output_path)


def plot_lift_feature_magnitudes(
    channel_means: np.ndarray,
    channel_stds: np.ndarray,
    output_path: Path,
    *,
    title: str,
) -> None:
    indices = np.arange(len(channel_means))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(indices, channel_means, yerr=channel_stds, color="#2ca02c", alpha=0.85, capsize=4)
    ax.set_xlabel("Lifted feature")
    ax.set_ylabel("Mean absolute value")
    ax.set_xticks(indices)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.2)
    _save_figure(fig, output_path)
