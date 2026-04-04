from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.model_selection import train_test_split

from learned_coordinates.common import DatasetBundle, SplitData

DEFAULT_REGIMES = (
    "rotated_sparse_hyperplane",
    "ring_vs_center",
    "tree_native_piecewise",
)

REGIME_TITLES = {
    "rotated_sparse_hyperplane": "Rotated Sparse Hyperplane",
    "ring_vs_center": "Ring vs Center",
    "tree_native_piecewise": "Tree-Native Piecewise",
}


def _orthogonal_matrix(rng: np.random.Generator, dim: int) -> np.ndarray:
    raw = rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    return np.asarray(q, dtype=np.float32)


def _split_dataset(
    regime: str,
    features: np.ndarray,
    labels: np.ndarray,
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int,
    metadata: dict[str, Any],
) -> DatasetBundle:
    total_requested = train_size + val_size + test_size
    if features.shape[0] != total_requested:
        raise ValueError(f"Expected {total_requested} total samples, got {features.shape[0]}")

    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        labels,
        train_size=train_size,
        test_size=val_size + test_size,
        stratify=labels,
        random_state=seed,
    )
    relative_test = test_size / float(val_size + test_size)
    x_val, x_test, y_val, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=relative_test,
        stratify=y_holdout,
        random_state=seed + 1,
    )
    metadata = dict(metadata)
    metadata["class_balance"] = {
        "train": float(np.mean(y_train)),
        "val": float(np.mean(y_val)),
        "test": float(np.mean(y_test)),
    }
    return DatasetBundle(
        regime=regime,
        train=SplitData("train", x_train, y_train),
        val=SplitData("val", x_val, y_val),
        test=SplitData("test", x_test, y_test),
        input_dim=int(features.shape[1]),
        metadata=metadata,
    )


def _generate_rotated_sparse_hyperplane(
    train_size: int,
    val_size: int,
    test_size: int,
    n_features: int,
    seed: int,
) -> DatasetBundle:
    if n_features < 3:
        raise ValueError("rotated_sparse_hyperplane requires at least 3 features")
    rng = np.random.default_rng(seed)
    total = train_size + val_size + test_size
    features = rng.normal(size=(total, n_features)).astype(np.float32)
    rotation = _orthogonal_matrix(rng, n_features)
    sparse_latent_weight = np.zeros(n_features, dtype=np.float32)
    sparse_latent_weight[:3] = rng.normal(size=3).astype(np.float32)
    sparse_latent_weight[:3] /= max(float(np.linalg.norm(sparse_latent_weight[:3])), 1e-8)
    rotated_normal = rotation @ sparse_latent_weight
    logits = features @ rotated_normal
    threshold = float(np.median(logits))
    labels = (logits >= threshold).astype(np.int64)
    metadata = {
        "threshold": threshold,
        "rotation_matrix": rotation.tolist(),
        "sparse_latent_weight": sparse_latent_weight.tolist(),
        "rotated_normal": rotated_normal.tolist(),
        "true_active_directions": rotation[:, :3].tolist(),
    }
    return _split_dataset(
        regime="rotated_sparse_hyperplane",
        features=features,
        labels=labels,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
        metadata=metadata,
    )


def _generate_ring_vs_center(
    train_size: int,
    val_size: int,
    test_size: int,
    n_features: int,
    seed: int,
) -> DatasetBundle:
    if n_features < 3:
        raise ValueError("ring_vs_center requires at least 3 features")
    rng = np.random.default_rng(seed)
    total = train_size + val_size + test_size
    features = rng.normal(size=(total, n_features)).astype(np.float32)
    radii = np.linalg.norm(features[:, :3], axis=1)
    r1 = float(np.quantile(radii, 0.35))
    r2 = float(np.quantile(radii, 0.7))
    labels = ((radii >= r1) & (radii < r2)).astype(np.int64)
    metadata = {
        "r1": r1,
        "r2": r2,
        "radius_quantiles": {"q35": r1, "q70": r2},
    }
    return _split_dataset(
        regime="ring_vs_center",
        features=features,
        labels=labels,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
        metadata=metadata,
    )


def _generate_tree_native_piecewise(
    train_size: int,
    val_size: int,
    test_size: int,
    n_features: int,
    seed: int,
) -> DatasetBundle:
    if n_features < 3:
        raise ValueError("tree_native_piecewise requires at least 3 features")
    rng = np.random.default_rng(seed)
    total = train_size + val_size + test_size
    features = rng.normal(size=(total, n_features)).astype(np.float32)

    q = lambda column, quantile: float(np.quantile(features[:, column], quantile))
    thresholds = {
        "x0_low": q(0, 0.2),
        "x0_high": q(0, 0.68),
        "x1_low": q(1, 0.3),
        "x1_mid": q(1, 0.58),
        "x2_low": q(2, 0.32),
        "x2_high": q(2, 0.72),
    }
    x0 = features[:, 0]
    x1 = features[:, 1]
    x2 = features[:, 2]
    labels = np.where(
        x0 < thresholds["x0_low"],
        x1 > thresholds["x1_low"],
        np.where(
            x0 < thresholds["x0_high"],
            (x1 < thresholds["x1_mid"]) & (x2 > thresholds["x2_high"]),
            x2 < thresholds["x2_low"],
        ),
    ).astype(np.int64)
    metadata = {
        "thresholds": thresholds,
        "rule": "if x0 < low: x1 > low; elif x0 < high: x1 < mid and x2 > high; else: x2 < low",
    }
    return _split_dataset(
        regime="tree_native_piecewise",
        features=features,
        labels=labels,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        seed=seed,
        metadata=metadata,
    )


REGIME_GENERATORS: dict[str, Callable[..., DatasetBundle]] = {
    "rotated_sparse_hyperplane": _generate_rotated_sparse_hyperplane,
    "ring_vs_center": _generate_ring_vs_center,
    "tree_native_piecewise": _generate_tree_native_piecewise,
}


def generate_dataset(
    regime: str,
    train_size: int = 20_000,
    val_size: int = 5_000,
    test_size: int = 5_000,
    n_features: int = 10,
    seed: int = 42,
) -> DatasetBundle:
    if regime not in REGIME_GENERATORS:
        raise KeyError(f"Unknown regime: {regime}")
    generator = REGIME_GENERATORS[regime]
    return generator(
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        n_features=n_features,
        seed=seed,
    )

