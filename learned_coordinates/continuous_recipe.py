from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from learned_coordinates.models.transform import TransformNet
from learned_coordinates.run_real import build_arg_parser as build_real_arg_parser

DEFAULT_CONTINUOUS_SEEDS = [42, 43, 44, 45, 46]

FROZEN_CONTINUOUS_SHARED_ARGS: dict[str, Any] = {
    "categorical_encoding": "ordinal",
    "n_lift": 8,
    "transform_mode": "numeric_remap",
    "transform_hidden_dim": 128,
    "transform_hidden_layers": 3,
    "tree_budget": 50,
    "tree_depth": 4,
    "tree_method": "approx",
    "n_jobs": 1,
    "weight_l2_penalty": 5e-5,
    "lifted_l2_penalty": 1e-4,
    "lift_diversity_penalty": 0.0,
    "orthogonality_penalty": 1e-2,
    "alt_epochs": 15,
    "alt_patience": 4,
    "surrogate_epochs": 25,
    "transform_epochs_per_alt": 10,
    "batch_size": 1024,
    "checkpoint_metric": "val_prefix_auc_area",
    "checkpoint_curve_max_leaves": 128,
    "checkpoint_target_fraction": 0.98,
    "surrogate_hidden_dim": 256,
    "surrogate_hidden_layers": 3,
}

FROZEN_CONTINUOUS_ARM_OVERRIDES: dict[str, dict[str, Any]] = {
    "probability": {
        "surrogate_mode": "probability",
    },
    "single_scale": {
        "surrogate_mode": "multiscale_margin",
        "margin_rounds": [50],
        "margin_loss_weights": [0.50],
        "margin_bce_weight": 0.20,
    },
}


def build_frozen_continuous_real_args(
    *,
    dataset_keys: list[str],
    seeds: list[int],
    results_dir: Path,
    arm_name: str,
    methods: list[str] | None = None,
    allow_multiclass_reduction: bool = True,
) -> argparse.Namespace:
    if arm_name not in FROZEN_CONTINUOUS_ARM_OVERRIDES:
        raise KeyError(f"Unknown frozen continuous arm: {arm_name}")
    parser = build_real_arg_parser()
    args = parser.parse_args([])
    args.datasets = list(dataset_keys)
    args.methods = list(methods or ["raw_xgb", "budget_xgb", "learned_transform"])
    args.seeds = [int(seed) for seed in seeds]
    args.analysis_seed = int(seeds[0])
    args.results_dir = str(results_dir)
    args.allow_multiclass_reduction = bool(allow_multiclass_reduction)
    for key, value in FROZEN_CONTINUOUS_SHARED_ARGS.items():
        setattr(args, key, value)
    for key, value in FROZEN_CONTINUOUS_ARM_OVERRIDES[arm_name].items():
        setattr(args, key, value)
    return args


def frozen_continuous_recipe_payload(arm_name: str) -> dict[str, Any]:
    if arm_name not in FROZEN_CONTINUOUS_ARM_OVERRIDES:
        raise KeyError(f"Unknown frozen continuous arm: {arm_name}")
    payload = dict(FROZEN_CONTINUOUS_SHARED_ARGS)
    payload.update(FROZEN_CONTINUOUS_ARM_OVERRIDES[arm_name])
    return payload


def load_transform_checkpoint(checkpoint_path: Path, *, device: torch.device) -> tuple[TransformNet, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location=device)
    model = TransformNet(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload.get("transform_hidden_dim", 64)),
        n_hidden_layers=int(payload.get("transform_hidden_layers", 2)),
        n_lift=int(payload["n_lift"]),
        transform_mode=str(payload.get("transform_mode", "append")),
        numeric_indices=payload.get("numeric_indices"),
        atlas_num_experts=int(payload.get("atlas_num_experts", 4)),
        gate_hidden_dim=int(payload.get("gate_hidden_dim", 64)),
        gate_hidden_layers=int(payload.get("gate_hidden_layers", 2)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def remap_only_view(features: np.ndarray, *, input_dim: int) -> np.ndarray:
    return np.ascontiguousarray(features[:, : int(input_dim)], dtype=np.float32)


def load_probability_reference_baselines(
    *,
    probability_reference_dir: Path,
    dataset_keys: list[str],
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], float]]:
    summary = pd.read_csv(probability_reference_dir / "summary_table_by_seed.csv")
    tradeoff = pd.read_csv(probability_reference_dir / "tradeoff_curves.csv")
    dataset_mask = summary["dataset"].isin(dataset_keys) & summary["seed"].isin(seeds)
    baseline_summary = summary[dataset_mask & summary["method"].isin(["raw_xgb", "budget_xgb"])].copy()
    tradeoff_mask = tradeoff["dataset"].isin(dataset_keys) & tradeoff["seed"].isin(seeds)
    baseline_tradeoff = tradeoff[tradeoff_mask & tradeoff["method"].isin(["raw_xgb", "budget_xgb"])].copy()
    raw_lookup_df = summary[dataset_mask & summary["method"].eq("raw_xgb")][["dataset", "seed", "target_auc"]].copy()
    raw_target_lookup = {
        (str(row.dataset), int(row.seed)): float(row.target_auc)
        for row in raw_lookup_df.itertuples(index=False)
    }
    return baseline_summary, baseline_tradeoff, raw_target_lookup


__all__ = [
    "DEFAULT_CONTINUOUS_SEEDS",
    "FROZEN_CONTINUOUS_ARM_OVERRIDES",
    "FROZEN_CONTINUOUS_SHARED_ARGS",
    "build_frozen_continuous_real_args",
    "frozen_continuous_recipe_payload",
    "load_probability_reference_baselines",
    "load_transform_checkpoint",
    "remap_only_view",
]
