from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from learned_coordinates.common import (
    ScriptLogger,
    checkpoints_dir,
    figures_dir,
    metadata_dir,
    require_xgboost,
    resolve_run_dir,
    save_dataframe,
    save_json,
    seed_everything,
)
from learned_coordinates.data.generators import DEFAULT_REGIMES, REGIME_TITLES, generate_dataset
from learned_coordinates.eval.metrics import summarize_model_performance
from learned_coordinates.eval.viz import (
    plot_learned_history,
    plot_pca_projection,
    plot_ring_feature_analysis,
    plot_rotated_feature_analysis,
    plot_tradeoff_curves,
    plot_tree_native_feature_analysis,
)
from learned_coordinates.models.trainer import fit_learned_transform, fit_xgb_classifier
from learned_coordinates.io_utils import resolve_device

ALL_METHODS = (
    "raw_xgb",
    "budget_xgb",
    "random_rotation",
    "pca",
    "learned_transform",
)
DEFAULT_MULTI_SEEDS = [42, 43, 44, 45, 46]


def _orthogonal_matrix(seed: int, dim: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(raw)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return np.asarray(q * signs, dtype=np.float32)


def _fit_transform_baseline(
    method: str,
    train_features: np.ndarray,
    val_features: np.ndarray,
    test_features: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if method == "random_rotation":
        rotation = _orthogonal_matrix(seed, train_features.shape[1])
        return train_features @ rotation, val_features @ rotation, test_features @ rotation
    if method == "pca":
        pca = PCA(n_components=train_features.shape[1], random_state=seed)
        return (
            pca.fit_transform(train_features).astype(np.float32),
            pca.transform(val_features).astype(np.float32),
            pca.transform(test_features).astype(np.float32),
        )
    raise KeyError(f"Unsupported transform baseline: {method}")


def _compute_rotation_analysis(
    transform_model: torch.nn.Module,
    features: np.ndarray,
    *,
    input_dim: int,
    device: torch.device,
    true_active_directions: np.ndarray,
    max_samples: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    transform_model.eval()
    sample = torch.from_numpy(np.ascontiguousarray(features[:max_samples], dtype=np.float32)).to(device)
    sample.requires_grad_(True)
    transformed = transform_model(sample)
    lifted = transformed[:, input_dim:]
    sensitivity_rows: list[np.ndarray] = []
    direction_rows: list[np.ndarray] = []
    for lifted_idx in range(lifted.shape[1]):
        grad = torch.autograd.grad(
            lifted[:, lifted_idx].sum(),
            sample,
            retain_graph=lifted_idx < lifted.shape[1] - 1,
        )[0]
        grad_np = grad.detach().cpu().numpy()
        sensitivity_rows.append(np.mean(np.abs(grad_np), axis=0))
        direction = np.mean(grad_np, axis=0)
        direction_rows.append(direction)
    sensitivity = np.stack(sensitivity_rows, axis=0)
    learned_directions = np.stack(direction_rows, axis=0)
    learned_norm = np.linalg.norm(learned_directions, axis=1, keepdims=True) + 1e-8
    true_norm = np.linalg.norm(true_active_directions, axis=0, keepdims=True) + 1e-8
    cosine = np.abs((learned_directions @ true_active_directions) / learned_norm / true_norm)
    return sensitivity, cosine


def _compute_ring_analysis(
    transformed_features: np.ndarray,
    original_features: np.ndarray,
    *,
    input_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    lifted = transformed_features[:, input_dim:]
    radius_sq = np.sum(np.square(original_features[:, :3]), axis=1)
    correlations = []
    centered_radius = radius_sq - radius_sq.mean()
    radius_scale = centered_radius.std() + 1e-8
    for idx in range(lifted.shape[1]):
        centered_feature = lifted[:, idx] - lifted[:, idx].mean()
        corr = float(np.mean(centered_feature * centered_radius) / ((centered_feature.std() + 1e-8) * radius_scale))
        correlations.append(corr)
    return radius_sq, np.asarray(correlations, dtype=np.float32)


def _evaluate_standard_method(
    *,
    regime: str,
    method: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    n_estimators: int,
    max_depth: int,
    seed: int,
    n_jobs: int,
    target_auc: float | None,
    tree_method: str = "hist",
) -> tuple[Any, dict[str, Any], pd.DataFrame]:
    xgb_model = fit_xgb_classifier(
        train_features,
        train_labels,
        n_estimators=n_estimators,
        max_depth=max_depth,
        seed=seed,
        n_jobs=n_jobs,
        tree_method=tree_method,
    )
    summary_row, curve_df = summarize_model_performance(
        xgb_model,
        regime=regime,
        method=method,
        test_features=test_features,
        test_labels=test_labels,
        feature_dim=test_features.shape[1],
        target_auc=target_auc,
    )
    return xgb_model, summary_row, curve_df


def _resolve_seed_list(args: argparse.Namespace) -> list[int]:
    if getattr(args, "seeds", None):
        return [int(seed) for seed in args.seeds]
    if getattr(args, "seed", None) is not None:
        return [int(args.seed)]
    return list(DEFAULT_MULTI_SEEDS)


def _resolve_analysis_seed(args: argparse.Namespace, seeds: list[int]) -> int:
    candidate = getattr(args, "analysis_seed", None)
    if candidate is not None and int(candidate) in seeds:
        return int(candidate)
    return int(seeds[0])


def _summary_metric_aggregate(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    grouped = summary_df.groupby(["regime", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        test_auc_mean=("test_auc", "mean"),
        test_auc_std=("test_auc", "std"),
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_std=("test_accuracy", "std"),
        total_leaves_mean=("total_leaves", "mean"),
        total_leaves_std=("total_leaves", "std"),
        avg_tree_depth_mean=("avg_tree_depth", "mean"),
        avg_tree_depth_std=("avg_tree_depth", "std"),
        rounds_to_95pct_raw_auc_mean=("rounds_to_95pct_raw_auc", "mean"),
        rounds_to_95pct_raw_auc_std=("rounds_to_95pct_raw_auc", "std"),
        target_leaves_mean=("target_leaves", "mean"),
        target_leaves_std=("target_leaves", "std"),
        feature_usage_entropy_mean=("feature_usage_entropy", "mean"),
        feature_usage_entropy_std=("feature_usage_entropy", "std"),
        n_split_features_mean=("n_split_features", "mean"),
        n_split_features_std=("n_split_features", "std"),
        target_auc_mean=("target_auc", "mean"),
        target_auc_std=("target_auc", "std"),
        reached_target_rate=("reached_target", "mean"),
    )
    return grouped.sort_values(["regime", "method"]).reset_index(drop=True)


def _tradeoff_curve_aggregate(tradeoff_df: pd.DataFrame) -> pd.DataFrame:
    if tradeoff_df.empty:
        return pd.DataFrame()
    grouped = tradeoff_df.groupby(["regime", "method", "boosting_round"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        cumulative_leaves_mean=("cumulative_leaves", "mean"),
        cumulative_leaves_std=("cumulative_leaves", "std"),
        test_auc_mean=("test_auc", "mean"),
        test_auc_std=("test_auc", "std"),
    )
    return grouped.sort_values(["regime", "method", "boosting_round"]).reset_index(drop=True)


def _learned_history_aggregate(history_df: pd.DataFrame) -> pd.DataFrame:
    if history_df.empty:
        return pd.DataFrame()
    grouped = history_df.groupby(["regime", "epoch"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        val_auc_mean=("val_auc", "mean"),
        val_auc_std=("val_auc", "std"),
        val_loss_mean=("val_loss", "mean"),
        val_loss_std=("val_loss", "std"),
        train_objective_mean=("train_objective", "mean"),
        train_objective_std=("train_objective", "std"),
        surrogate_loss_mean=("surrogate_loss", "mean"),
        surrogate_loss_std=("surrogate_loss", "std"),
        total_leaves_mean=("total_leaves", "mean"),
        total_leaves_std=("total_leaves", "std"),
        avg_tree_depth_mean=("avg_tree_depth", "mean"),
        avg_tree_depth_std=("avg_tree_depth", "std"),
        diversity_penalty_mean=("diversity_penalty", "mean"),
        diversity_penalty_std=("diversity_penalty", "std"),
        feature_usage_entropy_mean=("feature_usage_entropy", "mean"),
        feature_usage_entropy_std=("feature_usage_entropy", "std"),
        n_split_features_mean=("n_split_features", "mean"),
        n_split_features_std=("n_split_features", "std"),
        selected_epoch_rate=("selected_epoch", "mean"),
        within_auc_tolerance_rate=("within_auc_tolerance", "mean"),
    )
    return grouped.sort_values(["regime", "epoch"]).reset_index(drop=True)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the learned coordinate-system experiment.")
    parser.add_argument("--regimes", nargs="+", default=list(DEFAULT_REGIMES), choices=list(DEFAULT_REGIMES))
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=list(ALL_METHODS))
    parser.add_argument("--seed", type=int, default=None, help="Single-seed override.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Explicit list of seeds. Default is 42 43 44 45 46.")
    parser.add_argument("--analysis-seed", type=int, default=None, help="Seed used for geometry figures and per-seed metadata copies.")
    parser.add_argument("--train-size", type=int, default=20_000)
    parser.add_argument("--val-size", type=int, default=5_000)
    parser.add_argument("--test-size", type=int, default=5_000)
    parser.add_argument("--n-features", type=int, default=10)
    parser.add_argument("--n-lift", type=int, default=3)
    parser.add_argument("--transform-hidden-dim", type=int, default=64)
    parser.add_argument("--transform-hidden-layers", type=int, default=2)
    parser.add_argument("--transform-mode", type=str, default="append", choices=["append", "numeric_remap", "atlas_numeric_remap"])
    parser.add_argument("--atlas-num-experts", type=int, default=4)
    parser.add_argument("--gate-hidden-dim", type=int, default=64)
    parser.add_argument("--gate-hidden-layers", type=int, default=2)
    parser.add_argument("--tree-budget", type=int, default=50)
    parser.add_argument("--tree-depth", type=int, default=4)
    parser.add_argument("--raw-estimators", type=int, default=500)
    parser.add_argument("--raw-depth", type=int, default=6)
    parser.add_argument("--alt-epochs", type=int, default=12)
    parser.add_argument("--alt-patience", type=int, default=4)
    parser.add_argument("--surrogate-epochs", type=int, default=15)
    parser.add_argument("--transform-epochs-per-alt", type=int, default=2)
    parser.add_argument("--teacher-round-caps", nargs="+", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--transform-learning-rate", type=float, default=1e-3)
    parser.add_argument("--surrogate-learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-l2-penalty", type=float, default=1e-5)
    parser.add_argument("--lifted-l2-penalty", type=float, default=1e-3)
    parser.add_argument("--lift-diversity-penalty", type=float, default=5e-3)
    parser.add_argument("--orthogonality-penalty", type=float, default=0.0)
    parser.add_argument("--gate-balance-penalty", type=float, default=0.0)
    parser.add_argument("--checkpoint-auc-tolerance", type=float, default=5e-4)
    parser.add_argument("--checkpoint-metric", type=str, default="val_auc", choices=["val_auc", "val_prefix_auc_area"])
    parser.add_argument("--checkpoint-curve-max-leaves", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--results-dir", type=str, default=None)
    return parser


def parse_args() -> argparse.Namespace:
    return build_arg_parser().parse_args()


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    require_xgboost()
    resolved_seeds = _resolve_seed_list(args)
    analysis_seed = _resolve_analysis_seed(args, resolved_seeds)
    seed_everything(resolved_seeds[0])
    run_dir = resolve_run_dir(resolved_seeds[0], results_dir=args.results_dir)
    fig_dir = figures_dir(run_dir)
    meta_dir = metadata_dir(run_dir)
    ckpt_dir = checkpoints_dir(run_dir)
    device = resolve_device(args.device)
    logger = ScriptLogger("learned_coordinates", run_dir)
    logger.log(f"Writing results to {run_dir}")
    config_payload = dict(vars(args))
    config_payload["resolved_seeds"] = resolved_seeds
    config_payload["analysis_seed"] = analysis_seed
    save_json(config_payload, run_dir / "run_config.json")

    summary_rows: list[dict[str, Any]] = []
    tradeoff_rows: list[pd.DataFrame] = []
    learned_histories: list[pd.DataFrame] = []

    try:
        for seed_idx, run_seed in enumerate(resolved_seeds):
            for regime_idx, regime in enumerate(args.regimes):
                regime_seed = run_seed + 101 * regime_idx
                logger.log(f"Generating regime={regime} base_seed={run_seed} regime_seed={regime_seed}", step="regime")
                bundle = generate_dataset(
                    regime=regime,
                    train_size=args.train_size,
                    val_size=args.val_size,
                    test_size=args.test_size,
                    n_features=args.n_features,
                    seed=regime_seed,
                )
                scaler = StandardScaler()
                train_scaled = scaler.fit_transform(bundle.train.features).astype(np.float32)
                val_scaled = scaler.transform(bundle.val.features).astype(np.float32)
                test_scaled = scaler.transform(bundle.test.features).astype(np.float32)

                per_seed_meta_dir = meta_dir / f"seed_{run_seed}"
                per_seed_ckpt_dir = ckpt_dir / f"seed_{run_seed}"
                per_seed_meta_dir.mkdir(parents=True, exist_ok=True)
                per_seed_ckpt_dir.mkdir(parents=True, exist_ok=True)
                regime_metadata = dict(bundle.metadata)
                regime_metadata["seed"] = run_seed
                regime_metadata["regime_seed"] = regime_seed
                regime_metadata["scaler_mean"] = scaler.mean_.tolist()
                regime_metadata["scaler_scale"] = scaler.scale_.tolist()
                save_json(regime_metadata, per_seed_meta_dir / f"{regime}.json")

                logger.log("Fitting raw reference XGBoost", step=f"{regime}/seed_{run_seed}")
                raw_model, raw_summary, raw_curve = _evaluate_standard_method(
                    regime=regime,
                    method="raw_xgb",
                    train_features=train_scaled,
                    train_labels=bundle.train.labels,
                    test_features=test_scaled,
                    test_labels=bundle.test.labels,
                    n_estimators=args.raw_estimators,
                    max_depth=args.raw_depth,
                    seed=regime_seed,
                    n_jobs=args.n_jobs,
                    target_auc=None,
                )
                raw_target_auc = 0.95 * float(raw_summary["test_auc"])
                raw_summary["seed"] = run_seed
                raw_summary["target_auc"] = raw_target_auc
                raw_summary["rounds_to_95pct_raw_auc"] = float("nan")
                raw_summary["target_leaves"] = float("nan")
                raw_summary["reached_target"] = True
                raw_curve.insert(0, "seed", run_seed)
                if "raw_xgb" in args.methods:
                    summary_rows.append(raw_summary)
                    tradeoff_rows.append(raw_curve)
                raw_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{regime}_raw_xgb.json"))

                if "budget_xgb" in args.methods:
                    logger.log("Fitting budget XGBoost baseline", step=f"{regime}/seed_{run_seed}")
                    budget_model, budget_summary, budget_curve = _evaluate_standard_method(
                        regime=regime,
                        method="budget_xgb",
                        train_features=train_scaled,
                        train_labels=bundle.train.labels,
                        test_features=test_scaled,
                        test_labels=bundle.test.labels,
                        n_estimators=args.tree_budget,
                        max_depth=args.tree_depth,
                        seed=regime_seed + 1,
                        n_jobs=args.n_jobs,
                        target_auc=raw_target_auc,
                    )
                    budget_summary["seed"] = run_seed
                    budget_curve.insert(0, "seed", run_seed)
                    summary_rows.append(budget_summary)
                    tradeoff_rows.append(budget_curve)
                    budget_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{regime}_budget_xgb.json"))

                for method_offset, method in enumerate(("random_rotation", "pca"), start=2):
                    if method not in args.methods:
                        continue
                    logger.log(f"Fitting {method} baseline", step=f"{regime}/seed_{run_seed}")
                    transformed_train, _, transformed_test = _fit_transform_baseline(
                        method,
                        train_scaled,
                        val_scaled,
                        test_scaled,
                        seed=regime_seed + method_offset,
                    )
                    baseline_model, baseline_summary, baseline_curve = _evaluate_standard_method(
                        regime=regime,
                        method=method,
                        train_features=transformed_train,
                        train_labels=bundle.train.labels,
                        test_features=transformed_test,
                        test_labels=bundle.test.labels,
                        n_estimators=args.tree_budget,
                        max_depth=args.tree_depth,
                        seed=regime_seed + method_offset,
                        n_jobs=args.n_jobs,
                        target_auc=raw_target_auc,
                    )
                    baseline_summary["seed"] = run_seed
                    baseline_curve.insert(0, "seed", run_seed)
                    summary_rows.append(baseline_summary)
                    tradeoff_rows.append(baseline_curve)
                    baseline_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{regime}_{method}.json"))

                if "learned_transform" in args.methods:
                    logger.log("Training learned transform", step=f"{regime}/seed_{run_seed}")
                    learned_artifacts = fit_learned_transform(
                        train_features=train_scaled,
                        train_labels=bundle.train.labels,
                        val_features=val_scaled,
                        val_labels=bundle.val.labels,
                        test_features=test_scaled,
                        input_dim=args.n_features,
                        n_lift=args.n_lift,
                        seed=regime_seed + 10,
                        tree_budget=args.tree_budget,
                        tree_depth=args.tree_depth,
                        n_jobs=args.n_jobs,
                        alt_epochs=args.alt_epochs,
                        alt_patience=args.alt_patience,
                        surrogate_epochs=args.surrogate_epochs,
                        transform_epochs_per_alt=args.transform_epochs_per_alt,
                        batch_size=args.batch_size,
                        device=device,
                        logger=logger,
                        transform_hidden_dim=getattr(args, "transform_hidden_dim", 64),
                        transform_hidden_layers=getattr(args, "transform_hidden_layers", 2),
                        transform_mode=getattr(args, "transform_mode", "append"),
                        numeric_indices=list(range(args.n_features)),
                        atlas_num_experts=getattr(args, "atlas_num_experts", 4),
                        gate_hidden_dim=getattr(args, "gate_hidden_dim", 64),
                        gate_hidden_layers=getattr(args, "gate_hidden_layers", 2),
                        transform_learning_rate=getattr(args, "transform_learning_rate", 1e-3),
                        surrogate_learning_rate=getattr(args, "surrogate_learning_rate", 1e-3),
                        weight_l2_penalty=getattr(args, "weight_l2_penalty", 1e-5),
                        lifted_l2_penalty=getattr(args, "lifted_l2_penalty", 1e-3),
                        lift_diversity_penalty=getattr(args, "lift_diversity_penalty", 5e-3),
                        orthogonality_penalty=getattr(args, "orthogonality_penalty", 0.0),
                        gate_balance_penalty=getattr(args, "gate_balance_penalty", 0.0),
                        checkpoint_auc_tolerance=getattr(args, "checkpoint_auc_tolerance", 5e-4),
                        teacher_round_caps=getattr(args, "teacher_round_caps", None),
                        checkpoint_metric=getattr(args, "checkpoint_metric", "val_auc"),
                        checkpoint_curve_max_leaves=getattr(args, "checkpoint_curve_max_leaves", None),
                    )
                    learned_summary, learned_curve = summarize_model_performance(
                        learned_artifacts.xgb_model,
                        regime=regime,
                        method="learned_transform",
                        test_features=learned_artifacts.transformed_test,
                        test_labels=bundle.test.labels,
                        feature_dim=learned_artifacts.transformed_test.shape[1],
                        target_auc=raw_target_auc,
                    )
                    learned_summary["seed"] = run_seed
                    learned_curve.insert(0, "seed", run_seed)
                    summary_rows.append(learned_summary)
                    tradeoff_rows.append(learned_curve)
                    learned_history = learned_artifacts.history.copy()
                    learned_history.insert(0, "seed", run_seed)
                    learned_history.insert(1, "regime", regime)
                    learned_histories.append(learned_history)

                    torch.save(
                        {
                            "state_dict": learned_artifacts.transform_state_dict,
                            "best_epoch": learned_artifacts.best_epoch,
                            "best_val_auc": learned_artifacts.best_val_auc,
                            "best_val_loss": learned_artifacts.best_val_loss,
                            "best_total_leaves": learned_artifacts.best_total_leaves,
                            "input_dim": args.n_features,
                            "n_lift": args.n_lift,
                            "transform_hidden_dim": getattr(args, "transform_hidden_dim", 64),
                            "transform_hidden_layers": getattr(args, "transform_hidden_layers", 2),
                            "transform_mode": getattr(args, "transform_mode", "append"),
                            "atlas_num_experts": getattr(args, "atlas_num_experts", 4),
                            "gate_hidden_dim": getattr(args, "gate_hidden_dim", 64),
                            "gate_hidden_layers": getattr(args, "gate_hidden_layers", 2),
                            "teacher_round_caps": getattr(args, "teacher_round_caps", None),
                            "checkpoint_metric": getattr(args, "checkpoint_metric", "val_auc"),
                            "checkpoint_curve_max_leaves": getattr(args, "checkpoint_curve_max_leaves", None),
                            "gate_statistics": learned_artifacts.gate_statistics,
                        },
                        per_seed_ckpt_dir / f"{regime}_transform.pt",
                    )
                    learned_artifacts.xgb_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{regime}_learned_xgb.json"))

                    if run_seed == analysis_seed:
                        projection_path = fig_dir / f"{regime}_projection.png"
                        plot_pca_projection(
                            test_scaled,
                            learned_artifacts.transformed_test,
                            bundle.test.labels,
                            projection_path,
                            title=f"{REGIME_TITLES[regime]}: original vs learned coordinates (seed {analysis_seed})",
                        )

                        if regime == "rotated_sparse_hyperplane":
                            sensitivity, cosine = _compute_rotation_analysis(
                                learned_artifacts.transform_model,
                                train_scaled,
                                input_dim=args.n_features,
                                device=device,
                                true_active_directions=np.asarray(bundle.metadata["true_active_directions"], dtype=np.float32),
                            )
                            plot_rotated_feature_analysis(
                                sensitivity,
                                cosine,
                                fig_dir / f"{regime}_feature_analysis.png",
                                title=f"{REGIME_TITLES[regime]}: lifted-feature geometry (seed {analysis_seed})",
                            )
                            save_json(
                                {
                                    "analysis_seed": analysis_seed,
                                    "average_absolute_jacobian": sensitivity.tolist(),
                                    "cosine_similarity": cosine.tolist(),
                                },
                                meta_dir / f"{regime}_analysis.json",
                            )
                        elif regime == "ring_vs_center":
                            radius_sq, correlations = _compute_ring_analysis(
                                learned_artifacts.transformed_test,
                                test_scaled,
                                input_dim=args.n_features,
                            )
                            plot_ring_feature_analysis(
                                radius_sq,
                                learned_artifacts.transformed_test[:, args.n_features :],
                                correlations,
                                fig_dir / f"{regime}_feature_analysis.png",
                                title=f"{REGIME_TITLES[regime]}: lifted features vs radius (seed {analysis_seed})",
                            )
                            save_json(
                                {
                                    "analysis_seed": analysis_seed,
                                    "radius_feature_correlation": correlations.tolist(),
                                },
                                meta_dir / f"{regime}_analysis.json",
                            )
                        else:
                            plot_tree_native_feature_analysis(
                                test_scaled,
                                learned_artifacts.transformed_test[:, args.n_features :],
                                fig_dir / f"{regime}_feature_analysis.png",
                                title=f"{REGIME_TITLES[regime]}: near-identity diagnostic (seed {analysis_seed})",
                            )

        summary_df = pd.DataFrame(summary_rows).sort_values(["seed", "regime", "method"]).reset_index(drop=True)
        tradeoff_df = (
            pd.concat(tradeoff_rows, ignore_index=True).sort_values(["seed", "regime", "method", "boosting_round"]).reset_index(drop=True)
            if tradeoff_rows
            else pd.DataFrame()
        )
        learned_history_df = (
            pd.concat(learned_histories, ignore_index=True).sort_values(["seed", "regime", "epoch"]).reset_index(drop=True)
            if learned_histories
            else pd.DataFrame()
        )
        summary_aggregate_df = _summary_metric_aggregate(summary_df)
        tradeoff_aggregate_df = _tradeoff_curve_aggregate(tradeoff_df)
        learned_history_aggregate_df = _learned_history_aggregate(learned_history_df)

        save_dataframe(summary_df, run_dir / "summary_metrics.csv")
        save_dataframe(summary_df, run_dir / "summary_metrics_by_seed.csv")
        save_dataframe(summary_aggregate_df, run_dir / "summary_metrics_aggregate.csv")
        save_dataframe(tradeoff_df, run_dir / "tradeoff_curves.csv")
        save_dataframe(tradeoff_aggregate_df, run_dir / "tradeoff_curves_aggregate.csv")
        save_dataframe(learned_history_df, run_dir / "learned_history.csv")
        save_dataframe(learned_history_aggregate_df, run_dir / "learned_history_aggregate.csv")

        tradeoff_plot_df = tradeoff_aggregate_df if len(resolved_seeds) > 1 else tradeoff_df
        history_plot_df = learned_history_aggregate_df if len(resolved_seeds) > 1 else learned_history_df
        for regime in args.regimes:
            regime_tradeoff = tradeoff_plot_df[tradeoff_plot_df["regime"] == regime]
            if not regime_tradeoff.empty:
                plot_tradeoff_curves(
                    regime_tradeoff,
                    fig_dir / f"{regime}_tradeoff.png",
                    title=f"{REGIME_TITLES[regime]}: complexity vs accuracy",
                )
            if "learned_transform" in args.methods:
                regime_history = history_plot_df[history_plot_df["regime"] == regime]
                if not regime_history.empty:
                    history_title = f"{REGIME_TITLES[regime]}: learned-transform history"
                    if len(resolved_seeds) > 1:
                        history_title += " (mean across seeds)"
                    plot_learned_history(
                        regime_history,
                        fig_dir / f"{regime}_learned_history.png",
                        title=history_title,
                    )

        logger.log(
            f"Completed run. Seeds={resolved_seeds} summary_rows={len(summary_df)} "
            f"aggregate_rows={len(summary_aggregate_df)} figures_dir={fig_dir}"
        )
        return {
            "summary_metrics": summary_df,
            "summary_metrics_aggregate": summary_aggregate_df,
            "tradeoff_curves": tradeoff_df,
            "tradeoff_curves_aggregate": tradeoff_aggregate_df,
            "learned_history": learned_history_df,
            "learned_history_aggregate": learned_history_aggregate_df,
        }
    finally:
        logger.close()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
