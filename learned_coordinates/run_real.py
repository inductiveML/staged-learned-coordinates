from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from learned_coordinates.common import (
    ScriptLogger,
    checkpoints_dir,
    default_results_root,
    ensure_dir,
    metadata_dir,
    require_openml,
    require_xgboost,
    save_dataframe,
    save_json,
    seed_everything,
)
from learned_coordinates.data.real_datasets import (
    DEFAULT_REAL_DATASETS,
    REAL_DATASET_GROUP_TITLES,
    REAL_DATASET_SPECS,
    REAL_DATASET_TITLES,
    load_real_dataset,
)
from learned_coordinates.eval.metrics import compute_feature_family_gain_shares, summarize_model_performance
from learned_coordinates.eval.viz import (
    plot_learned_history,
    plot_lift_feature_magnitudes,
    plot_tradeoff_curves,
)
from learned_coordinates.models.trainer import fit_learned_transform
from learned_coordinates.models.two_view import fit_two_view_refine_ensemble
from learned_coordinates.run import (
    ALL_METHODS,
    _evaluate_standard_method,
    _fit_transform_baseline,
    _learned_history_aggregate,
    _summary_metric_aggregate,
    _tradeoff_curve_aggregate,
)
from learned_coordinates.io_utils import resolve_device

DEFAULT_REAL_SEEDS = [42, 43, 44]
REAL_METHODS = tuple(list(ALL_METHODS) + ["two_view_refine"])


def _build_run_dir(results_dir: str | None = None) -> Path:
    if results_dir:
        path = Path(results_dir).expanduser().resolve()
    else:
        path = default_results_root() / f"real_datasets_{time.strftime('%Y%m%d_%H%M%S')}"
    ensure_dir(path)
    return path


def _resolve_seed_list(args: argparse.Namespace) -> list[int]:
    if getattr(args, "seeds", None):
        return [int(seed) for seed in args.seeds]
    if getattr(args, "seed", None) is not None:
        return [int(args.seed)]
    return list(DEFAULT_REAL_SEEDS)


def _resolve_analysis_seed(args: argparse.Namespace, seeds: list[int]) -> int:
    candidate = getattr(args, "analysis_seed", None)
    if candidate is not None and int(candidate) in seeds:
        return int(candidate)
    return int(seeds[0])


def _dataset_seed(run_seed: int, dataset_key: str) -> int:
    spec = REAL_DATASET_SPECS[dataset_key]
    return int(run_seed + 1009 * spec.openml_id)


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or abs(denominator) < 1e-12:
        return float("nan")
    return float(numerator / denominator)


def _compute_raw_target_prefix(summary_df: pd.DataFrame, tradeoff_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    raw_summary = summary_df[summary_df["method"] == "raw_xgb"]
    for raw_row in raw_summary.itertuples(index=False):
        target_auc = float(raw_row.target_auc)
        curve = tradeoff_df[
            (tradeoff_df["seed"] == raw_row.seed)
            & (tradeoff_df["regime"] == raw_row.regime)
            & (tradeoff_df["method"] == "raw_xgb")
        ].sort_values("boosting_round")
        if curve.empty:
            continue
        hit_rows = curve[curve["test_auc"] >= target_auc]
        if hit_rows.empty:
            continue
        hit = hit_rows.iloc[0]
        rows.append(
            {
                "seed": int(raw_row.seed),
                "regime": str(raw_row.regime),
                "raw_target_round": float(hit["boosting_round"]),
                "raw_target_leaves": float(hit["cumulative_leaves"]),
            }
        )
    per_seed = pd.DataFrame(rows)
    if per_seed.empty:
        return per_seed, pd.DataFrame()
    aggregate = per_seed.groupby("regime", as_index=False).agg(
        raw_target_round_mean=("raw_target_round", "mean"),
        raw_target_round_std=("raw_target_round", "std"),
        raw_target_leaves_mean=("raw_target_leaves", "mean"),
        raw_target_leaves_std=("raw_target_leaves", "std"),
    )
    return per_seed, aggregate


def _aggregate_lift_activity(lift_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if lift_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    per_dataset = lift_df.groupby("regime", as_index=False).agg(
        mean_abs_lift_magnitude_mean=("mean_abs_value", "mean"),
        mean_abs_lift_magnitude_std=("mean_abs_value", "std"),
    )
    per_channel = lift_df.groupby(["regime", "channel"], as_index=False).agg(
        mean_abs_value_mean=("mean_abs_value", "mean"),
        mean_abs_value_std=("mean_abs_value", "std"),
    )
    return per_dataset, per_channel


def _aggregate_feature_family_shares(summary_df: pd.DataFrame) -> pd.DataFrame:
    share_columns = [
        "gain_share_remapped_numeric",
        "gain_share_lift",
        "gain_share_categorical_passthrough",
    ]
    available = [column for column in share_columns if column in summary_df.columns]
    if not available:
        return pd.DataFrame()
    learned_df = summary_df[summary_df["method"] == "learned_transform"].copy()
    if learned_df.empty:
        return pd.DataFrame()
    agg_spec: dict[str, tuple[str, str]] = {}
    for column in available:
        agg_spec[f"{column}_mean"] = (column, "mean")
        agg_spec[f"{column}_std"] = (column, "std")
    return learned_df.groupby(["regime", "method"], as_index=False).agg(**agg_spec)


def _aggregate_gate_usage(summary_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    learned_df = summary_df[summary_df["method"] == "learned_transform"].copy()
    if learned_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    scalar_columns = [column for column in ["gate_entropy", "gate_top1_entropy", "gate_mean_max_prob"] if column in learned_df.columns]
    expert_mass_columns = sorted(column for column in learned_df.columns if column.startswith("gate_expert_mass_"))
    top1_columns = sorted(column for column in learned_df.columns if column.startswith("gate_top1_freq_"))

    aggregate_rows: list[dict[str, Any]] = []
    expert_rows: list[dict[str, Any]] = []
    for regime, regime_df in learned_df.groupby("regime", sort=True):
        row: dict[str, Any] = {"regime": regime, "method": "learned_transform"}
        for column in scalar_columns:
            row[f"{column}_mean"] = float(regime_df[column].mean())
            row[f"{column}_std"] = float(regime_df[column].std())
        aggregate_rows.append(row)
        for column_set, metric_name in ((expert_mass_columns, "expert_mass"), (top1_columns, "top1_frequency")):
            for column in column_set:
                expert_idx = int(column.rsplit("_", 1)[-1])
                expert_rows.append(
                    {
                        "regime": regime,
                        "method": "learned_transform",
                        "expert": expert_idx,
                        "metric": metric_name,
                        "mean": float(regime_df[column].mean()),
                        "std": float(regime_df[column].std()),
                    }
                )
    return pd.DataFrame(aggregate_rows), pd.DataFrame(expert_rows)


def _compute_method_rank_table(
    summary_table: pd.DataFrame,
    raw_prefix_aggregate: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    raw_lookup = raw_prefix_aggregate.set_index("regime").to_dict(orient="index") if not raw_prefix_aggregate.empty else {}
    ranking_records: list[dict[str, Any]] = []
    rank_map: dict[str, dict[str, int]] = {}
    for regime, regime_df in summary_table.groupby("regime", sort=True):
        candidate_rows: list[dict[str, Any]] = []
        for row in regime_df.itertuples(index=False):
            if row.method == "raw_xgb":
                raw_stats = raw_lookup.get(regime, {})
                candidate_rows.append(
                    {
                        "regime": regime,
                        "method": row.method,
                        "reached_all": True,
                        "target_score": float(raw_stats.get("raw_target_leaves_mean", float("inf"))),
                        "test_auc_mean": float(row.test_auc_mean),
                    }
                )
            else:
                reached_all = bool(np.isclose(float(row.reached_target_rate), 1.0))
                target_score = float(row.target_leaves_mean) if reached_all and np.isfinite(row.target_leaves_mean) else float("inf")
                candidate_rows.append(
                    {
                        "regime": regime,
                        "method": row.method,
                        "reached_all": reached_all,
                        "target_score": target_score,
                        "test_auc_mean": float(row.test_auc_mean),
                    }
                )
        candidate_rows.sort(
            key=lambda item: (
                not item["reached_all"],
                item["target_score"],
                -item["test_auc_mean"],
            )
        )
        rank_map[regime] = {}
        for rank, candidate in enumerate(candidate_rows, start=1):
            candidate["target_rank"] = rank
            ranking_records.append(candidate)
            rank_map[regime][str(candidate["method"])] = int(rank)
    return pd.DataFrame(ranking_records), rank_map


def _benefit_category(row: pd.Series) -> str:
    learned_reached = float(row["learned_reached_target_rate"])
    budget_reached = float(row["budget_reached_target_rate"])
    learned_auc_minus_budget = float(row["learned_auc_minus_budget"])
    learned_target_ratio = float(row["learned_vs_budget_target_ratio"])
    if learned_reached > budget_reached + 1e-9:
        return "helps"
    if learned_reached + 1e-9 < budget_reached:
        return "hurts"
    if np.isfinite(learned_target_ratio):
        if learned_target_ratio <= 0.90 and learned_auc_minus_budget >= -0.002:
            return "helps"
        if learned_target_ratio >= 1.10 and learned_auc_minus_budget <= 0.002:
            return "hurts"
    if learned_auc_minus_budget > 0.01:
        return "helps"
    if learned_auc_minus_budget < -0.01:
        return "hurts"
    return "neutral"


def _benefit_score(row: pd.Series) -> float:
    learned_reached = float(row["learned_reached_target_rate"])
    budget_reached = float(row["budget_reached_target_rate"])
    target_ratio = float(row["learned_vs_budget_target_ratio"])
    auc_delta = float(row["learned_auc_minus_budget"])
    if learned_reached >= 1.0 and budget_reached < 1.0:
        return float(2.0 + auc_delta)
    if learned_reached < 1.0 and budget_reached >= 1.0:
        return float(-2.0 + auc_delta)
    if np.isfinite(target_ratio) and target_ratio > 0.0:
        return float(np.log(1.0 / target_ratio))
    return auc_delta


def _build_dataset_analysis(
    summary_table: pd.DataFrame,
    raw_prefix_aggregate: pd.DataFrame,
    rank_map: dict[str, dict[str, int]],
) -> pd.DataFrame:
    def get_method_row(methods: pd.DataFrame, method: str) -> pd.Series:
        if method in methods.index:
            return methods.loc[method]
        return pd.Series({column: float("nan") for column in methods.columns}, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    raw_prefix_lookup = raw_prefix_aggregate.set_index("regime").to_dict(orient="index") if not raw_prefix_aggregate.empty else {}
    for regime, regime_df in summary_table.groupby("regime", sort=True):
        methods = regime_df.set_index("method")
        learned = get_method_row(methods, "learned_transform")
        budget = get_method_row(methods, "budget_xgb")
        raw = get_method_row(methods, "raw_xgb")
        pca = get_method_row(methods, "pca")
        rotation = get_method_row(methods, "random_rotation")
        raw_prefix = raw_prefix_lookup.get(regime, {})
        row = {
            "regime": regime,
            "dataset_title": REAL_DATASET_TITLES[regime],
            "dataset_group": REAL_DATASET_SPECS[regime].group,
            "dataset_group_title": REAL_DATASET_GROUP_TITLES[REAL_DATASET_SPECS[regime].group],
            "n_seeds": int(regime_df["n_seeds"].max()),
            "learned_test_auc_mean": float(learned["test_auc_mean"]),
            "budget_test_auc_mean": float(budget["test_auc_mean"]),
            "raw_test_auc_mean": float(raw["test_auc_mean"]),
            "learned_auc_minus_budget": float(learned["test_auc_mean"] - budget["test_auc_mean"]),
            "learned_auc_minus_raw": float(learned["test_auc_mean"] - raw["test_auc_mean"]),
            "learned_total_leaves_mean": float(learned["total_leaves_mean"]),
            "budget_total_leaves_mean": float(budget["total_leaves_mean"]),
            "learned_final_leaves_vs_budget_ratio": _safe_ratio(
                float(learned["total_leaves_mean"]),
                float(budget["total_leaves_mean"]),
            ),
            "learned_target_round_mean": float(learned["rounds_to_95pct_raw_auc_mean"]),
            "budget_target_round_mean": float(budget["rounds_to_95pct_raw_auc_mean"]),
            "pca_target_round_mean": float(pca["rounds_to_95pct_raw_auc_mean"]),
            "rotation_target_round_mean": float(rotation["rounds_to_95pct_raw_auc_mean"]),
            "learned_target_leaves_mean": float(learned["target_leaves_mean"]),
            "budget_target_leaves_mean": float(budget["target_leaves_mean"]),
            "pca_target_leaves_mean": float(pca["target_leaves_mean"]),
            "rotation_target_leaves_mean": float(rotation["target_leaves_mean"]),
            "raw_target_round_mean": float(raw_prefix.get("raw_target_round_mean", float("nan"))),
            "raw_target_leaves_mean": float(raw_prefix.get("raw_target_leaves_mean", float("nan"))),
            "learned_reached_target_rate": float(learned["reached_target_rate"]),
            "budget_reached_target_rate": float(budget["reached_target_rate"]),
            "pca_reached_target_rate": float(pca["reached_target_rate"]),
            "rotation_reached_target_rate": float(rotation["reached_target_rate"]),
            "learned_vs_budget_target_ratio": _safe_ratio(
                float(learned["target_leaves_mean"]),
                float(budget["target_leaves_mean"]),
            ),
            "learned_vs_raw_prefix_ratio": _safe_ratio(
                float(learned["target_leaves_mean"]),
                float(raw_prefix.get("raw_target_leaves_mean", float("nan"))),
            ),
            "learned_mean_abs_lift_magnitude_mean": float(learned.get("mean_abs_lift_magnitude_mean", float("nan"))),
            "learned_mean_abs_lift_magnitude_std": float(learned.get("mean_abs_lift_magnitude_std", float("nan"))),
            "learned_target_rank": int(rank_map.get(regime, {}).get("learned_transform", 0)),
            "budget_target_rank": int(rank_map.get(regime, {}).get("budget_xgb", 0)),
            "pca_target_rank": int(rank_map.get(regime, {}).get("pca", 0)),
            "rotation_target_rank": int(rank_map.get(regime, {}).get("random_rotation", 0)),
            "raw_target_rank": int(rank_map.get(regime, {}).get("raw_xgb", 0)),
        }
        row["benefit_score"] = _benefit_score(pd.Series(row))
        row["benefit_category"] = _benefit_category(pd.Series(row))
        best_method = min(rank_map.get(regime, {"raw_xgb": 1}).items(), key=lambda item: item[1])[0]
        row["best_method_by_target"] = best_method
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset_group", "regime"]).reset_index(drop=True)


def _format_metric(mean_value: float, std_value: float, precision: int = 4) -> str:
    if not np.isfinite(mean_value):
        return "n/a"
    if not np.isfinite(std_value):
        return f"{mean_value:.{precision}f}"
    return f"{mean_value:.{precision}f} +/- {std_value:.{precision}f}"


def _build_headline_report(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    summary_table: pd.DataFrame,
    dataset_analysis: pd.DataFrame,
    rank_table: pd.DataFrame,
    failures: list[dict[str, Any]],
) -> str:
    lines: list[str] = []
    lines.append("# Real Dataset Validation: Learned Coordinate Systems for Tree Ensembles")
    lines.append("")
    lines.append("## Run Setup")
    lines.append(f"- Datasets: {', '.join(REAL_DATASET_TITLES[key] for key in args.datasets)}")
    lines.append(f"- Seeds: {', '.join(str(seed) for seed in _resolve_seed_list(args))}")
    lines.append(
        f"- Tree budgets: raw={args.raw_estimators}xdepth{args.raw_depth}, "
        f"budget={args.tree_budget}xdepth{args.tree_depth}"
    )
    lines.append(
        f"- Learned transform: mode={getattr(args, 'transform_mode', 'append')}, "
        f"n_lift={args.n_lift}, hidden={getattr(args, 'transform_hidden_dim', 64)}, "
        f"layers={getattr(args, 'transform_hidden_layers', 2)}, alt_epochs={args.alt_epochs}, "
        f"diversity_penalty={args.lift_diversity_penalty}"
    )
    lines.append(
        f"- Surrogate: mode={getattr(args, 'surrogate_mode', 'probability')}, "
        f"hidden={getattr(args, 'surrogate_hidden_dim', 128)}, "
        f"layers={getattr(args, 'surrogate_hidden_layers', 2)}, epochs={args.surrogate_epochs}"
    )
    if getattr(args, "transform_mode", "append") == "atlas_numeric_remap":
        lines.append(
            f"- Atlas gating: experts={getattr(args, 'atlas_num_experts', 4)}, "
            f"gate_hidden={getattr(args, 'gate_hidden_dim', 64)}, "
            f"gate_layers={getattr(args, 'gate_hidden_layers', 2)}, "
            f"gate_balance_penalty={getattr(args, 'gate_balance_penalty', 0.0)}"
        )
    if getattr(args, "teacher_round_caps", None):
        lines.append(
            f"- Teacher round caps: {', '.join(str(cap) for cap in getattr(args, 'teacher_round_caps', []))}; "
            f"checkpoint_metric={getattr(args, 'checkpoint_metric', 'val_auc')}"
        )
    lines.append(f"- Categorical encoding: {getattr(args, 'categorical_encoding', 'ordinal')}")
    lines.append("")

    if dataset_analysis.empty:
        lines.append("No dataset completed successfully.")
        if failures:
            lines.append("")
            lines.append("## Failures")
            for failure in failures:
                lines.append(f"- {failure['dataset']}: {failure['error']}")
        return "\n".join(lines) + "\n"

    helps = dataset_analysis[dataset_analysis["benefit_category"] == "helps"]
    neutral = dataset_analysis[dataset_analysis["benefit_category"] == "neutral"]
    hurts = dataset_analysis[dataset_analysis["benefit_category"] == "hurts"]

    lines.append("## 1. Complexity-at-target transfer")
    if helps.empty:
        lines.append("- Learned transform did not produce a clear complexity-at-target win on any completed real dataset.")
    else:
        lines.append(
            f"- Learned transform produced a clear complexity-at-target win on {len(helps)}/{len(dataset_analysis)} datasets: "
            + ", ".join(
                f"{row.dataset_title} (rank {row.learned_target_rank}, target ratio {row.learned_vs_budget_target_ratio:.3f})"
                for row in helps.itertuples(index=False)
            )
        )
    if not neutral.empty:
        lines.append(
            "- Neutral datasets: "
            + ", ".join(
                f"{row.dataset_title} (rank {row.learned_target_rank}, target ratio "
                f"{'n/a' if not np.isfinite(row.learned_vs_budget_target_ratio) else f'{row.learned_vs_budget_target_ratio:.3f}'})"
                for row in neutral.itertuples(index=False)
            )
        )
    if not hurts.empty:
        lines.append(
            "- Datasets where the learned transform looks harmful: "
            + ", ".join(
                f"{row.dataset_title} (rank {row.learned_target_rank}, AUC delta {row.learned_auc_minus_budget:+.4f})"
                for row in hurts.itertuples(index=False)
            )
        )

    group_summary = dataset_analysis.groupby("dataset_group_title", as_index=False).agg(
        mean_learned_rank=("learned_target_rank", "mean"),
        mean_benefit_score=("benefit_score", "mean"),
        mean_lift_activity=("learned_mean_abs_lift_magnitude_mean", "mean"),
    )
    lines.append(
        "- Group-level pattern: "
        + "; ".join(
            f"{row.dataset_group_title}: mean learned rank {row.mean_learned_rank:.2f}, "
            f"mean benefit score {row.mean_benefit_score:+.3f}, "
            f"mean lift activity {row.mean_lift_activity:.3f}"
            for row in group_summary.itertuples(index=False)
        )
    )
    lines.append("")

    lines.append("## 2. Transform activity vs benefit")
    activity = dataset_analysis["learned_mean_abs_lift_magnitude_mean"].to_numpy(dtype=np.float64)
    benefit = dataset_analysis["benefit_score"].to_numpy(dtype=np.float64)
    if len(activity) >= 2 and np.nanstd(activity) > 0 and np.nanstd(benefit) > 0:
        corr = float(np.corrcoef(activity, benefit)[0, 1])
        lines.append(f"- Across datasets, lift activity vs benefit-score correlation = {corr:+.3f}.")
    else:
        lines.append("- Not enough variation to compute a stable activity/benefit correlation.")
    lines.append(
        "- Highest-activity datasets: "
        + ", ".join(
            f"{row.dataset_title} ({row.learned_mean_abs_lift_magnitude_mean:.3f}, {row.benefit_category})"
            for row in dataset_analysis.sort_values("learned_mean_abs_lift_magnitude_mean", ascending=False).head(3).itertuples(index=False)
        )
    )
    lines.append(
        "- Lowest-activity datasets: "
        + ", ".join(
            f"{row.dataset_title} ({row.learned_mean_abs_lift_magnitude_mean:.3f}, {row.benefit_category})"
            for row in dataset_analysis.sort_values("learned_mean_abs_lift_magnitude_mean", ascending=True).head(3).itertuples(index=False)
        )
    )
    lines.append("")

    lines.append("## 3. Harm cases")
    if hurts.empty:
        lines.append("- No dataset met the current harmfulness threshold.")
    else:
        for row in hurts.itertuples(index=False):
            lines.append(
                f"- {row.dataset_title}: learned rank={row.learned_target_rank}, "
                f"budget rank={row.budget_target_rank}, learned AUC delta={row.learned_auc_minus_budget:+.4f}, "
                f"learned target ratio={'n/a' if not np.isfinite(row.learned_vs_budget_target_ratio) else f'{row.learned_vs_budget_target_ratio:.3f}'}"
            )
    lines.append("")

    lines.append("## 4. Cross-dataset ranking")
    if rank_table.empty:
        lines.append("- No method-rank table was produced.")
    else:
        rank_rows = (
            rank_table.groupby("method", as_index=False)["target_rank"]
            .mean()
            .sort_values("target_rank")
            .itertuples(index=False)
        )
        lines.append(
            "- Average target-complexity rank across datasets: "
            + ", ".join(f"{row.method}={row.target_rank:.2f}" for row in rank_rows)
        )

    lines.append("")
    lines.append("## Dataset Table")
    lines.append("| Dataset | Group | Learned rank | Benefit | Learned target leaves | Budget target leaves | Raw target leaves | Lift activity |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for row in dataset_analysis.itertuples(index=False):
        learned_target = "n/a" if not np.isfinite(row.learned_target_leaves_mean) else f"{row.learned_target_leaves_mean:.1f}"
        budget_target = "n/a" if not np.isfinite(row.budget_target_leaves_mean) else f"{row.budget_target_leaves_mean:.1f}"
        raw_target = "n/a" if not np.isfinite(row.raw_target_leaves_mean) else f"{row.raw_target_leaves_mean:.1f}"
        lines.append(
            f"| {row.dataset_title} | {row.dataset_group_title} | {row.learned_target_rank} | {row.benefit_category} | "
            f"{learned_target} | {budget_target} | {raw_target} | {row.learned_mean_abs_lift_magnitude_mean:.3f} |"
        )

    if failures:
        lines.append("")
        lines.append("## Failures / Skips")
        for failure in failures:
            lines.append(f"- {failure['dataset']}: {failure['error']}")

    lines.append("")
    lines.append(f"Artifacts were written to `{run_dir}`.")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run learned-coordinate experiments on real OpenML datasets.")
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_REAL_DATASETS))
    parser.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=list(REAL_METHODS))
    parser.add_argument("--seed", type=int, default=None, help="Single-seed override.")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="Explicit list of seeds. Default is 42 43 44.")
    parser.add_argument("--analysis-seed", type=int, default=None, help="Seed used for per-dataset diagnostic metadata.")
    parser.add_argument("--max-train-size", type=int, default=20_000)
    parser.add_argument("--max-val-size", type=int, default=5_000)
    parser.add_argument("--max-test-size", type=int, default=5_000)
    parser.add_argument("--subsample-threshold", type=int, default=50_000)
    parser.add_argument("--categorical-encoding", type=str, default="ordinal", choices=["ordinal", "one_hot"])
    parser.add_argument("--allow-multiclass-reduction", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--tree-method", type=str, default="hist", choices=["hist", "approx", "exact"])
    parser.add_argument("--alt-epochs", type=int, default=15)
    parser.add_argument("--alt-patience", type=int, default=4)
    parser.add_argument("--surrogate-epochs", type=int, default=15)
    parser.add_argument("--transform-epochs-per-alt", type=int, default=2)
    parser.add_argument("--teacher-round-caps", nargs="+", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--transform-learning-rate", type=float, default=1e-3)
    parser.add_argument("--surrogate-learning-rate", type=float, default=1e-3)
    parser.add_argument("--surrogate-mode", type=str, default="probability", choices=["probability", "multiscale_margin", "blended_prob_margin"])
    parser.add_argument("--surrogate-hidden-dim", type=int, default=128)
    parser.add_argument("--surrogate-hidden-layers", type=int, default=2)
    parser.add_argument("--margin-rounds", nargs="+", type=int, default=[8, 16, 32, 50])
    parser.add_argument("--margin-loss-weights", nargs="+", type=float, default=[0.05, 0.10, 0.15, 0.50])
    parser.add_argument("--margin-bce-weight", type=float, default=0.20)
    parser.add_argument("--loss-gate-beta", type=float, default=0.05)
    parser.add_argument("--weight-l2-penalty", type=float, default=1e-4)
    parser.add_argument("--lifted-l2-penalty", type=float, default=1e-3)
    parser.add_argument("--lift-diversity-penalty", type=float, default=0.1)
    parser.add_argument("--orthogonality-penalty", type=float, default=0.0)
    parser.add_argument("--gate-balance-penalty", type=float, default=0.0)
    parser.add_argument("--checkpoint-auc-tolerance", type=float, default=5e-4)
    parser.add_argument("--checkpoint-metric", type=str, default="val_auc", choices=["val_auc", "val_prefix_auc_area"])
    parser.add_argument("--checkpoint-curve-max-leaves", type=int, default=None)
    parser.add_argument("--checkpoint-target-fraction", type=float, default=None)
    parser.add_argument("--target-auc-fraction", type=float, default=0.95)
    parser.add_argument("--two-view-prefix-rounds", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--results-dir", type=str, default=None)
    return parser


def parse_args() -> argparse.Namespace:
    return build_arg_parser().parse_args()


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    require_xgboost()
    require_openml()
    resolved_seeds = _resolve_seed_list(args)
    analysis_seed = _resolve_analysis_seed(args, resolved_seeds)
    seed_everything(resolved_seeds[0])
    run_dir = _build_run_dir(args.results_dir)
    per_dataset_root = run_dir / "per_dataset"
    ensure_dir(per_dataset_root)
    meta_dir = metadata_dir(run_dir)
    ckpt_dir = checkpoints_dir(run_dir)
    device = resolve_device(args.device)
    logger = ScriptLogger("learned_coordinates_real", run_dir)
    logger.log(f"Writing results to {run_dir}")
    config_payload = dict(vars(args))
    config_payload["resolved_seeds"] = resolved_seeds
    config_payload["analysis_seed"] = analysis_seed
    save_json(config_payload, run_dir / "run_config.json")

    summary_rows: list[dict[str, Any]] = []
    tradeoff_rows: list[pd.DataFrame] = []
    learned_histories: list[pd.DataFrame] = []
    lift_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    try:
        for seed_idx, run_seed in enumerate(resolved_seeds):
            for dataset_idx, dataset_key in enumerate(args.datasets):
                dataset_seed = _dataset_seed(run_seed, dataset_key)
                logger.log(
                    f"Loading dataset={dataset_key} openml_id={REAL_DATASET_SPECS[dataset_key].openml_id} "
                    f"base_seed={run_seed} dataset_seed={dataset_seed}",
                    step="dataset",
                )
                try:
                    bundle = load_real_dataset(
                        dataset_key,
                        seed=dataset_seed,
                        max_train_size=args.max_train_size,
                        max_val_size=args.max_val_size,
                        max_test_size=args.max_test_size,
                        subsample_threshold=args.subsample_threshold,
                        categorical_encoding=getattr(args, "categorical_encoding", "ordinal"),
                        allow_multiclass_reduction=getattr(args, "allow_multiclass_reduction", True),
                    )
                except Exception as exc:
                    failure = {"dataset": dataset_key, "seed": run_seed, "error": str(exc)}
                    failures.append(failure)
                    logger.log(f"Skipping dataset={dataset_key} seed={run_seed} because: {exc}", step="dataset")
                    continue

                per_seed_meta_dir = meta_dir / f"seed_{run_seed}"
                per_seed_ckpt_dir = ckpt_dir / f"seed_{run_seed}"
                per_seed_meta_dir.mkdir(parents=True, exist_ok=True)
                per_seed_ckpt_dir.mkdir(parents=True, exist_ok=True)
                save_json(bundle.metadata, per_seed_meta_dir / f"{dataset_key}.json")

                logger.log("Fitting raw reference XGBoost", step=f"{dataset_key}/seed_{run_seed}")
                raw_model, raw_summary, raw_curve = _evaluate_standard_method(
                    regime=dataset_key,
                    method="raw_xgb",
                    train_features=bundle.train.features,
                    train_labels=bundle.train.labels,
                    test_features=bundle.test.features,
                    test_labels=bundle.test.labels,
                    n_estimators=args.raw_estimators,
                    max_depth=args.raw_depth,
                    seed=dataset_seed,
                    n_jobs=args.n_jobs,
                    target_auc=None,
                    tree_method=args.tree_method,
                )
                raw_target_auc = float(args.target_auc_fraction) * float(raw_summary["test_auc"])
                raw_val_probs = np.asarray(raw_model.predict_proba(bundle.val.features), dtype=np.float64)[:, 1]
                raw_val_auc = float(roc_auc_score(bundle.val.labels, raw_val_probs))
                checkpoint_target_auc = (
                    float(args.checkpoint_target_fraction) * raw_val_auc
                    if getattr(args, "checkpoint_target_fraction", None) is not None
                    else None
                )
                raw_summary["seed"] = run_seed
                raw_summary["target_auc"] = raw_target_auc
                raw_summary["rounds_to_95pct_raw_auc"] = float("nan")
                raw_summary["target_leaves"] = float("nan")
                raw_summary["reached_target"] = True
                raw_summary["mean_abs_lift_magnitude"] = float("nan")
                raw_curve.insert(0, "seed", run_seed)
                if "raw_xgb" in args.methods:
                    summary_rows.append(raw_summary)
                    tradeoff_rows.append(raw_curve)
                raw_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{dataset_key}_raw_xgb.json"))

                if "budget_xgb" in args.methods:
                    logger.log("Fitting budget XGBoost baseline", step=f"{dataset_key}/seed_{run_seed}")
                    budget_model, budget_summary, budget_curve = _evaluate_standard_method(
                        regime=dataset_key,
                        method="budget_xgb",
                        train_features=bundle.train.features,
                        train_labels=bundle.train.labels,
                        test_features=bundle.test.features,
                        test_labels=bundle.test.labels,
                        n_estimators=args.tree_budget,
                        max_depth=args.tree_depth,
                        seed=dataset_seed + 1,
                        n_jobs=args.n_jobs,
                        target_auc=raw_target_auc,
                        tree_method=args.tree_method,
                    )
                    budget_summary["seed"] = run_seed
                    budget_summary["mean_abs_lift_magnitude"] = float("nan")
                    budget_curve.insert(0, "seed", run_seed)
                    summary_rows.append(budget_summary)
                    tradeoff_rows.append(budget_curve)
                    budget_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{dataset_key}_budget_xgb.json"))

                for method_offset, method in enumerate(("random_rotation", "pca"), start=2):
                    if method not in args.methods:
                        continue
                    logger.log(f"Fitting {method} baseline", step=f"{dataset_key}/seed_{run_seed}")
                    transformed_train, _, transformed_test = _fit_transform_baseline(
                        method,
                        bundle.train.features,
                        bundle.val.features,
                        bundle.test.features,
                        seed=dataset_seed + method_offset,
                    )
                    baseline_model, baseline_summary, baseline_curve = _evaluate_standard_method(
                        regime=dataset_key,
                        method=method,
                        train_features=transformed_train,
                        train_labels=bundle.train.labels,
                        test_features=transformed_test,
                        test_labels=bundle.test.labels,
                        n_estimators=args.tree_budget,
                        max_depth=args.tree_depth,
                        seed=dataset_seed + method_offset,
                        n_jobs=args.n_jobs,
                        target_auc=raw_target_auc,
                        tree_method=args.tree_method,
                    )
                    baseline_summary["seed"] = run_seed
                    baseline_summary["mean_abs_lift_magnitude"] = float("nan")
                    baseline_curve.insert(0, "seed", run_seed)
                    summary_rows.append(baseline_summary)
                    tradeoff_rows.append(baseline_curve)
                    baseline_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{dataset_key}_{method}.json"))

                learned_artifacts = None
                if "learned_transform" in args.methods or "two_view_refine" in args.methods:
                    logger.log("Training learned transform", step=f"{dataset_key}/seed_{run_seed}")
                    learned_artifacts = fit_learned_transform(
                        train_features=bundle.train.features,
                        train_labels=bundle.train.labels,
                        val_features=bundle.val.features,
                        val_labels=bundle.val.labels,
                        test_features=bundle.test.features,
                        input_dim=bundle.input_dim,
                        n_lift=args.n_lift,
                        seed=dataset_seed + 10,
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
                        numeric_indices=bundle.metadata.get("numeric_feature_indices"),
                        atlas_num_experts=getattr(args, "atlas_num_experts", 4),
                        gate_hidden_dim=getattr(args, "gate_hidden_dim", 64),
                        gate_hidden_layers=getattr(args, "gate_hidden_layers", 2),
                        transform_learning_rate=args.transform_learning_rate,
                        surrogate_learning_rate=args.surrogate_learning_rate,
                        surrogate_mode=getattr(args, "surrogate_mode", "probability"),
                        surrogate_hidden_dim=getattr(args, "surrogate_hidden_dim", 128),
                        surrogate_hidden_layers=getattr(args, "surrogate_hidden_layers", 2),
                        margin_rounds=getattr(args, "margin_rounds", None),
                        margin_loss_weights=getattr(args, "margin_loss_weights", None),
                        margin_bce_weight=getattr(args, "margin_bce_weight", 0.2),
                        loss_gate_beta=getattr(args, "loss_gate_beta", 0.05),
                        weight_l2_penalty=args.weight_l2_penalty,
                        lifted_l2_penalty=args.lifted_l2_penalty,
                        lift_diversity_penalty=args.lift_diversity_penalty,
                        orthogonality_penalty=getattr(args, "orthogonality_penalty", 0.0),
                        gate_balance_penalty=getattr(args, "gate_balance_penalty", 0.0),
                        checkpoint_auc_tolerance=args.checkpoint_auc_tolerance,
                        teacher_round_caps=getattr(args, "teacher_round_caps", None),
                        checkpoint_metric=getattr(args, "checkpoint_metric", "val_auc"),
                        checkpoint_curve_max_leaves=getattr(args, "checkpoint_curve_max_leaves", None),
                        checkpoint_target_auc=checkpoint_target_auc,
                        xgb_tree_method=args.tree_method,
                    )
                if learned_artifacts is not None and "learned_transform" in args.methods:
                    learned_summary, learned_curve = summarize_model_performance(
                        learned_artifacts.xgb_model,
                        regime=dataset_key,
                        method="learned_transform",
                        test_features=learned_artifacts.transformed_test,
                        test_labels=bundle.test.labels,
                        feature_dim=learned_artifacts.transformed_test.shape[1],
                        target_auc=raw_target_auc,
                    )
                    lifted = learned_artifacts.transformed_test[:, bundle.input_dim :]
                    mean_abs_channels = np.mean(np.abs(lifted), axis=0)
                    learned_summary["seed"] = run_seed
                    learned_summary["mean_abs_lift_magnitude"] = float(np.mean(mean_abs_channels))
                    if learned_artifacts.loss_gate_lambda is not None:
                        learned_summary["loss_gate_lambda"] = float(learned_artifacts.loss_gate_lambda)
                    if learned_artifacts.gate_statistics is not None:
                        learned_summary["gate_entropy"] = float(learned_artifacts.gate_statistics["gate_entropy"])
                        learned_summary["gate_top1_entropy"] = float(learned_artifacts.gate_statistics["gate_top1_entropy"])
                        learned_summary["gate_mean_max_prob"] = float(learned_artifacts.gate_statistics["gate_mean_max_prob"])
                        for idx, value in enumerate(learned_artifacts.gate_statistics["gate_expert_mass"]):
                            learned_summary[f"gate_expert_mass_{idx}"] = float(value)
                        for idx, value in enumerate(learned_artifacts.gate_statistics["gate_top1_frequency"]):
                            learned_summary[f"gate_top1_freq_{idx}"] = float(value)
                    learned_summary.update(
                        compute_feature_family_gain_shares(
                            learned_artifacts.xgb_model,
                            feature_families={
                                "gain_share_remapped_numeric": list(bundle.metadata.get("numeric_feature_indices", [])),
                                "gain_share_lift": list(range(bundle.input_dim, bundle.input_dim + args.n_lift)),
                                "gain_share_categorical_passthrough": list(bundle.metadata.get("categorical_feature_indices", [])),
                            },
                        )
                    )
                    learned_curve.insert(0, "seed", run_seed)
                    summary_rows.append(learned_summary)
                    tradeoff_rows.append(learned_curve)
                    learned_history = learned_artifacts.history.copy()
                    learned_history.insert(0, "seed", run_seed)
                    learned_history.insert(1, "regime", dataset_key)
                    learned_histories.append(learned_history)
                    for channel_idx, channel_value in enumerate(mean_abs_channels.tolist()):
                        lift_rows.append(
                            {
                                "seed": run_seed,
                                "regime": dataset_key,
                                "channel": channel_idx,
                                "mean_abs_value": float(channel_value),
                            }
                        )

                    torch.save(
                        {
                            "state_dict": learned_artifacts.transform_state_dict,
                            "best_epoch": learned_artifacts.best_epoch,
                            "best_val_auc": learned_artifacts.best_val_auc,
                            "best_val_loss": learned_artifacts.best_val_loss,
                            "best_total_leaves": learned_artifacts.best_total_leaves,
                            "input_dim": bundle.input_dim,
                            "n_lift": args.n_lift,
                            "transform_hidden_dim": getattr(args, "transform_hidden_dim", 64),
                            "transform_hidden_layers": getattr(args, "transform_hidden_layers", 2),
                            "transform_mode": getattr(args, "transform_mode", "append"),
                            "atlas_num_experts": getattr(args, "atlas_num_experts", 4),
                            "gate_hidden_dim": getattr(args, "gate_hidden_dim", 64),
                            "gate_hidden_layers": getattr(args, "gate_hidden_layers", 2),
                            "numeric_indices": bundle.metadata.get("numeric_feature_indices"),
                            "surrogate_mode": getattr(args, "surrogate_mode", "probability"),
                            "surrogate_hidden_dim": getattr(args, "surrogate_hidden_dim", 128),
                            "surrogate_hidden_layers": getattr(args, "surrogate_hidden_layers", 2),
                            "margin_rounds": getattr(args, "margin_rounds", None),
                            "margin_loss_weights": getattr(args, "margin_loss_weights", None),
                            "margin_bce_weight": getattr(args, "margin_bce_weight", 0.2),
                            "teacher_round_caps": getattr(args, "teacher_round_caps", None),
                            "checkpoint_metric": getattr(args, "checkpoint_metric", "val_auc"),
                            "checkpoint_curve_max_leaves": getattr(args, "checkpoint_curve_max_leaves", None),
                            "gate_statistics": learned_artifacts.gate_statistics,
                        },
                        per_seed_ckpt_dir / f"{dataset_key}_transform.pt",
                    )
                    learned_artifacts.xgb_model.get_booster().save_model(str(per_seed_ckpt_dir / f"{dataset_key}_learned_xgb.json"))

                if learned_artifacts is not None and "two_view_refine" in args.methods:
                    logger.log("Fitting two_view_refine baseline", step=f"{dataset_key}/seed_{run_seed}")
                    two_view_artifacts = fit_two_view_refine_ensemble(
                        raw_train_features=bundle.train.features,
                        raw_val_features=bundle.val.features,
                        raw_test_features=bundle.test.features,
                        transformed_train_features=learned_artifacts.transformed_train,
                        transformed_val_features=learned_artifacts.transformed_val,
                        transformed_test_features=learned_artifacts.transformed_test,
                        train_labels=bundle.train.labels,
                        numeric_indices=bundle.metadata.get("numeric_feature_indices"),
                        prefix_rounds=getattr(args, "two_view_prefix_rounds", 8),
                        tree_budget=args.tree_budget,
                        tree_depth=args.tree_depth,
                        seed=dataset_seed + 20,
                        n_jobs=args.n_jobs,
                        tree_method=args.tree_method,
                    )
                    two_view_summary, two_view_curve = summarize_model_performance(
                        two_view_artifacts.model,
                        regime=dataset_key,
                        method="two_view_refine",
                        test_features=two_view_artifacts.test_view2,
                        test_labels=bundle.test.labels,
                        feature_dim=two_view_artifacts.model.feature_dim,
                        target_auc=raw_target_auc,
                    )
                    two_view_summary["seed"] = run_seed
                    two_view_summary["mean_abs_lift_magnitude"] = learned_summary["mean_abs_lift_magnitude"] if "learned_transform" in args.methods else float("nan")
                    two_view_curve.insert(0, "seed", run_seed)
                    summary_rows.append(two_view_summary)
                    tradeoff_rows.append(two_view_curve)
                    two_view_artifacts.model.booster_a.get_booster().save_model(
                        str(per_seed_ckpt_dir / f"{dataset_key}_two_view_refine_stage_a.json")
                    )
                    two_view_artifacts.model.booster_b.get_booster().save_model(
                        str(per_seed_ckpt_dir / f"{dataset_key}_two_view_refine_stage_b.json")
                    )

        summary_df = (
            pd.DataFrame(summary_rows).sort_values(["seed", "regime", "method"]).reset_index(drop=True)
            if summary_rows
            else pd.DataFrame()
        )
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
        lift_df = (
            pd.DataFrame(lift_rows).sort_values(["seed", "regime", "channel"]).reset_index(drop=True)
            if lift_rows
            else pd.DataFrame()
        )

        summary_table = _summary_metric_aggregate(summary_df)
        tradeoff_aggregate = _tradeoff_curve_aggregate(tradeoff_df)
        learned_history_aggregate = _learned_history_aggregate(learned_history_df)
        raw_prefix_by_seed, raw_prefix_aggregate = _compute_raw_target_prefix(summary_df, tradeoff_df)
        lift_summary, lift_channel_summary = _aggregate_lift_activity(lift_df)
        family_share_summary = _aggregate_feature_family_shares(summary_df)
        gate_usage_summary, gate_usage_expert_summary = _aggregate_gate_usage(summary_df)

        if not summary_table.empty and not lift_summary.empty:
            summary_table = summary_table.merge(
                lift_summary.assign(method="learned_transform"),
                on=["regime", "method"],
                how="left",
            )
        if not summary_table.empty and not family_share_summary.empty:
            summary_table = summary_table.merge(
                family_share_summary,
                on=["regime", "method"],
                how="left",
            )
        if not summary_table.empty and not raw_prefix_aggregate.empty:
            summary_table = summary_table.merge(raw_prefix_aggregate, on="regime", how="left")

        rank_table, rank_map = _compute_method_rank_table(summary_table, raw_prefix_aggregate)
        dataset_analysis = _build_dataset_analysis(summary_table, raw_prefix_aggregate, rank_map)

        save_dataframe(summary_df.rename(columns={"regime": "dataset"}), run_dir / "summary_table_by_seed.csv")
        save_dataframe(summary_table.rename(columns={"regime": "dataset"}), run_dir / "summary_table.csv")
        save_dataframe(dataset_analysis.rename(columns={"regime": "dataset"}), run_dir / "aggregate_analysis.csv")
        save_dataframe(tradeoff_df.rename(columns={"regime": "dataset"}), run_dir / "tradeoff_curves.csv")
        save_dataframe(tradeoff_aggregate.rename(columns={"regime": "dataset"}), run_dir / "tradeoff_curves_aggregate.csv")
        save_dataframe(learned_history_df.rename(columns={"regime": "dataset"}), run_dir / "learned_history.csv")
        save_dataframe(learned_history_aggregate.rename(columns={"regime": "dataset"}), run_dir / "learned_history_aggregate.csv")
        save_dataframe(lift_df.rename(columns={"regime": "dataset"}), run_dir / "lift_activity_by_seed.csv")
        save_dataframe(lift_channel_summary.rename(columns={"regime": "dataset"}), run_dir / "lift_activity_aggregate.csv")
        if not gate_usage_summary.empty:
            learned_gate_usage_by_seed = summary_df[
                summary_df["method"] == "learned_transform"
            ].rename(columns={"regime": "dataset"})
            gate_columns = [
                column
                for column in learned_gate_usage_by_seed.columns
                if column in {"seed", "dataset", "gate_entropy", "gate_top1_entropy", "gate_mean_max_prob"}
                or column.startswith("gate_expert_mass_")
                or column.startswith("gate_top1_freq_")
            ]
            save_dataframe(learned_gate_usage_by_seed[gate_columns], run_dir / "gate_usage_by_seed.csv")
            save_dataframe(gate_usage_summary.rename(columns={"regime": "dataset"}), run_dir / "gate_usage_aggregate.csv")
        if not gate_usage_expert_summary.empty:
            save_dataframe(gate_usage_expert_summary.rename(columns={"regime": "dataset"}), run_dir / "gate_usage_expert_aggregate.csv")
        if not family_share_summary.empty:
            learned_family_share_by_seed = summary_df[
                summary_df["method"] == "learned_transform"
            ][
                [
                    "seed",
                    "regime",
                    "gain_share_remapped_numeric",
                    "gain_share_lift",
                    "gain_share_categorical_passthrough",
                ]
            ].rename(columns={"regime": "dataset"})
            save_dataframe(learned_family_share_by_seed, run_dir / "feature_family_gain_share_by_seed.csv")
            save_dataframe(family_share_summary.rename(columns={"regime": "dataset"}), run_dir / "feature_family_gain_share_aggregate.csv")
        if not raw_prefix_by_seed.empty:
            save_dataframe(raw_prefix_by_seed.rename(columns={"regime": "dataset"}), run_dir / "raw_target_prefix_by_seed.csv")
        if not raw_prefix_aggregate.empty:
            save_dataframe(raw_prefix_aggregate.rename(columns={"regime": "dataset"}), run_dir / "raw_target_prefix_aggregate.csv")
        if not rank_table.empty:
            save_dataframe(rank_table.rename(columns={"regime": "dataset"}), run_dir / "target_method_ranks.csv")
        if failures:
            save_json(failures, run_dir / "failed_datasets.json")

        for dataset_key in args.datasets:
            dataset_dir = per_dataset_root / dataset_key
            ensure_dir(dataset_dir)

            dataset_tradeoff = tradeoff_aggregate[tradeoff_aggregate["regime"] == dataset_key]
            if not dataset_tradeoff.empty:
                plot_tradeoff_curves(
                    dataset_tradeoff,
                    dataset_dir / "tradeoff_curve.png",
                    title=f"{REAL_DATASET_TITLES[dataset_key]}: complexity vs accuracy",
                )

            dataset_history = learned_history_aggregate[learned_history_aggregate["regime"] == dataset_key]
            if not dataset_history.empty:
                history_title = f"{REAL_DATASET_TITLES[dataset_key]}: learned-transform learning curve"
                if len(resolved_seeds) > 1:
                    history_title += " (mean across seeds)"
                plot_learned_history(
                    dataset_history,
                    dataset_dir / "learning_curve.png",
                    title=history_title,
                )

            dataset_lift = lift_channel_summary[lift_channel_summary["regime"] == dataset_key]
            if not dataset_lift.empty:
                plot_lift_feature_magnitudes(
                    dataset_lift["mean_abs_value_mean"].to_numpy(dtype=np.float64),
                    dataset_lift["mean_abs_value_std"].fillna(0.0).to_numpy(dtype=np.float64),
                    dataset_dir / "feature_analysis.png",
                    title=f"{REAL_DATASET_TITLES[dataset_key]}: lifted feature magnitudes",
                )

            dataset_metrics = {
                "dataset": dataset_key,
                "dataset_title": REAL_DATASET_TITLES[dataset_key],
                "dataset_group": REAL_DATASET_SPECS[dataset_key].group,
                "summary_by_seed": summary_df[summary_df["regime"] == dataset_key].to_dict(orient="records"),
                "summary_table": summary_table[summary_table["regime"] == dataset_key].to_dict(orient="records"),
                "dataset_analysis": dataset_analysis[dataset_analysis["regime"] == dataset_key].to_dict(orient="records"),
                "raw_target_prefix_by_seed": raw_prefix_by_seed[raw_prefix_by_seed["regime"] == dataset_key].to_dict(orient="records")
                if not raw_prefix_by_seed.empty
                else [],
                "target_ranks": rank_table[rank_table["regime"] == dataset_key].to_dict(orient="records") if not rank_table.empty else [],
                "lift_activity": lift_channel_summary[lift_channel_summary["regime"] == dataset_key].to_dict(orient="records")
                if not lift_channel_summary.empty
                else [],
                "feature_family_gain_share": summary_df[
                    (summary_df["regime"] == dataset_key) & (summary_df["method"] == "learned_transform")
                ][
                    [
                        "seed",
                        "gain_share_remapped_numeric",
                        "gain_share_lift",
                        "gain_share_categorical_passthrough",
                    ]
                ].to_dict(orient="records")
                if "gain_share_remapped_numeric" in summary_df.columns
                else [],
                "gate_usage": summary_df[
                    (summary_df["regime"] == dataset_key) & (summary_df["method"] == "learned_transform")
                ][
                    [
                        column
                        for column in summary_df.columns
                        if column in {"seed", "gate_entropy", "gate_top1_entropy", "gate_mean_max_prob"}
                        or column.startswith("gate_expert_mass_")
                        or column.startswith("gate_top1_freq_")
                    ]
                ].to_dict(orient="records")
                if "gate_entropy" in summary_df.columns
                else [],
                "history": learned_history_df[learned_history_df["regime"] == dataset_key].to_dict(orient="records")
                if not learned_history_df.empty
                else [],
                "failures": [failure for failure in failures if failure["dataset"] == dataset_key],
            }
            save_json(dataset_metrics, dataset_dir / "metrics.json")

        headline = _build_headline_report(
            args=args,
            run_dir=run_dir,
            summary_table=summary_table,
            dataset_analysis=dataset_analysis,
            rank_table=rank_table,
            failures=failures,
        )
        (run_dir / "headline_results.md").write_text(headline, encoding="utf-8")

        logger.log(
            f"Completed real-data run. datasets={args.datasets} seeds={resolved_seeds} "
            f"completed_rows={len(summary_df)} aggregate_rows={len(summary_table)}"
        )
        return {
            "summary_table": summary_table.rename(columns={"regime": "dataset"}),
            "summary_table_by_seed": summary_df.rename(columns={"regime": "dataset"}),
            "aggregate_analysis": dataset_analysis.rename(columns={"regime": "dataset"}),
            "tradeoff_curves": tradeoff_df.rename(columns={"regime": "dataset"}),
            "tradeoff_curves_aggregate": tradeoff_aggregate.rename(columns={"regime": "dataset"}),
            "learned_history": learned_history_df.rename(columns={"regime": "dataset"}),
            "learned_history_aggregate": learned_history_aggregate.rename(columns={"regime": "dataset"}),
            "lift_activity": lift_channel_summary.rename(columns={"regime": "dataset"}),
            "gate_usage": gate_usage_summary.rename(columns={"regime": "dataset"}),
        }
    finally:
        logger.close()


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
