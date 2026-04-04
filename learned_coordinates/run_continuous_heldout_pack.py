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

from learned_coordinates.common import (
    ScriptLogger,
    checkpoints_dir,
    default_results_root,
    ensure_dir,
    metadata_dir,
    save_dataframe,
    save_json,
)
from learned_coordinates.continuous_recipe import (
    DEFAULT_CONTINUOUS_SEEDS,
    build_frozen_continuous_real_args,
    frozen_continuous_recipe_payload,
    load_probability_reference_baselines,
    load_transform_checkpoint,
    remap_only_view,
)
from learned_coordinates.data.real_datasets import REAL_DATASET_TITLES, load_real_dataset, make_openml_dataset_spec, register_real_dataset_spec
from learned_coordinates.eval.metrics import compute_feature_family_gain_shares, summarize_model_performance
from learned_coordinates.models.trainer import fit_xgb_classifier, transform_features
from learned_coordinates.rescore_real_run import run as rescore_real_run
from learned_coordinates.run import _summary_metric_aggregate, _tradeoff_curve_aggregate
from learned_coordinates.run_continuous_branch_union import build_arg_parser as build_branch_union_arg_parser
from learned_coordinates.run_continuous_branch_union import run as run_branch_union
from learned_coordinates.run_continuous_staged_dual_branch import build_arg_parser as build_staged_arg_parser
from learned_coordinates.run_continuous_staged_dual_branch import run as run_staged_dual_branch
from learned_coordinates.run_real import _compute_raw_target_prefix, _dataset_seed, run as run_real
from learned_coordinates.io_utils import resolve_device

HELDOUT_FROZEN_DATE = "2026-04-01"
HELDOUT_SELECTION_RULES = {
    "binary_only": True,
    "min_instances": 1000,
    "max_instances": 50000,
    "min_features": 5,
    "max_features": 200,
    "min_minority_fraction": 0.15,
    "min_numeric_ratio": 0.95,
    "exclude_openml_ids": [44, 54, 350, 734, 752, 761, 1120, 1489],
    "exclude_names": ["webdata_wXa"],
    "strict_preprocessing_seed": 42,
    "no_top_two_class_reduction": True,
}
HELDOUT_DATASET_SPECS = [
    make_openml_dataset_spec(openml_id=833, display_name="bank32nh", key="openml_833_bank32nh"),
    make_openml_dataset_spec(openml_id=1053, display_name="jm1", key="openml_1053_jm1"),
    make_openml_dataset_spec(openml_id=1067, display_name="kc1", key="openml_1067_kc1"),
    make_openml_dataset_spec(openml_id=1116, display_name="musk", key="openml_1116_musk"),
]
FINAL_METHOD_ORDER = [
    "raw_xgb",
    "budget_xgb",
    "probability_remap",
    "staged_t8_teacher_remap",
    "single_scale_teacher_remap",
    "branch_union",
]


def _build_run_dir(results_dir: str | None = None) -> Path:
    if results_dir:
        path = Path(results_dir).expanduser().resolve()
    else:
        path = default_results_root() / f"continuous_heldout_pack_{time.strftime('%Y%m%d_%H%M%S')}"
    ensure_dir(path)
    return path


def _register_heldout_datasets() -> list[str]:
    dataset_keys: list[str] = []
    for spec in HELDOUT_DATASET_SPECS:
        register_real_dataset_spec(spec, group_title="Continuous Validation")
        dataset_keys.append(spec.key)
    return dataset_keys


def _method_rows(
    *,
    run_dir: Path,
    source_method: str,
    output_method: str,
    dataset_keys: list[str],
) -> list[dict[str, Any]]:
    summary = pd.read_csv(run_dir / "summary_table.csv")
    target = pd.read_csv(run_dir / "rescore" / "target_sensitivity_aggregate.csv")
    prefix = pd.read_csv(run_dir / "rescore" / "prefix_auc_aggregate.csv")
    area = pd.read_csv(run_dir / "rescore" / "curve_area_aggregate.csv")
    rows: list[dict[str, Any]] = []
    for dataset_key in dataset_keys:
        summary_rows = summary[(summary["dataset"] == dataset_key) & (summary["method"] == source_method)]
        if summary_rows.empty:
            continue
        summary_row = summary_rows.iloc[0]
        row: dict[str, Any] = {
            "dataset": dataset_key,
            "dataset_title": REAL_DATASET_TITLES[dataset_key],
            "method": output_method,
            "final_auc": float(summary_row["test_auc_mean"]),
        }
        for target_fraction in (0.95, 0.98, 0.99):
            target_rows = target[
                (target["dataset"] == dataset_key)
                & (target["method"] == source_method)
                & (target["anchor"] == "raw_xgb")
                & target["target_fraction"].round(2).eq(target_fraction)
            ]
            if not target_rows.empty:
                target_row = target_rows.iloc[0]
                row[f"target_leaves_{int(target_fraction * 100)}"] = float(target_row["target_leaves_mean"])
                row[f"reach_{int(target_fraction * 100)}"] = float(target_row["reached_target_rate"])
        for leaf_budget in (16, 32, 64, 128):
            prefix_rows = prefix[
                (prefix["dataset"] == dataset_key)
                & (prefix["method"] == source_method)
                & (prefix["prefix_leaf_budget"] == leaf_budget)
            ]
            if not prefix_rows.empty:
                row[f"auc_at_{leaf_budget}"] = float(prefix_rows.iloc[0]["test_auc_at_budget_mean"])
        area_rows = area[(area["dataset"] == dataset_key) & (area["method"] == source_method)]
        if not area_rows.empty:
            area_row = area_rows.iloc[0]
            row["clipped_128_area"] = float(area_row["mean_auc_over_prefix_leaves_128_mean"])
            row["full_curve_area"] = float(area_row["mean_auc_over_prefix_leaves_full_mean"])
        rows.append(row)
    return rows


def _build_final_comparison(
    *,
    dataset_keys: list[str],
    probability_dir: Path,
    staged_dir: Path,
    single_scale_teacher_remap_dir: Path,
    branch_union_dir: Path,
) -> tuple[pd.DataFrame, str]:
    rows: list[dict[str, Any]] = []
    rows.extend(_method_rows(run_dir=probability_dir, source_method="raw_xgb", output_method="raw_xgb", dataset_keys=dataset_keys))
    rows.extend(_method_rows(run_dir=probability_dir, source_method="budget_xgb", output_method="budget_xgb", dataset_keys=dataset_keys))
    rows.extend(
        _method_rows(
            run_dir=probability_dir,
            source_method="learned_transform",
            output_method="probability_remap",
            dataset_keys=dataset_keys,
        )
    )
    rows.extend(
        _method_rows(
            run_dir=staged_dir,
            source_method="staged_t8_teacher_remap",
            output_method="staged_t8_teacher_remap",
            dataset_keys=dataset_keys,
        )
    )
    rows.extend(
        _method_rows(
            run_dir=single_scale_teacher_remap_dir,
            source_method="single_scale_teacher_remap",
            output_method="single_scale_teacher_remap",
            dataset_keys=dataset_keys,
        )
    )
    rows.extend(
        _method_rows(
            run_dir=branch_union_dir,
            source_method="branch_union",
            output_method="branch_union",
            dataset_keys=dataset_keys,
        )
    )
    comparison_df = pd.DataFrame(rows)
    comparison_df["dataset_order"] = comparison_df["dataset"].map({key: idx for idx, key in enumerate(dataset_keys)})
    comparison_df["method_order"] = comparison_df["method"].map({name: idx for idx, name in enumerate(FINAL_METHOD_ORDER)})
    comparison_df = comparison_df.sort_values(["dataset_order", "method_order"]).drop(columns=["dataset_order", "method_order"]).reset_index(drop=True)

    lines = ["# Held-Out Continuous Frozen Pack", ""]
    for dataset_key in dataset_keys:
        subset = comparison_df[comparison_df["dataset"] == dataset_key]
        lines.append(f"## {REAL_DATASET_TITLES[dataset_key]}")
        for method_name in FINAL_METHOD_ORDER:
            method_rows = subset[subset["method"] == method_name]
            if method_rows.empty:
                continue
            row = method_rows.iloc[0]
            lines.append(
                f"- {method_name}: auc={row['final_auc']:.4f}, "
                f"95%={row.get('target_leaves_95', float('nan')):.1f}, "
                f"98%={row.get('target_leaves_98', float('nan')):.1f}, "
                f"99%={row.get('target_leaves_99', float('nan')):.1f}, "
                f"clip128={row.get('clipped_128_area', float('nan')):.4f}"
            )
        lines.append("")
    return comparison_df, "\n".join(lines).rstrip() + "\n"


def _decision_summary(comparison_df: pd.DataFrame, dataset_keys: list[str]) -> tuple[dict[str, Any], str]:
    comparison_index = comparison_df.set_index(["dataset", "method"])
    dataset_rows: list[dict[str, Any]] = []
    for dataset_key in dataset_keys:
        probability = comparison_index.loc[(dataset_key, "probability_remap")]
        staged = comparison_index.loc[(dataset_key, "staged_t8_teacher_remap")]
        clip_delta = float(staged["clipped_128_area"] - probability["clipped_128_area"])
        auc_delta = float(staged["final_auc"] - probability["final_auc"])
        probability_target_98 = float(probability["target_leaves_98"])
        staged_target_98 = float(staged["target_leaves_98"])
        clip_win = bool(np.isfinite(clip_delta) and clip_delta >= -1e-12)
        target_win = bool(
            np.isfinite(staged_target_98)
            and np.isfinite(probability_target_98)
            and staged_target_98 <= probability_target_98 + 1e-12
        )
        catastrophic_auc = bool(np.isfinite(auc_delta) and auc_delta < -0.01)
        catastrophic_target = bool(
            (not np.isfinite(staged_target_98) and np.isfinite(probability_target_98))
            or (
                np.isfinite(staged_target_98)
                and np.isfinite(probability_target_98)
                and staged_target_98 > 2.0 * probability_target_98 + 1e-12
            )
        )
        catastrophic = catastrophic_auc or catastrophic_target
        dataset_rows.append(
            {
                "dataset": dataset_key,
                "dataset_title": REAL_DATASET_TITLES[dataset_key],
                "clip128_delta": clip_delta,
                "target98_delta": staged_target_98 - probability_target_98,
                "final_auc_delta": auc_delta,
                "clip128_match_or_better": clip_win,
                "target98_match_or_better": target_win,
                "catastrophic_auc_regression": catastrophic_auc,
                "catastrophic_target_regression": catastrophic_target,
                "catastrophic_regression": catastrophic,
            }
        )

    clip_wins = int(sum(int(row["clip128_match_or_better"]) for row in dataset_rows))
    target_wins = int(sum(int(row["target98_match_or_better"]) for row in dataset_rows))
    catastrophic = any(bool(row["catastrophic_regression"]) for row in dataset_rows)
    default_pass = bool(clip_wins >= 3 and target_wins >= 3 and not catastrophic)
    payload = {
        "default_pass": default_pass,
        "clip128_match_or_better_count": clip_wins,
        "target98_match_or_better_count": target_wins,
        "catastrophic_regression": catastrophic,
        "datasets": dataset_rows,
        "criteria": {
            "clip128_match_or_better_min": 3,
            "target98_match_or_better_min": 3,
            "catastrophic_final_auc_delta_lt": -0.01,
            "catastrophic_target98_ratio_gt": 2.0,
        },
    }
    lines = ["# Held-Out Default Decision", ""]
    lines.append(f"- Default pass: {default_pass}")
    lines.append(f"- clip128 wins: {clip_wins}/4")
    lines.append(f"- 98% target-leaf wins: {target_wins}/4")
    lines.append(f"- catastrophic regression: {catastrophic}")
    lines.append("")
    for row in dataset_rows:
        lines.append(
            f"- {row['dataset_title']}: "
            f"clip128_delta={row['clip128_delta']:.4f}, "
            f"target98_delta={row['target98_delta']:.1f}, "
            f"final_auc_delta={row['final_auc_delta']:.4f}, "
            f"catastrophic={row['catastrophic_regression']}"
        )
    return payload, "\n".join(lines) + "\n"


def _run_single_scale_teacher_remap(
    *,
    run_dir: Path,
    dataset_keys: list[str],
    seeds: list[int],
    probability_reference_dir: Path,
    teacher_reference_dir: Path,
    tree_budget: int,
    tree_depth: int,
    learning_rate: float,
    tree_method: str,
    n_jobs: int,
    batch_size: int,
    device: str,
    allow_multiclass_reduction: bool,
) -> dict[str, pd.DataFrame]:
    ensure_dir(run_dir)
    logger = ScriptLogger("continuous_single_scale_teacher_remap", run_dir)
    ckpt_dir = checkpoints_dir(run_dir)
    meta_dir = metadata_dir(run_dir)
    device_obj = resolve_device(device)
    baseline_summary, baseline_tradeoff, raw_target_lookup = load_probability_reference_baselines(
        probability_reference_dir=probability_reference_dir,
        dataset_keys=dataset_keys,
        seeds=seeds,
    )

    summary_rows: list[dict[str, Any]] = baseline_summary.rename(columns={"dataset": "regime"}).to_dict(orient="records")
    tradeoff_rows: list[pd.DataFrame] = [baseline_tradeoff.rename(columns={"dataset": "regime"})]

    try:
        for run_seed in seeds:
            for dataset_key in dataset_keys:
                dataset_seed = _dataset_seed(run_seed, dataset_key)
                bundle = load_real_dataset(
                    dataset_key,
                    seed=dataset_seed,
                    categorical_encoding="ordinal",
                    allow_multiclass_reduction=allow_multiclass_reduction,
                )
                per_seed_meta_dir = meta_dir / f"seed_{run_seed}"
                per_seed_ckpt_dir = ckpt_dir / f"seed_{run_seed}"
                per_seed_meta_dir.mkdir(parents=True, exist_ok=True)
                per_seed_ckpt_dir.mkdir(parents=True, exist_ok=True)

                teacher_checkpoint = teacher_reference_dir / "checkpoints" / f"seed_{run_seed}" / f"{dataset_key}_transform.pt"
                teacher_transform, teacher_payload = load_transform_checkpoint(teacher_checkpoint, device=device_obj)
                teacher_train_full = transform_features(
                    teacher_transform,
                    bundle.train.features,
                    device=device_obj,
                    batch_size=int(batch_size),
                )
                teacher_test_full = transform_features(
                    teacher_transform,
                    bundle.test.features,
                    device=device_obj,
                    batch_size=int(batch_size),
                )
                teacher_input_dim = int(teacher_payload["input_dim"])
                teacher_train_remap = remap_only_view(teacher_train_full, input_dim=teacher_input_dim)
                teacher_test_remap = remap_only_view(teacher_test_full, input_dim=teacher_input_dim)

                model = fit_xgb_classifier(
                    teacher_train_remap,
                    bundle.train.labels,
                    n_estimators=int(tree_budget),
                    max_depth=int(tree_depth),
                    seed=dataset_seed + 51,
                    n_jobs=int(n_jobs),
                    learning_rate=float(learning_rate),
                    tree_method=str(tree_method),
                )
                summary_row, curve_df = summarize_model_performance(
                    model,
                    regime=dataset_key,
                    method="single_scale_teacher_remap",
                    test_features=teacher_test_remap,
                    test_labels=bundle.test.labels,
                    feature_dim=int(teacher_input_dim),
                    target_auc=raw_target_lookup[(dataset_key, run_seed)],
                )
                summary_row["seed"] = run_seed
                summary_row["mean_abs_lift_magnitude"] = float("nan")
                summary_row["mean_abs_teacher_excluded_lift_magnitude"] = float(
                    np.mean(np.abs(teacher_test_full[:, teacher_input_dim:]))
                )
                summary_row.update(
                    compute_feature_family_gain_shares(
                        model,
                        feature_families={
                            "gain_share_teacher_remapped_numeric": list(range(teacher_input_dim)),
                            "gain_share_teacher_lift": [],
                        },
                    )
                )
                summary_rows.append(summary_row)
                curve_df.insert(0, "seed", run_seed)
                tradeoff_rows.append(curve_df)

                save_json(
                    {
                        "dataset": dataset_key,
                        "seed": run_seed,
                        "dataset_seed": dataset_seed,
                        "teacher_checkpoint": str(teacher_checkpoint),
                        "teacher_input_dim": teacher_input_dim,
                        "teacher_total_dim": int(teacher_train_full.shape[1]),
                        "remap_feature_dim": int(teacher_train_remap.shape[1]),
                    },
                    per_seed_meta_dir / f"{dataset_key}_single_scale_teacher_remap.json",
                )
                model.get_booster().save_model(
                    str(per_seed_ckpt_dir / f"{dataset_key}_single_scale_teacher_remap_xgb.json")
                )

        summary_df = pd.DataFrame(summary_rows).sort_values(["seed", "regime", "method"]).reset_index(drop=True)
        tradeoff_df = pd.concat(tradeoff_rows, ignore_index=True).sort_values(
            ["seed", "regime", "method", "boosting_round"]
        ).reset_index(drop=True)
        summary_table = _summary_metric_aggregate(summary_df)
        tradeoff_aggregate = _tradeoff_curve_aggregate(tradeoff_df)
        raw_prefix_by_seed, raw_prefix_aggregate = _compute_raw_target_prefix(summary_df, tradeoff_df)

        save_dataframe(summary_df.rename(columns={"regime": "dataset"}), run_dir / "summary_table_by_seed.csv")
        save_dataframe(summary_table.rename(columns={"regime": "dataset"}), run_dir / "summary_table.csv")
        save_dataframe(summary_table.rename(columns={"regime": "dataset"}), run_dir / "aggregate_analysis.csv")
        save_dataframe(tradeoff_df.rename(columns={"regime": "dataset"}), run_dir / "tradeoff_curves.csv")
        save_dataframe(tradeoff_aggregate.rename(columns={"regime": "dataset"}), run_dir / "tradeoff_curves_aggregate.csv")
        if not raw_prefix_by_seed.empty:
            save_dataframe(raw_prefix_by_seed.rename(columns={"regime": "dataset"}), run_dir / "raw_target_prefix_by_seed.csv")
        if not raw_prefix_aggregate.empty:
            save_dataframe(raw_prefix_aggregate.rename(columns={"regime": "dataset"}), run_dir / "raw_target_prefix_aggregate.csv")

        rescore_real_run(argparse.Namespace(run_dir=str(run_dir)))
        return {
            "summary_table_by_seed": summary_df.rename(columns={"regime": "dataset"}),
            "summary_table": summary_table.rename(columns={"regime": "dataset"}),
        }
    finally:
        logger.close()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen held-out continuous validation pack.")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_CONTINUOUS_SEEDS))
    parser.add_argument("--tree-budget", type=int, default=50)
    parser.add_argument("--tree-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--tree-method", type=str, default="approx")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cpu")
    return parser


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    run_dir = _build_run_dir(args.results_dir)
    dataset_keys = _register_heldout_datasets()
    seeds = [int(seed) for seed in args.seeds]
    logger = ScriptLogger("continuous_heldout_pack", run_dir)
    try:
        save_json(
            {
                "frozen_on": HELDOUT_FROZEN_DATE,
                "dataset_manifest": [
                    {"key": spec.key, "openml_id": spec.openml_id, "display_name": spec.display_name}
                    for spec in HELDOUT_DATASET_SPECS
                ],
                "selection_rules": HELDOUT_SELECTION_RULES,
                "seeds": seeds,
                "recipe": {
                    "probability_remap": frozen_continuous_recipe_payload("probability"),
                    "teacher_source_single_scale": frozen_continuous_recipe_payload("single_scale"),
                    "staged_t8_teacher_remap": {"phase1_rounds": 8, "teacher_view": "remap"},
                    "single_scale_teacher_remap": {"view": "remap_only"},
                    "branch_union": {"view": "full_probability_plus_full_teacher"},
                },
            },
            run_dir / "benchmark_config.json",
        )

        probability_dir = run_dir / "probability_remap"
        teacher_source_dir = run_dir / "teacher_source_single_scale"
        staged_dir = run_dir / "staged_t8_teacher_remap"
        single_scale_teacher_remap_dir = run_dir / "single_scale_teacher_remap"
        branch_union_dir = run_dir / "branch_union"

        logger.log("Running frozen probability arm on held-out datasets")
        probability_args = build_frozen_continuous_real_args(
            dataset_keys=dataset_keys,
            seeds=seeds,
            results_dir=probability_dir,
            arm_name="probability",
            methods=["raw_xgb", "budget_xgb", "learned_transform"],
            allow_multiclass_reduction=False,
        )
        probability_outputs = run_real(probability_args)
        rescore_real_run(argparse.Namespace(run_dir=str(probability_dir)))

        logger.log("Running frozen teacher-source arm for checkpoint generation")
        teacher_args = build_frozen_continuous_real_args(
            dataset_keys=dataset_keys,
            seeds=seeds,
            results_dir=teacher_source_dir,
            arm_name="single_scale",
            methods=["learned_transform"],
            allow_multiclass_reduction=False,
        )
        run_real(teacher_args)

        logger.log("Running staged T8 teacher-remap benchmark")
        staged_args = build_staged_arg_parser().parse_args([])
        staged_args.results_dir = str(staged_dir)
        staged_args.datasets = list(dataset_keys)
        staged_args.variants = ["staged_t8_teacher_remap"]
        staged_args.probability_reference_dir = str(probability_dir)
        staged_args.teacher_reference_dir = str(teacher_source_dir)
        staged_args.seeds = list(seeds)
        staged_args.tree_budget = int(args.tree_budget)
        staged_args.tree_depth = int(args.tree_depth)
        staged_args.learning_rate = float(args.learning_rate)
        staged_args.tree_method = str(args.tree_method)
        staged_args.n_jobs = int(args.n_jobs)
        staged_args.batch_size = int(args.batch_size)
        staged_args.device = str(args.device)
        staged_args.allow_multiclass_reduction = False
        run_staged_dual_branch(staged_args)

        logger.log("Running remap-only teacher baseline")
        single_scale_outputs = _run_single_scale_teacher_remap(
            run_dir=single_scale_teacher_remap_dir,
            dataset_keys=dataset_keys,
            seeds=seeds,
            probability_reference_dir=probability_dir,
            teacher_reference_dir=teacher_source_dir,
            tree_budget=int(args.tree_budget),
            tree_depth=int(args.tree_depth),
            learning_rate=float(args.learning_rate),
            tree_method=str(args.tree_method),
            n_jobs=int(args.n_jobs),
            batch_size=int(args.batch_size),
            device=str(args.device),
            allow_multiclass_reduction=False,
        )

        logger.log("Running branch-union benchmark")
        branch_union_args = build_branch_union_arg_parser().parse_args([])
        branch_union_args.results_dir = str(branch_union_dir)
        branch_union_args.datasets = list(dataset_keys)
        branch_union_args.probability_reference_dir = str(probability_dir)
        branch_union_args.teacher_reference_dir = str(teacher_source_dir)
        branch_union_args.seeds = list(seeds)
        branch_union_args.tree_budget = int(args.tree_budget)
        branch_union_args.tree_depth = int(args.tree_depth)
        branch_union_args.learning_rate = float(args.learning_rate)
        branch_union_args.tree_method = str(args.tree_method)
        branch_union_args.n_jobs = int(args.n_jobs)
        branch_union_args.batch_size = int(args.batch_size)
        branch_union_args.device = str(args.device)
        branch_union_args.allow_multiclass_reduction = False
        branch_union_outputs = run_branch_union(branch_union_args)

        comparison_df, comparison_md = _build_final_comparison(
            dataset_keys=dataset_keys,
            probability_dir=probability_dir,
            staged_dir=staged_dir,
            single_scale_teacher_remap_dir=single_scale_teacher_remap_dir,
            branch_union_dir=branch_union_dir,
        )
        save_dataframe(comparison_df, run_dir / "heldout_comparison.csv")
        (run_dir / "heldout_comparison.md").write_text(comparison_md, encoding="utf-8")

        decision_payload, decision_md = _decision_summary(comparison_df, dataset_keys)
        save_json(decision_payload, run_dir / "heldout_default_decision.json")
        (run_dir / "heldout_default_decision.md").write_text(decision_md, encoding="utf-8")
        return {
            "probability_summary": probability_outputs["summary_table"],
            "single_scale_teacher_remap_summary": single_scale_outputs["summary_table"],
            "branch_union_summary": branch_union_outputs["summary_table"],
            "heldout_comparison": comparison_df,
        }
    finally:
        logger.close()


def main() -> None:
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
