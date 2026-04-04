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
    load_probability_reference_baselines,
    load_transform_checkpoint,
    remap_only_view,
)
from learned_coordinates.data.real_datasets import (
    REAL_DATASET_SPECS,
    REAL_DATASET_TITLES,
    load_real_dataset,
    make_openml_dataset_spec,
    register_real_dataset_spec,
)
from learned_coordinates.eval.metrics import compute_feature_family_gain_shares, summarize_model_performance
from learned_coordinates.models.staged_branch import fit_staged_dual_branch_ensemble
from learned_coordinates.models.trainer import transform_features
from learned_coordinates.rescore_real_run import run as rescore_real_run
from learned_coordinates.run import _summary_metric_aggregate, _tradeoff_curve_aggregate
from learned_coordinates.run_real import _compute_raw_target_prefix, _dataset_seed
from learned_coordinates.io_utils import resolve_device

CONTINUOUS_DIAGNOSTIC_DATASETS = [
    ("magic_telescope", None),
    ("phoneme_spectra", None),
    ("vehicle", None),
    ("openml_44_spambase", make_openml_dataset_spec(openml_id=44, display_name="spambase", key="openml_44_spambase")),
    ("openml_734_ailerons", make_openml_dataset_spec(openml_id=734, display_name="ailerons", key="openml_734_ailerons")),
    ("openml_752_puma32h", make_openml_dataset_spec(openml_id=752, display_name="puma32H", key="openml_752_puma32h")),
    ("openml_761_cpu_act", make_openml_dataset_spec(openml_id=761, display_name="cpu_act", key="openml_761_cpu_act")),
]

DEFAULT_REFERENCE_ARMS = {
    "probability": "continuous_benchmark_full/probability",
    "single_scale": "continuous_benchmark_full/single_scale",
}

STAGED_VARIANTS = {
    "staged_t8_teacher_remap": {"phase1_rounds": 8, "teacher_view": "remap"},
    "staged_t16_teacher_remap": {"phase1_rounds": 16, "teacher_view": "remap"},
    "staged_t8_teacher_full": {"phase1_rounds": 8, "teacher_view": "full"},
}


def _build_run_dir(results_dir: str | None = None) -> Path:
    if results_dir:
        path = Path(results_dir).expanduser().resolve()
    else:
        path = default_results_root() / f"continuous_staged_dual_branch_{time.strftime('%Y%m%d_%H%M%S')}"
    ensure_dir(path)
    return path


def _register_datasets(requested_dataset_keys: list[str] | None = None) -> list[str]:
    default_spec_lookup = {dataset_key: spec for dataset_key, spec in CONTINUOUS_DIAGNOSTIC_DATASETS}
    if not requested_dataset_keys:
        dataset_keys: list[str] = []
        for dataset_key, spec in CONTINUOUS_DIAGNOSTIC_DATASETS:
            if spec is not None:
                register_real_dataset_spec(spec, group_title="Continuous Validation")
            dataset_keys.append(dataset_key)
        return dataset_keys

    dataset_keys = []
    for dataset_key in requested_dataset_keys:
        if dataset_key in default_spec_lookup:
            spec = default_spec_lookup[dataset_key]
            if spec is not None:
                register_real_dataset_spec(spec, group_title="Continuous Validation")
        elif dataset_key not in REAL_DATASET_SPECS:
            raise ValueError(f"Unknown staged benchmark datasets requested: {dataset_key}")
        dataset_keys.append(dataset_key)
    return dataset_keys


def _resolve_reference_dir(path_or_none: str | None, *, default_subdir: str) -> Path:
    if path_or_none:
        return Path(path_or_none).expanduser().resolve()
    return (default_results_root() / default_subdir).resolve()


def _load_reference_baselines(
    *,
    dataset_keys: list[str],
    seeds: list[int],
    probability_reference_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, int], float]]:
    return load_probability_reference_baselines(
        probability_reference_dir=probability_reference_dir,
        dataset_keys=dataset_keys,
        seeds=seeds,
    )


def _build_variant_comparison(
    run_dir: Path,
    dataset_keys: list[str],
    *,
    probability_reference_dir: Path,
    teacher_reference_dir: Path,
    variant_names: list[str],
) -> tuple[pd.DataFrame, str]:
    arm_dirs = {
        "probability": probability_reference_dir.resolve(),
        "single_scale": teacher_reference_dir.resolve(),
        "staged_dual_branch": run_dir.resolve(),
    }
    rows: list[dict[str, Any]] = []
    for arm_name, arm_dir in arm_dirs.items():
        summary_path = arm_dir / "summary_table.csv"
        target_path = arm_dir / "rescore" / "target_sensitivity_aggregate.csv"
        area_path = arm_dir / "rescore" / "curve_area_aggregate.csv"
        if not (summary_path.exists() and target_path.exists() and area_path.exists()):
            continue
        aggregate = pd.read_csv(summary_path)
        target = pd.read_csv(target_path)
        area = pd.read_csv(area_path)
        if arm_name == "staged_dual_branch":
            method_names = list(variant_names)
        else:
            method_names = ["learned_transform"]
        for dataset_key in dataset_keys:
            for method_name in method_names:
                aggregate_rows = aggregate[(aggregate["dataset"] == dataset_key) & (aggregate["method"] == method_name)]
                if aggregate_rows.empty:
                    continue
                aggregate_row = aggregate_rows.iloc[0]
                row = {
                    "dataset": dataset_key,
                    "dataset_title": REAL_DATASET_TITLES[dataset_key],
                    "arm": method_name if arm_name == "staged_dual_branch" else arm_name,
                    "test_auc_mean": float(aggregate_row["test_auc_mean"]),
                }
                for target_fraction in (0.95, 0.98, 0.99):
                    target_rows = target[
                        (target["dataset"] == dataset_key)
                        & (target["method"] == method_name)
                        & (target["anchor"] == "raw_xgb")
                        & target["target_fraction"].round(2).eq(target_fraction)
                    ]
                    if not target_rows.empty:
                        target_row = target_rows.iloc[0]
                        row[f"target_leaves_{int(target_fraction * 100)}"] = float(target_row["target_leaves_mean"])
                        row[f"reach_{int(target_fraction * 100)}"] = float(target_row["reached_target_rate"])
                area_rows = area[(area["dataset"] == dataset_key) & (area["method"] == method_name)]
                if not area_rows.empty:
                    area_row = area_rows.iloc[0]
                    row["area128"] = float(area_row["mean_auc_over_prefix_leaves_128_mean"])
                    row["area_full"] = float(area_row["mean_auc_over_prefix_leaves_full_mean"])
                rows.append(row)
    comparison_df = pd.DataFrame(rows).sort_values(["dataset", "arm"]).reset_index(drop=True)
    lines = ["# Continuous Staged Dual-Branch Benchmark", ""]
    for dataset_key in dataset_keys:
        subset = comparison_df[comparison_df["dataset"] == dataset_key]
        if subset.empty:
            continue
        lines.append(f"## {REAL_DATASET_TITLES[dataset_key]}")
        for row in subset.itertuples(index=False):
            lines.append(
                f"- {row.arm}: auc={row.test_auc_mean:.4f}, "
                f"95%={getattr(row, 'target_leaves_95', float('nan')):.1f}, "
                f"98%={getattr(row, 'target_leaves_98', float('nan')):.1f}, "
                f"99%={getattr(row, 'target_leaves_99', float('nan')):.1f}, "
                f"clip128={getattr(row, 'area128', float('nan')):.4f}"
            )
        lines.append("")
    return comparison_df, "\n".join(lines).rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run staged dual-branch boosting on the diagnostic continuous subset.")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--datasets", nargs="+", type=str, default=None)
    parser.add_argument("--variants", nargs="+", type=str, default=list(STAGED_VARIANTS), choices=list(STAGED_VARIANTS))
    parser.add_argument("--probability-reference-dir", type=str, default=None)
    parser.add_argument("--teacher-reference-dir", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_CONTINUOUS_SEEDS))
    parser.add_argument("--tree-budget", type=int, default=50)
    parser.add_argument("--tree-depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--tree-method", type=str, default="approx")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--allow-multiclass-reduction", action=argparse.BooleanOptionalAction, default=True)
    return parser


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    run_dir = _build_run_dir(args.results_dir)
    dataset_keys = _register_datasets(getattr(args, "datasets", None))
    resolved_seeds = [int(seed) for seed in args.seeds]
    logger = ScriptLogger("continuous_staged_dual_branch", run_dir)
    ckpt_dir = checkpoints_dir(run_dir)
    meta_dir = metadata_dir(run_dir)
    device_obj = resolve_device(args.device)
    variant_names = list(getattr(args, "variants", list(STAGED_VARIANTS)))

    probability_dir = _resolve_reference_dir(
        getattr(args, "probability_reference_dir", None),
        default_subdir=DEFAULT_REFERENCE_ARMS["probability"],
    )
    single_scale_dir = _resolve_reference_dir(
        getattr(args, "teacher_reference_dir", None),
        default_subdir=DEFAULT_REFERENCE_ARMS["single_scale"],
    )
    baseline_summary, baseline_tradeoff, raw_target_lookup = _load_reference_baselines(
        dataset_keys=dataset_keys,
        seeds=resolved_seeds,
        probability_reference_dir=probability_dir,
    )

    summary_rows: list[dict[str, Any]] = baseline_summary.rename(columns={"dataset": "regime"}).to_dict(orient="records")
    tradeoff_rows: list[pd.DataFrame] = [baseline_tradeoff.rename(columns={"dataset": "regime"})]

    for run_seed in resolved_seeds:
        for dataset_key in dataset_keys:
            dataset_seed = _dataset_seed(run_seed, dataset_key)
            logger.log(
                f"Loading dataset={dataset_key} openml_id={REAL_DATASET_SPECS[dataset_key].openml_id} "
                f"base_seed={run_seed} dataset_seed={dataset_seed}",
                step="dataset",
            )
            bundle = load_real_dataset(
                dataset_key,
                seed=dataset_seed,
                categorical_encoding="ordinal",
                allow_multiclass_reduction=getattr(args, "allow_multiclass_reduction", True),
            )
            per_seed_meta_dir = meta_dir / f"seed_{run_seed}"
            per_seed_ckpt_dir = ckpt_dir / f"seed_{run_seed}"
            per_seed_meta_dir.mkdir(parents=True, exist_ok=True)
            per_seed_ckpt_dir.mkdir(parents=True, exist_ok=True)

            prob_checkpoint = probability_dir / "checkpoints" / f"seed_{run_seed}" / f"{dataset_key}_transform.pt"
            teacher_checkpoint = single_scale_dir / "checkpoints" / f"seed_{run_seed}" / f"{dataset_key}_transform.pt"
            probability_transform, probability_payload = load_transform_checkpoint(prob_checkpoint, device=device_obj)
            teacher_transform, teacher_payload = load_transform_checkpoint(teacher_checkpoint, device=device_obj)

            probability_train = transform_features(probability_transform, bundle.train.features, device=device_obj, batch_size=int(args.batch_size))
            probability_test = transform_features(probability_transform, bundle.test.features, device=device_obj, batch_size=int(args.batch_size))
            teacher_train_full = transform_features(teacher_transform, bundle.train.features, device=device_obj, batch_size=int(args.batch_size))
            teacher_test_full = transform_features(teacher_transform, bundle.test.features, device=device_obj, batch_size=int(args.batch_size))
            teacher_input_dim = int(teacher_payload["input_dim"])
            teacher_train_remap = remap_only_view(teacher_train_full, input_dim=teacher_input_dim)
            teacher_test_remap = remap_only_view(teacher_test_full, input_dim=teacher_input_dim)

            for variant_name in variant_names:
                variant_cfg = STAGED_VARIANTS[variant_name]
                phase1_rounds = int(variant_cfg["phase1_rounds"])
                teacher_view = str(variant_cfg["teacher_view"])
                if teacher_view == "remap":
                    phase2_train = teacher_train_remap
                    phase2_test = teacher_test_remap
                else:
                    phase2_train = teacher_train_full
                    phase2_test = teacher_test_full
                logger.log(
                    f"Fitting {variant_name} phase1={phase1_rounds} teacher_view={teacher_view}",
                    step=f"{dataset_key}/seed_{run_seed}",
                )
                artifacts = fit_staged_dual_branch_ensemble(
                    phase1_train_features=probability_train,
                    phase1_test_features=probability_test,
                    phase2_train_features=phase2_train,
                    phase2_test_features=phase2_test,
                    train_labels=bundle.train.labels,
                    phase1_rounds=phase1_rounds,
                    tree_budget=int(args.tree_budget),
                    tree_depth=int(args.tree_depth),
                    seed=dataset_seed + 41 + phase1_rounds,
                    n_jobs=int(args.n_jobs),
                    learning_rate=float(args.learning_rate),
                    tree_method=str(args.tree_method),
                )
                model_features_test = np.ascontiguousarray(np.concatenate([probability_test, phase2_test], axis=1), dtype=np.float32)
                summary_row, curve_df = summarize_model_performance(
                    artifacts.model,
                    regime=dataset_key,
                    method=variant_name,
                    test_features=model_features_test,
                    test_labels=bundle.test.labels,
                    feature_dim=int(model_features_test.shape[1]),
                    target_auc=raw_target_lookup[(dataset_key, run_seed)],
                )
                summary_row["seed"] = run_seed
                summary_row["phase1_rounds"] = phase1_rounds
                summary_row["teacher_view"] = teacher_view
                summary_row["mean_abs_probability_lift_magnitude"] = float(
                    np.mean(np.abs(probability_test[:, int(probability_payload["input_dim"]):]))
                )
                summary_row["mean_abs_teacher_lift_magnitude"] = float(
                    np.mean(np.abs(teacher_test_full[:, teacher_input_dim:]))
                )
                summary_row.update(
                    compute_feature_family_gain_shares(
                        artifacts.model,
                        feature_families={
                            "gain_share_probability_branch": list(range(probability_train.shape[1])),
                            "gain_share_probability_remapped_numeric": list(range(int(probability_payload["input_dim"]))),
                            "gain_share_probability_lift": list(range(int(probability_payload["input_dim"]), probability_train.shape[1])),
                            "gain_share_teacher_remapped_numeric": list(
                                range(probability_train.shape[1], probability_train.shape[1] + teacher_input_dim)
                            ),
                            "gain_share_teacher_lift": list(
                                range(
                                    probability_train.shape[1] + teacher_input_dim,
                                    probability_train.shape[1] + phase2_train.shape[1],
                                )
                            )
                            if teacher_view == "full"
                            else [],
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
                        "variant": variant_name,
                        "phase1_rounds": phase1_rounds,
                        "phase2_rounds": artifacts.phase2_rounds,
                        "teacher_view": teacher_view,
                        "probability_checkpoint": str(prob_checkpoint),
                        "teacher_checkpoint": str(teacher_checkpoint),
                    },
                    per_seed_meta_dir / f"{dataset_key}_{variant_name}.json",
                )
                artifacts.model.booster_a.get_booster().save_model(
                    str(per_seed_ckpt_dir / f"{dataset_key}_{variant_name}_stage_a.json")
                )
                artifacts.model.booster_b.get_booster().save_model(
                    str(per_seed_ckpt_dir / f"{dataset_key}_{variant_name}_stage_b.json")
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
    comparison_df, comparison_md = _build_variant_comparison(
        run_dir,
        dataset_keys,
        probability_reference_dir=probability_dir,
        teacher_reference_dir=single_scale_dir,
        variant_names=variant_names,
    )
    save_dataframe(comparison_df, run_dir / "staged_dual_branch_comparison.csv")
    (run_dir / "staged_dual_branch_comparison.md").write_text(comparison_md, encoding="utf-8")
    logger.close()
    return {
        "summary_table_by_seed": summary_df.rename(columns={"regime": "dataset"}),
        "summary_table": summary_table.rename(columns={"regime": "dataset"}),
        "staged_dual_branch_comparison": comparison_df,
    }


def main() -> None:
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
