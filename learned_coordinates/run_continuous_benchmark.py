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

from learned_coordinates.common import default_results_root, ensure_dir, save_dataframe, save_json
from learned_coordinates.continuous_recipe import (
    DEFAULT_CONTINUOUS_SEEDS,
    FROZEN_CONTINUOUS_ARM_OVERRIDES,
    build_frozen_continuous_real_args,
    frozen_continuous_recipe_payload,
)
from learned_coordinates.data.real_datasets import (
    REAL_DATASET_SPECS,
    REAL_DATASET_TITLES,
    register_real_dataset_spec,
    select_continuous_validation_specs,
)
from learned_coordinates.rescore_real_run import run as rescore_real_run
from learned_coordinates.run_real import run as run_real

ANCHOR_DATASETS = ("magic_telescope", "phoneme_spectra", "vehicle")
OBJECTIVE_ARMS = dict(FROZEN_CONTINUOUS_ARM_OVERRIDES)


def _build_run_dir(results_dir: str | None = None) -> Path:
    if results_dir:
        path = Path(results_dir).expanduser().resolve()
    else:
        path = default_results_root() / f"continuous_benchmark_{time.strftime('%Y%m%d_%H%M%S')}"
    ensure_dir(path)
    return path


def _build_real_args(
    *,
    dataset_keys: list[str],
    seeds: list[int],
    results_dir: Path,
    arm_name: str,
) -> argparse.Namespace:
    return build_frozen_continuous_real_args(
        dataset_keys=dataset_keys,
        seeds=seeds,
        results_dir=results_dir / arm_name,
        arm_name=arm_name,
        methods=["raw_xgb", "budget_xgb", "learned_transform"],
    )


def _load_arm_summary(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "aggregate_analysis.csv")


def _load_target_aggregate(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "rescore" / "target_sensitivity_aggregate.csv")


def _load_prefix_aggregate(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "rescore" / "prefix_auc_aggregate.csv")


def _load_curve_area(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "rescore" / "curve_area_aggregate.csv")


def _compare_objective_runs(base_dir: Path, dataset_keys: list[str]) -> tuple[pd.DataFrame, str]:
    rows: list[dict[str, Any]] = []
    for arm_name in OBJECTIVE_ARMS:
        run_dir = base_dir / arm_name
        aggregate = _load_arm_summary(run_dir)
        target = _load_target_aggregate(run_dir)
        prefix = _load_prefix_aggregate(run_dir)
        area = _load_curve_area(run_dir)
        for dataset_key in dataset_keys:
            agg_row = aggregate[aggregate["dataset"] == dataset_key].iloc[0]
            area_row = area[(area["dataset"] == dataset_key) & (area["method"] == "learned_transform")].iloc[0]
            row: dict[str, Any] = {
                "objective": arm_name,
                "dataset": dataset_key,
                "dataset_title": REAL_DATASET_TITLES[dataset_key],
                "learned_test_auc_mean": float(agg_row["learned_test_auc_mean"]),
                "budget_test_auc_mean": float(agg_row["budget_test_auc_mean"]),
                "raw_test_auc_mean": float(agg_row["raw_test_auc_mean"]),
                "learned_auc_minus_budget": float(agg_row["learned_auc_minus_budget"]),
                "learned_auc_minus_raw": float(agg_row["learned_auc_minus_raw"]),
                "mean_auc_over_prefix_leaves_full_mean": float(area_row["mean_auc_over_prefix_leaves_full_mean"]),
                "mean_auc_over_prefix_leaves_128_mean": float(area_row["mean_auc_over_prefix_leaves_128_mean"]),
            }
            for frac in (0.95, 0.98, 0.99):
                learned_target = target[
                    (target["dataset"] == dataset_key)
                    & (target["method"] == "learned_transform")
                    & (target["anchor"] == "raw_xgb")
                    & np.isclose(target["target_fraction"], frac)
                ].iloc[0]
                row[f"target_leaves_{int(frac * 100)}"] = float(learned_target["target_leaves_mean"])
                row[f"target_reach_{int(frac * 100)}"] = float(learned_target["reached_target_rate"])
            for leaf_budget in (16, 32, 64, 128):
                learned_prefix = prefix[
                    (prefix["dataset"] == dataset_key)
                    & (prefix["method"] == "learned_transform")
                    & (prefix["prefix_leaf_budget"] == leaf_budget)
                ].iloc[0]
                row[f"auc_at_{leaf_budget}"] = float(learned_prefix["test_auc_at_budget_mean"])
            rows.append(row)

    comparison_df = pd.DataFrame(rows).sort_values(["dataset", "objective"]).reset_index(drop=True)
    lines = ["# Continuous Objective Benchmark", ""]
    for dataset_key in dataset_keys:
        lines.append(f"## {REAL_DATASET_TITLES[dataset_key]}")
        subset = comparison_df[comparison_df["dataset"] == dataset_key]
        for row in subset.itertuples(index=False):
            lines.append(
                f"- {row.objective}: auc={row.learned_test_auc_mean:.4f}, "
                f"95%={row.target_leaves_95:.1f}, 98%={row.target_leaves_98:.1f}, 99%={row.target_leaves_99:.1f}, "
                f"clip128={row.mean_auc_over_prefix_leaves_128_mean:.4f}"
            )
        lines.append("")
    return comparison_df, "\n".join(lines).rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the continuous-regime objective benchmark.")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_CONTINUOUS_SEEDS))
    parser.add_argument("--additional-count", type=int, default=5)
    return parser


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    result_root = _build_run_dir(args.results_dir)
    anchor_ids = {REAL_DATASET_SPECS[key].openml_id for key in ANCHOR_DATASETS}
    selected_specs, selected_df = select_continuous_validation_specs(
        additional_count=int(args.additional_count),
        exclude_dataset_ids=anchor_ids,
    )
    for spec in selected_specs:
        register_real_dataset_spec(spec, group_title="Continuous Validation")
    dataset_keys = list(ANCHOR_DATASETS) + [spec.key for spec in selected_specs]

    save_dataframe(selected_df, result_root / "selected_additional_datasets.csv")
    save_json(
        {
            "anchor_datasets": list(ANCHOR_DATASETS),
            "selected_additional_keys": [spec.key for spec in selected_specs],
            "selected_additional_openml_ids": [spec.openml_id for spec in selected_specs],
            "dataset_order": dataset_keys,
            "seeds": [int(seed) for seed in args.seeds],
            "selection_rules": {
                "binary_only": True,
                "min_instances": 1000,
                "max_instances": 50000,
                "min_features": 5,
                "max_features": 200,
                "min_minority_fraction": 0.15,
                "min_numeric_ratio": 0.95,
            },
            "objective_arms": {arm_name: frozen_continuous_recipe_payload(arm_name) for arm_name in OBJECTIVE_ARMS},
        },
        result_root / "benchmark_config.json",
    )

    arm_outputs: dict[str, dict[str, pd.DataFrame]] = {}
    for arm_name in OBJECTIVE_ARMS:
        arm_args = _build_real_args(
            dataset_keys=dataset_keys,
            seeds=[int(seed) for seed in args.seeds],
            results_dir=result_root,
            arm_name=arm_name,
        )
        arm_outputs[arm_name] = run_real(arm_args)
        rescore_real_run(argparse.Namespace(run_dir=str(result_root / arm_name)))

    comparison_df, report_text = _compare_objective_runs(result_root, dataset_keys)
    save_dataframe(comparison_df, result_root / "objective_comparison.csv")
    (result_root / "objective_comparison.md").write_text(report_text, encoding="utf-8")
    return {
        "selected_additional_datasets": selected_df,
        "objective_comparison": comparison_df,
        **{f"{arm_name}_summary": payload["summary_table"] for arm_name, payload in arm_outputs.items()},
    }


def main() -> None:
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
