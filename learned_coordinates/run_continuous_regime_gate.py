from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from learned_coordinates.common import default_results_root, ensure_dir, save_dataframe, save_json
from learned_coordinates.data.real_datasets import (
    REAL_DATASET_TITLES,
    make_openml_dataset_spec,
    register_real_dataset_spec,
)
from learned_coordinates.rescore_real_run import run as rescore_real_run
from learned_coordinates.run_real import build_arg_parser as build_real_arg_parser
from learned_coordinates.run_real import run as run_real


CONTINUOUS_COMPLETED_DATASETS = [
    ("magic_telescope", None),
    ("phoneme_spectra", None),
    ("vehicle", None),
    ("openml_44_spambase", make_openml_dataset_spec(openml_id=44, display_name="spambase", key="openml_44_spambase")),
    ("openml_734_ailerons", make_openml_dataset_spec(openml_id=734, display_name="ailerons", key="openml_734_ailerons")),
    ("openml_752_puma32h", make_openml_dataset_spec(openml_id=752, display_name="puma32H", key="openml_752_puma32h")),
    ("openml_761_cpu_act", make_openml_dataset_spec(openml_id=761, display_name="cpu_act", key="openml_761_cpu_act")),
]

REFERENCE_ARMS = {
    "probability": "continuous_benchmark_full/probability",
    "single_scale": "continuous_benchmark_full/single_scale",
}


def _build_run_dir(results_dir: str | None = None) -> Path:
    if results_dir:
        path = Path(results_dir).expanduser().resolve()
    else:
        path = default_results_root() / "continuous_regime_gate"
    ensure_dir(path)
    return path


def _register_completed_datasets() -> list[str]:
    dataset_keys: list[str] = []
    for dataset_key, spec in CONTINUOUS_COMPLETED_DATASETS:
        if spec is not None:
            register_real_dataset_spec(spec, group_title="Continuous Validation")
        dataset_keys.append(dataset_key)
    return dataset_keys


def _build_real_args(*, dataset_keys: list[str], seeds: list[int], results_dir: Path, loss_gate_beta: float) -> argparse.Namespace:
    parser = build_real_arg_parser()
    args = parser.parse_args([])
    args.datasets = dataset_keys
    args.methods = ["raw_xgb", "budget_xgb", "learned_transform"]
    args.seeds = list(seeds)
    args.analysis_seed = int(seeds[0])
    args.results_dir = str(results_dir)
    args.categorical_encoding = "ordinal"
    args.n_lift = 8
    args.transform_mode = "numeric_remap"
    args.transform_hidden_dim = 128
    args.transform_hidden_layers = 3
    args.tree_method = "approx"
    args.n_jobs = 1
    args.weight_l2_penalty = 5e-5
    args.lifted_l2_penalty = 1e-4
    args.lift_diversity_penalty = 0.0
    args.orthogonality_penalty = 1e-2
    args.alt_epochs = 15
    args.alt_patience = 4
    args.surrogate_epochs = 25
    args.transform_epochs_per_alt = 10
    args.checkpoint_metric = "val_prefix_auc_area"
    args.checkpoint_curve_max_leaves = 128
    args.checkpoint_target_fraction = 0.98
    args.surrogate_hidden_dim = 256
    args.surrogate_hidden_layers = 3
    args.surrogate_mode = "blended_prob_margin"
    args.margin_rounds = [50]
    args.margin_loss_weights = [0.50]
    args.margin_bce_weight = 0.20
    args.loss_gate_beta = float(loss_gate_beta)
    return args


def _load_learned_rows(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    aggregate = pd.read_csv(run_dir / "aggregate_analysis.csv")
    target = pd.read_csv(run_dir / "rescore" / "target_sensitivity_aggregate.csv")
    prefix = pd.read_csv(run_dir / "rescore" / "prefix_auc_aggregate.csv")
    history = pd.read_csv(run_dir / "learned_history.csv")
    return aggregate, target, prefix, history


def _build_comparison(base_root: Path, gate_run_dir: Path, dataset_keys: list[str]) -> tuple[pd.DataFrame, str]:
    arm_dirs = {
        "probability": (default_results_root() / REFERENCE_ARMS["probability"]).resolve(),
        "single_scale": (default_results_root() / REFERENCE_ARMS["single_scale"]).resolve(),
        "learned_gate": gate_run_dir.resolve(),
    }
    rows: list[dict[str, Any]] = []
    lambda_rows: list[dict[str, Any]] = []
    for arm_name, run_dir in arm_dirs.items():
        aggregate, target, prefix, history = _load_learned_rows(run_dir)
        learned_aggregate = aggregate.set_index("dataset")
        learned_history = history[history["selected_epoch"] == 1]
        lambda_by_dataset = (
            learned_history.groupby("dataset", as_index=False)["loss_gate_lambda"].mean()
            if "loss_gate_lambda" in learned_history.columns
            else pd.DataFrame(columns=["dataset", "loss_gate_lambda"])
        )
        lambda_lookup = lambda_by_dataset.set_index("dataset")["loss_gate_lambda"].to_dict()
        for dataset_key in dataset_keys:
            if dataset_key not in learned_aggregate.index:
                continue
            aggregate_row = learned_aggregate.loc[dataset_key]
            output_row: dict[str, Any] = {
                "arm": arm_name,
                "dataset": dataset_key,
                "dataset_title": REAL_DATASET_TITLES[dataset_key],
                "learned_auc": float(aggregate_row["learned_test_auc_mean"]),
                "budget_auc": float(aggregate_row["budget_test_auc_mean"]),
                "raw_auc": float(aggregate_row["raw_test_auc_mean"]),
                "budget_target_leaves": float(aggregate_row["budget_target_leaves_mean"]),
                "raw_target_leaves": float(aggregate_row["raw_target_leaves_mean"]),
                "area128": float("nan"),
                "lambda_selected": float(lambda_lookup.get(dataset_key, float("nan"))),
            }
            for fraction in (0.95, 0.98, 0.99):
                target_rows = target[
                    (target["dataset"] == dataset_key)
                    & (target["method"] == "learned_transform")
                    & (target["anchor"] == "raw_xgb")
                    & target["target_fraction"].round(2).eq(fraction)
                ]
                if not target_rows.empty:
                    target_row = target_rows.iloc[0]
                    output_row[f"target_leaves_{int(fraction * 100)}"] = float(target_row["target_leaves_mean"])
                    output_row[f"reach_{int(fraction * 100)}"] = float(target_row["reached_target_rate"])
            area_rows = prefix[
                (prefix["dataset"] == dataset_key)
                & (prefix["method"] == "learned_transform")
                & (prefix["prefix_leaf_budget"] == 128)
            ]
            if not area_rows.empty:
                output_row["auc_at_128"] = float(area_rows.iloc[0]["test_auc_at_budget_mean"])
            rows.append(output_row)
        if not lambda_by_dataset.empty:
            lambda_frame = lambda_by_dataset.rename(columns={"loss_gate_lambda": "lambda_selected"})
            lambda_frame.insert(0, "arm", arm_name)
            lambda_rows.extend(lambda_frame.to_dict(orient="records"))

    comparison_df = pd.DataFrame(rows).sort_values(["dataset", "arm"]).reset_index(drop=True)
    report_lines = ["# Continuous Regime Gate Benchmark", ""]
    for dataset_key in dataset_keys:
        dataset_rows = comparison_df[comparison_df["dataset"] == dataset_key]
        if dataset_rows.empty:
            continue
        report_lines.append(f"## {REAL_DATASET_TITLES[dataset_key]}")
        for row in dataset_rows.itertuples(index=False):
            lambda_text = "" if not pd.notna(getattr(row, "lambda_selected", float("nan"))) else f", lambda={row.lambda_selected:.3f}"
            report_lines.append(
                f"- {row.arm}: auc={row.learned_auc:.4f}, "
                f"95%={getattr(row, 'target_leaves_95', float('nan')):.1f}, "
                f"98%={getattr(row, 'target_leaves_98', float('nan')):.1f}, "
                f"99%={getattr(row, 'target_leaves_99', float('nan')):.1f}, "
                f"auc@128={getattr(row, 'auc_at_128', float('nan')):.4f}{lambda_text}"
            )
        report_lines.append("")
    return comparison_df, "\n".join(report_lines).rstrip() + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the learned regime-gate benchmark on the completed continuous slice.")
    parser.add_argument("--results-dir", type=str, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--loss-gate-beta", type=float, default=0.05)
    return parser


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    result_root = _build_run_dir(args.results_dir)
    dataset_keys = _register_completed_datasets()
    save_json(
        {
            "dataset_keys": dataset_keys,
            "seeds": [int(seed) for seed in args.seeds],
            "loss_gate_beta": float(args.loss_gate_beta),
            "reference_arms": REFERENCE_ARMS,
        },
        result_root / "benchmark_config.json",
    )
    real_args = _build_real_args(
        dataset_keys=dataset_keys,
        seeds=[int(seed) for seed in args.seeds],
        results_dir=result_root,
        loss_gate_beta=float(args.loss_gate_beta),
    )
    outputs = run_real(real_args)
    rescore_real_run(argparse.Namespace(run_dir=str(result_root)))
    comparison_df, report_text = _build_comparison(result_root, result_root, dataset_keys)
    save_dataframe(comparison_df, result_root / "objective_gate_comparison.csv")
    (result_root / "objective_gate_comparison.md").write_text(report_text, encoding="utf-8")
    return {
        "summary_table": outputs["summary_table"],
        "summary_aggregate": outputs["summary_aggregate"],
        "objective_gate_comparison": comparison_df,
    }


def main() -> None:
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
