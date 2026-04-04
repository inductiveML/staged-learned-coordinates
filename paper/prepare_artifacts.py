from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import math
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "paper"
GENERATED_DIR = PAPER_DIR / "generated"
TABLES_DIR = GENERATED_DIR / "tables"
FIGURES_DIR = GENERATED_DIR / "figures"

SYNTHETIC_REQUIRED = (
    "summary_metrics_aggregate.csv",
    "tradeoff_curves_aggregate.csv",
)
BENCHMARK_ARM_REQUIRED = (
    "summary_table.csv",
    "tradeoff_curves_aggregate.csv",
    "rescore/target_sensitivity_aggregate.csv",
    "rescore/curve_area_aggregate.csv",
)
STAGED_REQUIRED = (
    "summary_table.csv",
    "tradeoff_curves_aggregate.csv",
    "staged_dual_branch_comparison.csv",
    "rescore/target_sensitivity_aggregate.csv",
    "rescore/curve_area_aggregate.csv",
)
BRANCH_UNION_REQUIRED = (
    "aggregate_analysis.csv",
    "feature_family_gain_share_aggregate.csv",
    "objective_branch_union_comparison.csv",
    "rescore/target_sensitivity_aggregate.csv",
    "rescore/curve_area_aggregate.csv",
)
SCALAR_GATE_REQUIRED = (
    "aggregate_analysis.csv",
    "rescore/target_sensitivity_aggregate.csv",
)
REAL_RUN_REQUIRED = (
    "summary_table.csv",
    "run_config.json",
    "rescore/target_sensitivity_aggregate.csv",
    "rescore/curve_area_aggregate.csv",
)
HELDOUT_REQUIRED = (
    "heldout_comparison.csv",
    "heldout_default_decision.json",
)
HELDOUT_DATASET_ORDER = [
    "openml_833_bank32nh",
    "openml_1053_jm1",
    "openml_1067_kc1",
    "openml_1116_musk",
]
HELDOUT_METHOD_ORDER = [
    "raw_xgb",
    "budget_xgb",
    "probability_remap",
    "staged_t8_teacher_remap",
    "single_scale_teacher_remap",
    "branch_union",
]


@dataclass(frozen=True)
class ArtifactInputs:
    synthetic_dir: Path
    probability_dir: Path
    single_scale_dir: Path
    staged_full_dir: Path
    staged_tail_dir: Path
    branch_union_dir: Path
    scalar_gate_dir: Path
    mixed_numeric_dir: Path
    mixed_atlas_dir: Path
    heldout_dir: Path | None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Regenerate paper tables and figures from local experiment runs.")
    parser.add_argument("--results-root", type=str, default=str(RESULTS_DIR))
    parser.add_argument("--synthetic-dir", type=str, default=None)
    parser.add_argument("--continuous-benchmark-dir", type=str, default=None)
    parser.add_argument("--probability-dir", type=str, default=None)
    parser.add_argument("--single-scale-dir", type=str, default=None)
    parser.add_argument("--staged-full-dir", type=str, default=None)
    parser.add_argument("--staged-tail-dir", type=str, default=None)
    parser.add_argument("--branch-union-dir", type=str, default=None)
    parser.add_argument("--scalar-gate-dir", type=str, default=None)
    parser.add_argument("--mixed-numeric-dir", type=str, default=None)
    parser.add_argument("--mixed-atlas-dir", type=str, default=None)
    parser.add_argument("--heldout-dir", type=str, default=None)
    return parser


def _resolved_path(path_or_none: str | None) -> Path | None:
    if not path_or_none:
        return None
    return Path(path_or_none).expanduser().resolve()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _display_run_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(RESULTS_DIR.resolve()))
    except ValueError:
        return _display_path(path)


def _result_dirs(results_root: Path) -> list[Path]:
    if not results_root.exists():
        return []
    return sorted((path for path in results_root.iterdir() if path.is_dir()), key=lambda path: path.name)


def _has_required_files(run_dir: Path, relative_paths: Sequence[str]) -> bool:
    return all((run_dir / relative_path).exists() for relative_path in relative_paths)


def _require_files(run_dir: Path, relative_paths: Sequence[str], *, label: str) -> Path:
    missing = [relative_path for relative_path in relative_paths if not (run_dir / relative_path).exists()]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(f"{label} is missing required files under {_display_path(run_dir)}: {missing_text}")
    return run_dir


def _pick_best_candidate(
    candidates: Sequence[Path],
    *,
    label: str,
    prefer_tokens: Sequence[str] = (),
    avoid_tokens: Sequence[str] = (),
) -> Path:
    filtered = list(candidates)
    if avoid_tokens:
        without_avoid = [path for path in filtered if all(token not in path.name for token in avoid_tokens)]
        if without_avoid:
            filtered = without_avoid
    if not filtered:
        raise FileNotFoundError(f"Could not resolve {label}. Pass an explicit directory override to paper/prepare_artifacts.py.")

    def sort_key(path: Path) -> tuple[int, float, str]:
        name = path.name
        preferred = sum(token in name for token in prefer_tokens)
        return (preferred, path.stat().st_mtime, name)

    return max(filtered, key=sort_key)


def _discover_synthetic_dir(results_root: Path) -> Path:
    candidates = [
        path
        for path in _result_dirs(results_root)
        if path.name.startswith("learned_coordinates_seed") and _has_required_files(path, SYNTHETIC_REQUIRED)
    ]
    return _pick_best_candidate(candidates, label="synthetic run")


def _discover_continuous_benchmark_root(results_root: Path) -> Path:
    candidates = []
    for path in _result_dirs(results_root):
        if not path.name.startswith("continuous_benchmark"):
            continue
        if _has_required_files(path / "probability", BENCHMARK_ARM_REQUIRED) and _has_required_files(path / "single_scale", BENCHMARK_ARM_REQUIRED):
            candidates.append(path)
    return _pick_best_candidate(candidates, label="continuous benchmark run", prefer_tokens=("full",))


def _discover_named_run(
    results_root: Path,
    *,
    prefix: str,
    required_files: Sequence[str],
    label: str,
    prefer_tokens: Sequence[str] = (),
    avoid_tokens: Sequence[str] = (),
) -> Path:
    candidates = [
        path
        for path in _result_dirs(results_root)
        if path.name.startswith(prefix) and _has_required_files(path, required_files)
    ]
    return _pick_best_candidate(candidates, label=label, prefer_tokens=prefer_tokens, avoid_tokens=avoid_tokens)


def _discover_optional_named_run(
    results_root: Path,
    *,
    prefix: str,
    required_files: Sequence[str],
    prefer_tokens: Sequence[str] = (),
    avoid_tokens: Sequence[str] = (),
) -> Path | None:
    candidates = [
        path
        for path in _result_dirs(results_root)
        if path.name.startswith(prefix) and _has_required_files(path, required_files)
    ]
    if not candidates:
        return None
    return _pick_best_candidate(candidates, label=prefix, prefer_tokens=prefer_tokens, avoid_tokens=avoid_tokens)


def _load_run_config(run_dir: Path) -> dict[str, Any]:
    config_path = run_dir / "run_config.json"
    if not config_path.exists():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def _discover_real_run_by_config(
    results_root: Path,
    *,
    label: str,
    transform_mode: str,
    required_datasets: Sequence[str],
    exact_dataset_match: bool,
) -> Path:
    required_dataset_set = set(required_datasets)
    candidates: list[Path] = []
    for path in _result_dirs(results_root):
        if not path.name.startswith("real_datasets_") or not _has_required_files(path, REAL_RUN_REQUIRED):
            continue
        config = _load_run_config(path)
        if config.get("transform_mode") != transform_mode:
            continue
        if config.get("categorical_encoding") != "one_hot":
            continue
        dataset_values = config.get("datasets", [])
        if not isinstance(dataset_values, list):
            continue
        dataset_set = {str(dataset) for dataset in dataset_values}
        if exact_dataset_match:
            if dataset_set != required_dataset_set:
                continue
        elif not required_dataset_set.issubset(dataset_set):
            continue
        candidates.append(path)
    return _pick_best_candidate(candidates, label=label)


def resolve_artifact_inputs(args: argparse.Namespace) -> ArtifactInputs:
    results_root = Path(args.results_root).expanduser().resolve()
    synthetic_dir = _resolved_path(args.synthetic_dir) or _discover_synthetic_dir(results_root)

    benchmark_root = _resolved_path(args.continuous_benchmark_dir)
    if benchmark_root is None and (args.probability_dir is None or args.single_scale_dir is None):
        benchmark_root = _discover_continuous_benchmark_root(results_root)
    probability_dir = _resolved_path(args.probability_dir) or (benchmark_root / "probability")
    single_scale_dir = _resolved_path(args.single_scale_dir) or (benchmark_root / "single_scale")

    staged_full_dir = _resolved_path(args.staged_full_dir) or _discover_named_run(
        results_root,
        prefix="continuous_staged_dual_branch_",
        required_files=STAGED_REQUIRED,
        label="staged full run",
        prefer_tokens=("full",),
        avoid_tokens=("tail",),
    )
    staged_tail_dir = _resolved_path(args.staged_tail_dir) or _discover_named_run(
        results_root,
        prefix="continuous_staged_dual_branch_",
        required_files=STAGED_REQUIRED,
        label="staged tail run",
        prefer_tokens=("tail",),
    )
    branch_union_dir = _resolved_path(args.branch_union_dir) or _discover_named_run(
        results_root,
        prefix="continuous_branch_union_",
        required_files=BRANCH_UNION_REQUIRED,
        label="branch union run",
        prefer_tokens=("full",),
    )
    scalar_gate_dir = _resolved_path(args.scalar_gate_dir) or _discover_named_run(
        results_root,
        prefix="continuous_regime_gate_",
        required_files=SCALAR_GATE_REQUIRED,
        label="scalar gate run",
        prefer_tokens=("full",),
    )
    mixed_numeric_dir = _resolved_path(args.mixed_numeric_dir) or _discover_real_run_by_config(
        results_root,
        label="mixed numeric-remap run",
        transform_mode="numeric_remap",
        required_datasets=("adult", "credit_g"),
        exact_dataset_match=True,
    )
    mixed_atlas_dir = _resolved_path(args.mixed_atlas_dir) or _discover_real_run_by_config(
        results_root,
        label="mixed atlas-remap run",
        transform_mode="atlas_numeric_remap",
        required_datasets=("adult", "credit_g"),
        exact_dataset_match=False,
    )
    heldout_dir = _resolved_path(args.heldout_dir) or _discover_optional_named_run(
        results_root,
        prefix="continuous_heldout_pack_",
        required_files=HELDOUT_REQUIRED,
    )

    return ArtifactInputs(
        synthetic_dir=_require_files(synthetic_dir, SYNTHETIC_REQUIRED, label="Synthetic run"),
        probability_dir=_require_files(probability_dir, BENCHMARK_ARM_REQUIRED, label="Probability benchmark arm"),
        single_scale_dir=_require_files(single_scale_dir, BENCHMARK_ARM_REQUIRED, label="Single-scale benchmark arm"),
        staged_full_dir=_require_files(staged_full_dir, STAGED_REQUIRED, label="Staged full run"),
        staged_tail_dir=_require_files(staged_tail_dir, STAGED_REQUIRED, label="Staged tail run"),
        branch_union_dir=_require_files(branch_union_dir, BRANCH_UNION_REQUIRED, label="Branch-union run"),
        scalar_gate_dir=_require_files(scalar_gate_dir, SCALAR_GATE_REQUIRED, label="Scalar-gate run"),
        mixed_numeric_dir=_require_files(mixed_numeric_dir, REAL_RUN_REQUIRED, label="Mixed numeric-remap run"),
        mixed_atlas_dir=_require_files(mixed_atlas_dir, REAL_RUN_REQUIRED, label="Mixed atlas-remap run"),
        heldout_dir=_require_files(heldout_dir, HELDOUT_REQUIRED, label="Held-out run") if heldout_dir is not None else None,
    )

PRETTY_DATASET = {
    "magic_telescope": "MagicTelescope",
    "phoneme_spectra": "PhonemeSpectra",
    "vehicle": "vehicle",
    "openml_44_spambase": "spambase",
    "openml_734_ailerons": "ailerons",
    "openml_752_puma32h": "puma32H",
    "openml_761_cpu_act": "cpu_act",
    "adult": "adult",
    "credit_g": "credit-g",
    "openml_833_bank32nh": "bank32nh",
    "openml_1053_jm1": "jm1",
    "openml_1067_kc1": "kc1",
    "openml_1116_musk": "musk",
}

METHOD_LABEL = {
    "raw_xgb": "raw_xgb",
    "budget_xgb": "budget_xgb",
    "learned_transform": "learned_transform",
    "probability": "probability_remap",
    "single_scale": "single_scale_teacher_remap",
    "branch_union": "branch_union",
    "staged_t8_teacher_remap": "staged_t8_teacher_remap",
    "staged_t8_teacher_full": "staged_t8_teacher_full",
    "staged_t16_teacher_remap": "staged_t16_teacher_remap",
}

METHOD_COLOR = {
    "raw_xgb": "#3b4252",
    "budget_xgb": "#4c78a8",
    "learned_transform": "#54a24b",
    "probability": "#54a24b",
    "single_scale": "#e45756",
    "branch_union": "#f58518",
    "staged_t8_teacher_remap": "#72b7b2",
    "staged_t8_teacher_full": "#b279a2",
    "staged_t16_teacher_remap": "#ff9da6",
}

SYNTHETIC_REGIME_ORDER = [
    "rotated_sparse_hyperplane",
    "ring_vs_center",
    "tree_native_piecewise",
]
CONTINUOUS_DATASET_ORDER = [
    "magic_telescope",
    "phoneme_spectra",
    "vehicle",
    "openml_44_spambase",
    "openml_734_ailerons",
    "openml_752_puma32h",
    "openml_761_cpu_act",
]


def ensure_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def pretty_dataset(name: str) -> str:
    return PRETTY_DATASET.get(name, name)


def fmt_auc(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.4f}"


def fmt_leaf(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.1f}"


def fmt_rounds(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.1f}"


def fmt_share(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:.3f}"


def fmt_delta(value: float | str) -> str:
    if isinstance(value, str):
        return value
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:+.5f}"


def classify_delta(value: float, *, tolerance: float = 0.0) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value > tolerance:
        return "better"
    if value < -tolerance:
        return "worse"
    return "tie"


def tex_escape(value: object) -> str:
    text = str(value)
    if text.startswith("\\textbf{"):
        return text
    replacements = {
        "\\": "\\textbackslash{}",
        "&": "\\&",
        "%": "\\%",
        "$": "\\$",
        "#": "\\#",
        "_": "\\_",
        "{": "\\{",
        "}": "\\}",
        "~": "\\textasciitilde{}",
        "^": "\\textasciicircum{}",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


def write_table_csv_and_tex(
    df: pd.DataFrame,
    stem: str,
    *,
    align: str | None = None,
) -> None:
    csv_path = TABLES_DIR / f"{stem}.csv"
    tex_path = TABLES_DIR / f"{stem}.tex"
    df.to_csv(csv_path, index=False)
    col_align = align or ("l" + "r" * (len(df.columns) - 1))
    lines = [f"\\begin{{tabular}}{{{col_align}}}", "\\toprule"]
    header = " & ".join(tex_escape(col) for col in df.columns) + " \\\\"
    lines.append(header)
    lines.append("\\midrule")
    for _, row in df.iterrows():
        values = [tex_escape(row[col]) for col in df.columns]
        lines.append(" & ".join(values) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bold_best_numeric_strings(values: dict[str, float | str]) -> dict[str, str]:
    finite_items = [(key, float(val)) for key, val in values.items() if not isinstance(val, str) and np.isfinite(val)]
    if not finite_items:
        return {key: (val if isinstance(val, str) else fmt_leaf(val)) for key, val in values.items()}
    best = min(val for _, val in finite_items)
    out: dict[str, str] = {}
    for key, val in values.items():
        if isinstance(val, str):
            out[key] = val
        else:
            rendered = fmt_leaf(val)
            out[key] = f"\\textbf{{{rendered}}}" if np.isfinite(val) and math.isclose(val, best, rel_tol=1e-9, abs_tol=1e-9) else rendered
    return out


def load_target_table(run_dir: Path) -> pd.DataFrame:
    return read_csv(run_dir / "rescore" / "target_sensitivity_aggregate.csv")


def load_area_table(run_dir: Path) -> pd.DataFrame:
    return read_csv(run_dir / "rescore" / "curve_area_aggregate.csv")


def load_summary_table(run_dir: Path) -> pd.DataFrame:
    return read_csv(run_dir / "summary_table.csv")


def load_heldout_comparison(run_dir: Path) -> pd.DataFrame:
    return read_csv(run_dir / "heldout_comparison.csv")


def load_heldout_decision(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "heldout_default_decision.json").read_text(encoding="utf-8"))


def target_leaves(
    target_df: pd.DataFrame,
    dataset: str,
    method: str,
    *,
    target_fraction: float,
    anchor: str = "raw_xgb",
) -> float:
    rows = target_df[
        target_df["dataset"].eq(dataset)
        & target_df["method"].eq(method)
        & target_df["anchor"].eq(anchor)
        & target_df["target_fraction"].round(2).eq(round(target_fraction, 2))
    ]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0]["target_leaves_mean"])


def clipped_area(area_df: pd.DataFrame, dataset: str, method: str) -> float:
    rows = area_df[area_df["dataset"].eq(dataset) & area_df["method"].eq(method)]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0]["mean_auc_over_prefix_leaves_128_mean"])


def final_auc(summary_df: pd.DataFrame, dataset: str, method: str) -> float:
    rows = summary_df[summary_df["dataset"].eq(dataset) & summary_df["method"].eq(method)]
    if rows.empty:
        return float("nan")
    return float(rows.iloc[0]["test_auc_mean"])


def make_synthetic_summary(inputs: ArtifactInputs) -> None:
    summary = read_csv(inputs.synthetic_dir / "summary_metrics_aggregate.csv")
    method_order = ["raw_xgb", "budget_xgb", "learned_transform"]
    rows = []
    for regime in SYNTHETIC_REGIME_ORDER:
        regime_df = summary[summary["regime"].eq(regime)].copy()
        for method in method_order:
            row = regime_df[regime_df["method"].eq(method)].iloc[0]
            rows.append(
                {
                    "Task": regime.replace("_", " "),
                    "Method": METHOD_LABEL[method],
                    "Test AUC": fmt_auc(float(row["test_auc_mean"])),
                    "L95": fmt_leaf(float(row["target_leaves_mean"])),
                    "Rounds to 95%": fmt_rounds(float(row["rounds_to_95pct_raw_auc_mean"])),
                    "Reached": fmt_share(float(row["reached_target_rate"])),
                }
            )
    df = pd.DataFrame(rows)
    write_table_csv_and_tex(df, "synthetic_summary", align="llrrrr")


def make_continuous_benchmark_tables(inputs: ArtifactInputs) -> None:
    prob_summary = load_summary_table(inputs.probability_dir)
    prob_target = load_target_table(inputs.probability_dir)
    prob_area = load_area_table(inputs.probability_dir)
    single_target = load_target_table(inputs.single_scale_dir)
    single_area = load_area_table(inputs.single_scale_dir)
    staged = pd.concat(
        [
            read_csv(inputs.staged_full_dir / "staged_dual_branch_comparison.csv"),
            read_csv(inputs.staged_tail_dir / "staged_dual_branch_comparison.csv"),
        ],
        ignore_index=True,
    )

    table_rows = []
    rank_rows = []
    detailed_rows = []
    for dataset in CONTINUOUS_DATASET_ORDER:
        raw_auc = final_auc(prob_summary, dataset, "raw_xgb")
        budget_l98 = target_leaves(prob_target, dataset, "budget_xgb", target_fraction=0.98)
        prob_l98 = target_leaves(prob_target, dataset, "learned_transform", target_fraction=0.98)
        prob_a128 = clipped_area(prob_area, dataset, "learned_transform")
        single_l98 = target_leaves(single_target, dataset, "learned_transform", target_fraction=0.98)
        staged_row = staged[staged["dataset"].eq(dataset) & staged["arm"].eq("staged_t8_teacher_remap")].iloc[0]
        staged_l98 = float(staged_row["target_leaves_98"])
        staged_a128 = float(staged_row["area128"])
        rank_rows.append(
            {
                "budget_xgb": budget_l98,
                "probability_remap": prob_l98,
                "single_scale_teacher_remap": single_l98,
                "staged_t8_teacher_remap": staged_l98,
            }
        )
        row_values = bold_best_numeric_strings(
            {
                "Budget L98": budget_l98,
                "Prob. L98": prob_l98,
                "Single-scale L98": single_l98,
                "Staged L98": staged_l98,
            }
        )
        table_rows.append(
            {
                "Dataset": pretty_dataset(dataset),
                "Raw AUC": fmt_auc(raw_auc),
                "Budget L98": row_values["Budget L98"],
                "Prob. L98": row_values["Prob. L98"],
                "Single-scale L98": row_values["Single-scale L98"],
                "Staged L98": row_values["Staged L98"],
                "A128 vs Prob.": classify_delta(staged_a128 - prob_a128, tolerance=1e-4),
            }
        )

        detailed_rows.extend(
            [
                {
                    "Dataset": pretty_dataset(dataset),
                    "Method": "raw_xgb",
                    "AUC": fmt_auc(final_auc(prob_summary, dataset, "raw_xgb")),
                    "L95": fmt_leaf(target_leaves(prob_target, dataset, "raw_xgb", target_fraction=0.95)),
                    "L98": fmt_leaf(target_leaves(prob_target, dataset, "raw_xgb", target_fraction=0.98)),
                    "L99": fmt_leaf(target_leaves(prob_target, dataset, "raw_xgb", target_fraction=0.99)),
                    "A128": fmt_auc(clipped_area(prob_area, dataset, "raw_xgb")),
                },
                {
                    "Dataset": pretty_dataset(dataset),
                    "Method": "budget_xgb",
                    "AUC": fmt_auc(final_auc(prob_summary, dataset, "budget_xgb")),
                    "L95": fmt_leaf(target_leaves(prob_target, dataset, "budget_xgb", target_fraction=0.95)),
                    "L98": fmt_leaf(target_leaves(prob_target, dataset, "budget_xgb", target_fraction=0.98)),
                    "L99": fmt_leaf(target_leaves(prob_target, dataset, "budget_xgb", target_fraction=0.99)),
                    "A128": fmt_auc(clipped_area(prob_area, dataset, "budget_xgb")),
                },
                {
                    "Dataset": pretty_dataset(dataset),
                    "Method": "probability_remap",
                    "AUC": fmt_auc(final_auc(prob_summary, dataset, "learned_transform")),
                    "L95": fmt_leaf(target_leaves(prob_target, dataset, "learned_transform", target_fraction=0.95)),
                    "L98": fmt_leaf(target_leaves(prob_target, dataset, "learned_transform", target_fraction=0.98)),
                    "L99": fmt_leaf(target_leaves(prob_target, dataset, "learned_transform", target_fraction=0.99)),
                    "A128": fmt_auc(prob_a128),
                },
                {
                    "Dataset": pretty_dataset(dataset),
                    "Method": "single_scale_teacher_remap",
                    "AUC": fmt_auc(final_auc(load_summary_table(inputs.single_scale_dir), dataset, "learned_transform")),
                    "L95": fmt_leaf(target_leaves(single_target, dataset, "learned_transform", target_fraction=0.95)),
                    "L98": fmt_leaf(target_leaves(single_target, dataset, "learned_transform", target_fraction=0.98)),
                    "L99": fmt_leaf(target_leaves(single_target, dataset, "learned_transform", target_fraction=0.99)),
                    "A128": fmt_auc(clipped_area(single_area, dataset, "learned_transform")),
                },
                {
                    "Dataset": pretty_dataset(dataset),
                    "Method": "staged_t8_teacher_remap",
                    "AUC": fmt_auc(float(staged_row["test_auc_mean"])),
                    "L95": fmt_leaf(float(staged_row["target_leaves_95"])),
                    "L98": fmt_leaf(float(staged_row["target_leaves_98"])),
                    "L99": fmt_leaf(float(staged_row["target_leaves_99"])),
                    "A128": fmt_auc(staged_a128),
                },
            ]
        )

    rank_df = pd.DataFrame(rank_rows)
    avg_rank = rank_df.rank(axis=1, method="average", ascending=True).mean(axis=0)
    table_rows.append(
        {
            "Dataset": "Avg. rank",
            "Raw AUC": "--",
            "Budget L98": f"{avg_rank['budget_xgb']:.2f}",
            "Prob. L98": f"{avg_rank['probability_remap']:.2f}",
            "Single-scale L98": f"{avg_rank['single_scale_teacher_remap']:.2f}",
            "Staged L98": f"\\textbf{{{avg_rank['staged_t8_teacher_remap']:.2f}}}",
            "A128 vs Prob.": "--",
        }
    )

    main_df = pd.DataFrame(table_rows)
    detailed_df = pd.DataFrame(detailed_rows)
    write_table_csv_and_tex(main_df, "continuous_benchmark_main", align="lrrrrrr")
    write_table_csv_and_tex(detailed_df, "continuous_benchmark_detailed", align="llrrrrr")


def make_heldout_table(inputs: ArtifactInputs) -> None:
    if inputs.heldout_dir is None:
        heldout_rows = []
        for dataset in HELDOUT_DATASET_ORDER:
            heldout_rows.append(
                {
                    "Dataset": pretty_dataset(dataset),
                    "Raw AUC": "TODO",
                    "Budget L98": "TODO",
                    "Prob. L98": "TODO",
                    "Single-scale L98": "TODO",
                    "Staged L98": "TODO",
                    "A128 vs Prob.": "TODO",
                }
            )
        df = pd.DataFrame(heldout_rows)
        write_table_csv_and_tex(df, "heldout_validation", align="lllllll")
        return

    comparison_df = load_heldout_comparison(inputs.heldout_dir)
    rows = []
    for dataset in HELDOUT_DATASET_ORDER:
        subset = comparison_df[comparison_df["dataset"].eq(dataset)].set_index("method")
        values = bold_best_numeric_strings(
            {
                "Budget L98": float(subset.loc["budget_xgb", "target_leaves_98"]),
                "Prob. L98": float(subset.loc["probability_remap", "target_leaves_98"]),
                "Single-scale L98": float(subset.loc["single_scale_teacher_remap", "target_leaves_98"]),
                "Staged L98": float(subset.loc["staged_t8_teacher_remap", "target_leaves_98"]),
            }
        )
        rows.append(
            {
                "Dataset": pretty_dataset(dataset),
                "Raw AUC": fmt_auc(float(subset.loc["raw_xgb", "final_auc"])),
                "Budget L98": values["Budget L98"],
                "Prob. L98": values["Prob. L98"],
                "Single-scale L98": values["Single-scale L98"],
                "Staged L98": values["Staged L98"],
                "A128 vs Prob.": classify_delta(
                    float(subset.loc["staged_t8_teacher_remap", "clipped_128_area"])
                    - float(subset.loc["probability_remap", "clipped_128_area"])
                ),
            }
        )
    df = pd.DataFrame(rows)
    write_table_csv_and_tex(df, "heldout_validation", align="lrrrrrr")


def make_mixed_extension_table(inputs: ArtifactInputs) -> None:
    num_target = load_target_table(inputs.mixed_numeric_dir)
    num_area = load_area_table(inputs.mixed_numeric_dir)
    atlas_target = load_target_table(inputs.mixed_atlas_dir)
    atlas_area = load_area_table(inputs.mixed_atlas_dir)
    rows = []
    for dataset in ["adult", "credit_g"]:
        raw_l98 = target_leaves(atlas_target, dataset, "raw_xgb", target_fraction=0.98)
        budget_l98 = target_leaves(atlas_target, dataset, "budget_xgb", target_fraction=0.98)
        numeric_l98 = target_leaves(num_target, dataset, "learned_transform", target_fraction=0.98)
        atlas_l98 = target_leaves(atlas_target, dataset, "learned_transform", target_fraction=0.98)
        best = bold_best_numeric_strings(
            {
                "Budget L98": budget_l98,
                "Numeric remap L98": numeric_l98,
                "Atlas L98": atlas_l98,
            }
        )
        rows.append(
            {
                "Dataset": pretty_dataset(dataset),
                "Raw L98": fmt_leaf(raw_l98),
                "Budget L98": best["Budget L98"],
                "Numeric remap L98": best["Numeric remap L98"],
                "Atlas L98": best["Atlas L98"],
                "Numeric A128": fmt_auc(clipped_area(num_area, dataset, "learned_transform")),
                "Atlas A128": fmt_auc(clipped_area(atlas_area, dataset, "learned_transform")),
            }
        )
    df = pd.DataFrame(rows)
    write_table_csv_and_tex(df, "mixed_extension", align="lrrrrrr")


def make_ablation_table(inputs: ArtifactInputs) -> None:
    prob_target = load_target_table(inputs.probability_dir)
    gate_target = load_target_table(inputs.scalar_gate_dir)
    union = read_csv(inputs.branch_union_dir / "objective_branch_union_comparison.csv")
    staged = pd.concat(
        [
            read_csv(inputs.staged_full_dir / "staged_dual_branch_comparison.csv"),
            read_csv(inputs.staged_tail_dir / "staged_dual_branch_comparison.csv"),
        ],
        ignore_index=True,
    )
    rows = []
    for dataset in ["magic_telescope", "phoneme_spectra", "vehicle", "openml_44_spambase"]:
        values = {
            "Probability L98": target_leaves(prob_target, dataset, "learned_transform", target_fraction=0.98),
            "Scalar gate L98": target_leaves(gate_target, dataset, "learned_transform", target_fraction=0.98),
            "Branch union L98": float(union[union["dataset"].eq(dataset) & union["arm"].eq("branch_union")].iloc[0]["target_leaves_98"]),
            "Staged t8 remap L98": float(staged[staged["dataset"].eq(dataset) & staged["arm"].eq("staged_t8_teacher_remap")].iloc[0]["target_leaves_98"]),
            "Staged t8 full L98": float(staged[staged["dataset"].eq(dataset) & staged["arm"].eq("staged_t8_teacher_full")].iloc[0]["target_leaves_98"]),
            "Staged t16 remap L98": float(staged[staged["dataset"].eq(dataset) & staged["arm"].eq("staged_t16_teacher_remap")].iloc[0]["target_leaves_98"]),
        }
        best = bold_best_numeric_strings(values)
        rows.append({"Dataset": pretty_dataset(dataset), **best})
    df = pd.DataFrame(rows)
    write_table_csv_and_tex(df, "ablation_summary", align="lrrrrrr")


def make_mechanistic_table(inputs: ArtifactInputs) -> None:
    prob_gain = read_csv(inputs.probability_dir / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    single_gain = read_csv(inputs.single_scale_dir / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    union_gain = read_csv(inputs.branch_union_dir / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    rows = []
    for dataset in ["magic_telescope", "phoneme_spectra", "vehicle", "openml_44_spambase"]:
        rows.append(
            {
                "Dataset": pretty_dataset(dataset),
                "Prob. remap": fmt_share(float(prob_gain.loc[dataset, "gain_share_remapped_numeric_mean"])),
                "Prob. lift": fmt_share(float(prob_gain.loc[dataset, "gain_share_lift_mean"])),
                "Single-scale remap": fmt_share(float(single_gain.loc[dataset, "gain_share_remapped_numeric_mean"])),
                "Single-scale lift": fmt_share(float(single_gain.loc[dataset, "gain_share_lift_mean"])),
                "Union prob. branch": fmt_share(float(union_gain.loc[dataset, "gain_share_probability_branch_mean"])),
                "Union teacher branch": fmt_share(float(union_gain.loc[dataset, "gain_share_teacher_branch_mean"])),
            }
        )
    df = pd.DataFrame(rows)
    write_table_csv_and_tex(df, "mechanistic_summary", align="lrrrrrr")


def write_artifact_note(inputs: ArtifactInputs) -> None:
    resolved_inputs = [
        ("Synthetic benchmark", inputs.synthetic_dir),
        ("Continuous benchmark probability arm", inputs.probability_dir),
        ("Continuous benchmark single-scale arm", inputs.single_scale_dir),
        ("Staged dual-branch full run", inputs.staged_full_dir),
        ("Staged dual-branch tail run", inputs.staged_tail_dir),
        ("Branch-union run", inputs.branch_union_dir),
        ("Scalar-gate run", inputs.scalar_gate_dir),
        ("Mixed numeric-remap run", inputs.mixed_numeric_dir),
        ("Mixed atlas-remap run", inputs.mixed_atlas_dir),
    ]
    if inputs.heldout_dir is not None:
        resolved_inputs.append(("Held-out validation run", inputs.heldout_dir))
    note_lines = [
        "# Paper Artifact Note",
        "",
        "This note records the local run directories used the last time `paper/prepare_artifacts.py` was executed.",
        "Experiment outputs are generated locally and ignored by git; this file is only a provenance snapshot for the generated paper assets.",
        "",
        "## Resolved Inputs",
        "",
        *[f"- {label}: `{_display_run_path(path)}`" for label, path in resolved_inputs],
        "",
        "## Regeneration",
        "",
        "- Recreate or refresh local runs with the scripts under `learned_coordinates/`.",
        "- Rebuild the paper assets with `uv run python paper/prepare_artifacts.py`.",
        "- Override discovery with `--synthetic-dir`, `--continuous-benchmark-dir`, `--staged-full-dir`, `--staged-tail-dir`, `--branch-union-dir`, `--scalar-gate-dir`, `--mixed-numeric-dir`, `--mixed-atlas-dir`, or `--heldout-dir` when you want to pin specific local runs.",
        "",
        "## Missing Pieces",
        "",
        "- The scalar-gate benchmark reports scalar interpolation weights, not expert-routing behavior.",
        "- This script does not generate statistical significance tests.",
    ]
    if inputs.heldout_dir is None:
        note_lines.insert(-2, "- Held-out validation remains a placeholder until a local `continuous_heldout_pack_*` run is available.")
    note = "\n".join(note_lines)
    (GENERATED_DIR / "artifact_note.md").write_text(note + "\n", encoding="utf-8")


def plot_conceptual_figure() -> None:
    rng = np.random.default_rng(0)
    center = rng.normal(scale=0.35, size=(250, 2))
    angles = rng.uniform(0.0, 2.0 * np.pi, size=400)
    radii = rng.normal(loc=1.2, scale=0.08, size=400)
    ring = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), constrained_layout=True)
    for ax in axes:
        ax.scatter(ring[:, 0], ring[:, 1], s=8, alpha=0.45, color="#4c78a8", label="outer class")
        ax.scatter(center[:, 0], center[:, 1], s=8, alpha=0.45, color="#e45756", label="center class")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    axes[0].set_title("Raw coordinates")
    for cut in [-0.8, -0.2, 0.2, 0.8]:
        axes[0].axvline(cut, color="#8d99ae", lw=1.0, ls="--", alpha=0.8)
        axes[0].axhline(cut, color="#8d99ae", lw=1.0, ls="--", alpha=0.8)
    axes[0].text(-1.7, 1.7, "axis-aligned trees\nneed many leaves", fontsize=10, va="top")

    radius_sq_ring = np.sum(ring**2, axis=1)
    radius_sq_center = np.sum(center**2, axis=1)
    axes[1].cla()
    axes[1].scatter(radius_sq_ring, ring[:, 0], s=8, alpha=0.45, color="#4c78a8")
    axes[1].scatter(radius_sq_center, center[:, 0], s=8, alpha=0.45, color="#e45756")
    axes[1].axvline(0.8, color="#8d99ae", lw=2.0)
    axes[1].set_title("Remapped coordinates")
    axes[1].set_xlabel("learned radial coordinate")
    axes[1].set_ylabel("one passthrough axis")
    axes[1].set_yticks([])
    axes[1].text(0.08, 1.55, "one split can separate\ncoarse geometry", fontsize=10, va="top")

    fig.savefig(FIGURES_DIR / "conceptual_coordinates.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "conceptual_coordinates.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_synthetic_curves(inputs: ArtifactInputs) -> None:
    df = read_csv(inputs.synthetic_dir / "tradeoff_curves_aggregate.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.4), constrained_layout=True)
    for ax, regime in zip(axes, SYNTHETIC_REGIME_ORDER, strict=True):
        subset = df[df["regime"].eq(regime)]
        for method in ["raw_xgb", "budget_xgb", "learned_transform"]:
            method_df = subset[subset["method"].eq(method)].sort_values("cumulative_leaves_mean")
            ax.plot(
                method_df["cumulative_leaves_mean"],
                method_df["test_auc_mean"],
                lw=2.0,
                label=METHOD_LABEL[method],
                color=METHOD_COLOR[method],
            )
        ax.set_title(regime.replace("_", " "))
        ax.set_xlabel("cumulative leaves")
        ax.set_ylabel("test AUC")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES_DIR / "synthetic_curves.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "synthetic_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_real_curves(inputs: ArtifactInputs) -> None:
    prob_df = read_csv(inputs.probability_dir / "tradeoff_curves_aggregate.csv")
    single_df = read_csv(inputs.single_scale_dir / "tradeoff_curves_aggregate.csv")
    staged_df = read_csv(inputs.staged_full_dir / "tradeoff_curves_aggregate.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), constrained_layout=True)
    for ax, dataset in zip(axes, ["magic_telescope", "vehicle"], strict=True):
        for source_df, method, label in [
            (prob_df, "raw_xgb", "raw_xgb"),
            (prob_df, "budget_xgb", "budget_xgb"),
            (prob_df, "learned_transform", "probability_remap"),
            (single_df, "learned_transform", "single_scale_teacher_remap"),
            (staged_df, "staged_t8_teacher_remap", "staged_t8_teacher_remap"),
        ]:
            subset = source_df[source_df["dataset"].eq(dataset) & source_df["method"].eq(method)].sort_values("cumulative_leaves_mean")
            ax.plot(
                subset["cumulative_leaves_mean"],
                subset["test_auc_mean"],
                lw=2.0,
                label=label,
                color=METHOD_COLOR.get(method, METHOD_COLOR.get(label, "#333333")),
            )
        ax.set_title(pretty_dataset(dataset))
        ax.set_xlabel("cumulative leaves")
        ax.set_ylabel("test AUC")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7)
    fig.savefig(FIGURES_DIR / "real_curves_magic_vehicle.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "real_curves_magic_vehicle.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_heldout_summary(inputs: ArtifactInputs) -> None:
    if inputs.heldout_dir is None:
        fig, ax = plt.subplots(figsize=(7.2, 2.3), constrained_layout=True)
        ax.axis("off")
        message = (
            "Frozen held-out pack datasets: bank32nh, jm1, kc1, musk\n\n"
            "Expected result directory `results/continuous_heldout_pack_*` was not found locally.\n"
            "This figure is a placeholder; replace it when the held-out artifact is recovered or regenerated."
        )
        ax.text(
            0.5,
            0.5,
            message,
            ha="center",
            va="center",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": "#f8f9fa", "edgecolor": "#8d99ae"},
        )
        fig.savefig(FIGURES_DIR / "heldout_summary.pdf", bbox_inches="tight")
        fig.savefig(FIGURES_DIR / "heldout_summary.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        return

    comparison_df = load_heldout_comparison(inputs.heldout_dir)
    decision = load_heldout_decision(inputs.heldout_dir)
    methods = ["probability_remap", "staged_t8_teacher_remap", "single_scale_teacher_remap", "branch_union"]
    datasets = HELDOUT_DATASET_ORDER

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), constrained_layout=True)

    x = np.arange(len(datasets))
    width = 0.18
    for idx, method in enumerate(methods):
        method_rows = (
            comparison_df[comparison_df["method"].eq(method)]
            .set_index("dataset")
            .reindex(datasets)
        )
        offsets = x + (idx - 1.5) * width
        axes[0].bar(
            offsets,
            method_rows["target_leaves_98"].to_numpy(dtype=float),
            width=width,
            label=METHOD_LABEL.get(method, method),
            color=METHOD_COLOR.get(method, "#666666"),
        )
    axes[0].set_xticks(x, [pretty_dataset(dataset) for dataset in datasets], rotation=20, ha="right")
    axes[0].set_ylabel(r"$L_{0.98}$")
    axes[0].set_title("Held-out target complexity")

    deltas = pd.DataFrame(decision["datasets"]).set_index("dataset").reindex(datasets)
    axes[1].axhline(0.0, color="#8d99ae", lw=1.0)
    axes[1].bar(
        x - 0.16,
        deltas["clip128_delta"].to_numpy(dtype=float),
        width=0.32,
        color="#72b7b2",
        label="staged - probability A128",
    )
    axes[1].bar(
        x + 0.16,
        deltas["final_auc_delta"].to_numpy(dtype=float),
        width=0.32,
        color="#e45756",
        label="staged - probability final AUC",
    )
    axes[1].set_xticks(x, [pretty_dataset(dataset) for dataset in datasets], rotation=20, ha="right")
    axes[1].set_title("Staged vs probability deltas")
    axes[1].legend(frameon=False, fontsize=8)

    axes[0].legend(frameon=False, fontsize=7, ncols=2)
    fig.savefig(FIGURES_DIR / "heldout_summary.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "heldout_summary.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mechanistic_figure(inputs: ArtifactInputs) -> None:
    prob_gain = read_csv(inputs.probability_dir / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    single_gain = read_csv(inputs.single_scale_dir / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    union_gain = read_csv(inputs.branch_union_dir / "feature_family_gain_share_aggregate.csv").set_index("dataset")

    datasets = ["magic_telescope", "vehicle"]
    titles = [pretty_dataset(d) for d in datasets]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), constrained_layout=True)

    x = np.arange(len(datasets))
    width = 0.32
    prob_remap = [float(prob_gain.loc[d, "gain_share_remapped_numeric_mean"]) for d in datasets]
    prob_lift = [float(prob_gain.loc[d, "gain_share_lift_mean"]) for d in datasets]
    single_remap = [float(single_gain.loc[d, "gain_share_remapped_numeric_mean"]) for d in datasets]
    single_lift = [float(single_gain.loc[d, "gain_share_lift_mean"]) for d in datasets]

    axes[0].bar(x - width / 2, prob_remap, width, label="prob. remap", color="#54a24b")
    axes[0].bar(x - width / 2, prob_lift, width, bottom=prob_remap, label="prob. lift", color="#72b7b2")
    axes[0].bar(x + width / 2, single_remap, width, label="teacher remap", color="#e45756")
    axes[0].bar(x + width / 2, single_lift, width, bottom=single_remap, label="teacher lift", color="#f58518")
    axes[0].set_xticks(x, titles)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("gain share")
    axes[0].set_title("Feature-family usage")

    union_prob = [float(union_gain.loc[d, "gain_share_probability_branch_mean"]) for d in datasets]
    union_teacher = [float(union_gain.loc[d, "gain_share_teacher_branch_mean"]) for d in datasets]
    axes[1].bar(x, union_prob, width=0.45, label="probability branch", color="#4c78a8")
    axes[1].bar(x, union_teacher, width=0.45, bottom=union_prob, label="teacher branch", color="#e45756")
    axes[1].set_xticks(x, titles)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_ylabel("gain share")
    axes[1].set_title("Branch union remains probability-dominant")

    axes[0].legend(frameon=False, fontsize=7)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES_DIR / "mechanistic_gain_share.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "mechanistic_gain_share.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = build_arg_parser().parse_args()
    inputs = resolve_artifact_inputs(args)
    ensure_dirs()
    write_artifact_note(inputs)
    make_synthetic_summary(inputs)
    make_continuous_benchmark_tables(inputs)
    make_heldout_table(inputs)
    make_mixed_extension_table(inputs)
    make_ablation_table(inputs)
    make_mechanistic_table(inputs)
    plot_conceptual_figure()
    plot_synthetic_curves(inputs)
    plot_real_curves(inputs)
    plot_heldout_summary(inputs)
    plot_mechanistic_figure(inputs)


if __name__ == "__main__":
    main()
