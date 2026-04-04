from __future__ import annotations

from pathlib import Path
import math
import textwrap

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

SYNTHETIC_DIR = RESULTS_DIR / "learned_coordinates_seed42_20260331_110735"
PROBABILITY_DIR = RESULTS_DIR / "continuous_benchmark_full" / "probability"
SINGLE_SCALE_DIR = RESULTS_DIR / "continuous_benchmark_full" / "single_scale"
STAGED_FULL_DIR = RESULTS_DIR / "continuous_staged_dual_branch_full"
STAGED_TAIL_DIR = RESULTS_DIR / "continuous_staged_dual_branch_tail"
BRANCH_UNION_DIR = RESULTS_DIR / "continuous_branch_union_full"
SCALAR_GATE_DIR = RESULTS_DIR / "continuous_regime_gate_full"
MIXED_NUMERIC_DIR = RESULTS_DIR / "real_datasets_20260331_120311"
MIXED_ATLAS_DIR = RESULTS_DIR / "real_datasets_20260331_151253"

APPEND_RUNS = [
    RESULTS_DIR / "real_datasets_20260331_000634",
    RESULTS_DIR / "real_datasets_20260331_001541",
    RESULTS_DIR / "real_datasets_20260331_002059",
]
DEVELOPMENT_RUNS = [
    RESULTS_DIR / "real_datasets_20260331_111213",
    RESULTS_DIR / "real_datasets_20260331_121514",
    RESULTS_DIR / "real_datasets_20260331_125003",
    RESULTS_DIR / "real_datasets_20260331_odecomp_probability",
    RESULTS_DIR / "real_datasets_20260331_odecomp_single_scale",
    RESULTS_DIR / "real_datasets_20260331_odecomp_light_multiscale",
]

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


def make_synthetic_summary() -> None:
    summary = read_csv(SYNTHETIC_DIR / "summary_metrics_aggregate.csv")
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


def make_continuous_benchmark_tables() -> None:
    prob_summary = load_summary_table(PROBABILITY_DIR)
    prob_target = load_target_table(PROBABILITY_DIR)
    prob_area = load_area_table(PROBABILITY_DIR)
    single_target = load_target_table(SINGLE_SCALE_DIR)
    single_area = load_area_table(SINGLE_SCALE_DIR)
    staged = pd.concat(
        [
            read_csv(STAGED_FULL_DIR / "staged_dual_branch_comparison.csv"),
            read_csv(STAGED_TAIL_DIR / "staged_dual_branch_comparison.csv"),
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
        single_l98 = target_leaves(single_target, dataset, "learned_transform", target_fraction=0.98)
        staged_row = staged[staged["dataset"].eq(dataset) & staged["arm"].eq("staged_t8_teacher_remap")].iloc[0]
        staged_l98 = float(staged_row["target_leaves_98"])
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
                    "A128": fmt_auc(clipped_area(prob_area, dataset, "learned_transform")),
                },
                {
                    "Dataset": pretty_dataset(dataset),
                    "Method": "single_scale_teacher_remap",
                    "AUC": fmt_auc(final_auc(load_summary_table(SINGLE_SCALE_DIR), dataset, "learned_transform")),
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
                    "A128": fmt_auc(float(staged_row["area128"])),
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
        }
    )

    main_df = pd.DataFrame(table_rows)
    detailed_df = pd.DataFrame(detailed_rows)
    write_table_csv_and_tex(main_df, "continuous_benchmark_main", align="lrrrrr")
    write_table_csv_and_tex(detailed_df, "continuous_benchmark_detailed", align="llrrrrr")


def make_heldout_placeholder_table() -> None:
    heldout_rows = []
    for dataset in ["openml_833_bank32nh", "openml_1053_jm1", "openml_1067_kc1", "openml_1116_musk"]:
        heldout_rows.append(
            {
                "Dataset": pretty_dataset(dataset),
                "Raw AUC": "TODO",
                "Budget L98": "TODO",
                "Prob. L98": "TODO",
                "Single-scale L98": "TODO",
                "Staged L98": "TODO",
                "Status": "artifact missing locally",
            }
        )
    df = pd.DataFrame(heldout_rows)
    write_table_csv_and_tex(df, "heldout_validation_placeholder", align="lllllll")


def make_mixed_extension_table() -> None:
    num_target = load_target_table(MIXED_NUMERIC_DIR)
    num_area = load_area_table(MIXED_NUMERIC_DIR)
    atlas_target = load_target_table(MIXED_ATLAS_DIR)
    atlas_area = load_area_table(MIXED_ATLAS_DIR)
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


def make_ablation_table() -> None:
    prob_target = load_target_table(PROBABILITY_DIR)
    gate_target = load_target_table(SCALAR_GATE_DIR)
    union = read_csv(BRANCH_UNION_DIR / "objective_branch_union_comparison.csv")
    staged = pd.concat(
        [
            read_csv(STAGED_FULL_DIR / "staged_dual_branch_comparison.csv"),
            read_csv(STAGED_TAIL_DIR / "staged_dual_branch_comparison.csv"),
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


def make_mechanistic_table() -> None:
    prob_gain = read_csv(PROBABILITY_DIR / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    single_gain = read_csv(SINGLE_SCALE_DIR / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    union_gain = read_csv(BRANCH_UNION_DIR / "feature_family_gain_share_aggregate.csv").set_index("dataset")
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


def write_artifact_note() -> None:
    note = textwrap.dedent(
        f"""
        # Paper Artifact Note

        This note lists the exact local artifacts used to build the paper draft in `paper/main.tex`.

        ## Result Folders Used

        - `results/learned_coordinates_seed42_20260331_110735`
        - `results/continuous_benchmark_full/probability`
        - `results/continuous_benchmark_full/single_scale`
        - `results/continuous_staged_dual_branch_full`
        - `results/continuous_staged_dual_branch_tail`
        - `results/continuous_branch_union_full`
        - `results/continuous_regime_gate_full`
        - `results/real_datasets_20260331_000634`
        - `results/real_datasets_20260331_001541`
        - `results/real_datasets_20260331_002059`
        - `results/real_datasets_20260331_111213`
        - `results/real_datasets_20260331_121514`
        - `results/real_datasets_20260331_125003`
        - `results/real_datasets_20260331_odecomp_probability`
        - `results/real_datasets_20260331_odecomp_single_scale`
        - `results/real_datasets_20260331_odecomp_light_multiscale`
        - `results/real_datasets_20260331_120311`
        - `results/real_datasets_20260331_151253`

        ## Metrics Files Used

        - Synthetic summary numbers: `results/learned_coordinates_seed42_20260331_110735/summary_metrics_aggregate.csv`
        - Synthetic curves: `results/learned_coordinates_seed42_20260331_110735/tradeoff_curves_aggregate.csv`
        - Continuous benchmark baseline AUCs: `results/continuous_benchmark_full/probability/summary_table.csv`
        - Continuous benchmark target leaves: `results/continuous_benchmark_full/probability/rescore/target_sensitivity_aggregate.csv`
        - Continuous benchmark clipped area: `results/continuous_benchmark_full/probability/rescore/curve_area_aggregate.csv`
        - Single-scale target leaves and clipped area: `results/continuous_benchmark_full/single_scale/rescore/target_sensitivity_aggregate.csv`, `results/continuous_benchmark_full/single_scale/rescore/curve_area_aggregate.csv`
        - Staged comparison numbers: `results/continuous_staged_dual_branch_full/staged_dual_branch_comparison.csv`, `results/continuous_staged_dual_branch_tail/staged_dual_branch_comparison.csv`
        - Branch-union comparison numbers: `results/continuous_branch_union_full/objective_branch_union_comparison.csv`
        - Scalar-gate target leaves: `results/continuous_regime_gate_full/rescore/target_sensitivity_aggregate.csv`
        - Mechanistic gain shares: `results/continuous_benchmark_full/probability/feature_family_gain_share_aggregate.csv`, `results/continuous_benchmark_full/single_scale/feature_family_gain_share_aggregate.csv`, `results/continuous_branch_union_full/feature_family_gain_share_aggregate.csv`
        - Mixed-data target leaves and area: `results/real_datasets_20260331_120311/rescore/target_sensitivity_aggregate.csv`, `results/real_datasets_20260331_120311/rescore/curve_area_aggregate.csv`, `results/real_datasets_20260331_151253/rescore/target_sensitivity_aggregate.csv`, `results/real_datasets_20260331_151253/rescore/curve_area_aggregate.csv`
        - Development-path narrative numbers: `headline_results.md` files under the append, numeric-remap, teacher-heavy, two-view, and ODE comparison runs listed above

        ## Extracted Numbers by Paper Component

        - Synthetic benchmark table and Figure 2 use exact AUC and target-leaf values from `summary_metrics_aggregate.csv` and curve traces from `tradeoff_curves_aggregate.csv`.
        - The 7-dataset continuous benchmark table uses raw AUC from `continuous_benchmark_full/probability/summary_table.csv`, L98 target leaves from the probability and single-scale rescore CSVs, and staged L98 values from the staged comparison CSVs.
        - The mixed-data extension table uses adult and credit-g L98 values from the one-hot numeric-remap and atlas rescore CSVs.
        - The ablation table uses L98 values from the probability, scalar-gate, branch-union, and staged comparison CSVs.
        - The mechanism table and Figure 5 use feature-family gain-share aggregates and branch-share aggregates from the probability, single-scale, and branch-union runs.

        ## Missing Pieces

        - No completed held-out result directory matching `results/continuous_heldout_pack_*` was found locally.
        - The frozen held-out dataset list is recoverable from `run_continuous_heldout_pack.py`, but the quantitative held-out comparison files (`heldout_comparison.csv`, `heldout_default_decision.json`) are missing.
        - The scalar-gate run contains `loss_gate_lambda` history for a scalar interpolation objective, but no routing-based usage artifact; `gate_usage_by_seed.csv` records only dataset/seed presence, so the paper should not claim expert routing.
        - No statistical significance tests were found in the repo artifacts. The paper draft leaves those as TODO items.
        """
    ).strip()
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


def plot_synthetic_curves() -> None:
    df = read_csv(SYNTHETIC_DIR / "tradeoff_curves_aggregate.csv")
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


def plot_real_curves() -> None:
    prob_df = read_csv(PROBABILITY_DIR / "tradeoff_curves_aggregate.csv")
    single_df = read_csv(SINGLE_SCALE_DIR / "tradeoff_curves_aggregate.csv")
    staged_df = read_csv(STAGED_FULL_DIR / "tradeoff_curves_aggregate.csv")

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


def plot_heldout_placeholder() -> None:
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
    fig.savefig(FIGURES_DIR / "heldout_summary_placeholder.pdf", bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "heldout_summary_placeholder.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_mechanistic_figure() -> None:
    prob_gain = read_csv(PROBABILITY_DIR / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    single_gain = read_csv(SINGLE_SCALE_DIR / "feature_family_gain_share_aggregate.csv").set_index("dataset")
    union_gain = read_csv(BRANCH_UNION_DIR / "feature_family_gain_share_aggregate.csv").set_index("dataset")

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
    ensure_dirs()
    write_artifact_note()
    make_synthetic_summary()
    make_continuous_benchmark_tables()
    make_heldout_placeholder_table()
    make_mixed_extension_table()
    make_ablation_table()
    make_mechanistic_table()
    plot_conceptual_figure()
    plot_synthetic_curves()
    plot_real_curves()
    plot_heldout_placeholder()
    plot_mechanistic_figure()


if __name__ == "__main__":
    main()
