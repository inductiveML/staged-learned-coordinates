from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from learned_coordinates.common import ensure_dir, save_dataframe

DEFAULT_TARGET_FRACTIONS = (0.95, 0.98, 0.99)
DEFAULT_PREFIX_LEAF_BUDGETS = (16, 32, 64, 128)


def _load_dataframe(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _target_auc_lookup(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = summary_df.groupby(["dataset", "seed"], sort=True)
    for (dataset, seed), group in grouped:
        method_auc = group.set_index("method")["test_auc"].to_dict()
        raw_auc = float(method_auc["raw_xgb"])
        budget_auc = float(method_auc["budget_xgb"]) if "budget_xgb" in method_auc else float("nan")
        best_tree_auc = float(np.nanmax([raw_auc, budget_auc]))
        for anchor_name, anchor_auc in (("raw_xgb", raw_auc), ("best_tree", best_tree_auc)):
            for target_fraction in DEFAULT_TARGET_FRACTIONS:
                rows.append(
                    {
                        "dataset": dataset,
                        "seed": int(seed),
                        "anchor": anchor_name,
                        "target_fraction": float(target_fraction),
                        "anchor_auc": float(anchor_auc),
                        "target_auc": float(target_fraction * anchor_auc),
                    }
                )
    return pd.DataFrame(rows)


def _compute_target_sensitivity(summary_df: pd.DataFrame, tradeoff_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    target_lookup = _target_auc_lookup(summary_df)
    rows: list[dict[str, Any]] = []
    for target_row in target_lookup.itertuples(index=False):
        mask = (tradeoff_df["dataset"] == target_row.dataset) & (tradeoff_df["seed"] == target_row.seed)
        per_seed_curves = tradeoff_df[mask]
        for method, method_curve in per_seed_curves.groupby("method", sort=True):
            method_curve = method_curve.sort_values("boosting_round")
            hit_rows = method_curve[method_curve["test_auc"] >= target_row.target_auc]
            if hit_rows.empty:
                rounds_to_target = float("nan")
                target_leaves = float("nan")
                reached_target = False
            else:
                hit = hit_rows.iloc[0]
                rounds_to_target = float(hit["boosting_round"])
                target_leaves = float(hit["cumulative_leaves"])
                reached_target = True
            rows.append(
                {
                    "dataset": target_row.dataset,
                    "seed": int(target_row.seed),
                    "method": str(method),
                    "anchor": target_row.anchor,
                    "target_fraction": float(target_row.target_fraction),
                    "anchor_auc": float(target_row.anchor_auc),
                    "target_auc": float(target_row.target_auc),
                    "rounds_to_target": rounds_to_target,
                    "target_leaves": target_leaves,
                    "reached_target": bool(reached_target),
                }
            )
    by_seed = pd.DataFrame(rows).sort_values(["dataset", "seed", "anchor", "target_fraction", "method"]).reset_index(drop=True)
    aggregate = by_seed.groupby(["dataset", "method", "anchor", "target_fraction"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        anchor_auc_mean=("anchor_auc", "mean"),
        target_auc_mean=("target_auc", "mean"),
        rounds_to_target_mean=("rounds_to_target", "mean"),
        rounds_to_target_std=("rounds_to_target", "std"),
        target_leaves_mean=("target_leaves", "mean"),
        target_leaves_std=("target_leaves", "std"),
        reached_target_rate=("reached_target", "mean"),
    )
    return by_seed, aggregate.sort_values(["dataset", "anchor", "target_fraction", "method"]).reset_index(drop=True)


def _auc_at_leaf_budget(method_curve: pd.DataFrame, leaf_budget: int) -> float:
    eligible = method_curve[method_curve["cumulative_leaves"] <= leaf_budget]
    if eligible.empty:
        return float("nan")
    return float(eligible.iloc[-1]["test_auc"])


def _step_curve_area(method_curve: pd.DataFrame, *, max_leaves: int | None = None) -> float:
    method_curve = method_curve.sort_values("cumulative_leaves")
    if method_curve.empty:
        return float("nan")
    cumulative = method_curve["cumulative_leaves"].to_numpy(dtype=np.float64)
    aucs = method_curve["test_auc"].to_numpy(dtype=np.float64)
    if max_leaves is None:
        limit = float(cumulative[-1])
    else:
        limit = float(min(max_leaves, cumulative[-1]))
    if limit <= 0.0:
        return float("nan")
    area = 0.0
    previous_leaves = 0.0
    for current_leaves, auc_value in zip(cumulative, aucs):
        start = previous_leaves
        end = float(current_leaves)
        if start >= limit:
            break
        end = min(end, limit)
        if end > start:
            area += float(auc_value) * (end - start)
        previous_leaves = float(current_leaves)
        if previous_leaves >= limit:
            break
    return area / limit


def _compute_prefix_budget_views(tradeoff_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prefix_rows: list[dict[str, Any]] = []
    area_rows: list[dict[str, Any]] = []
    for (dataset, seed, method), method_curve in tradeoff_df.groupby(["dataset", "seed", "method"], sort=True):
        method_curve = method_curve.sort_values("boosting_round")
        for leaf_budget in DEFAULT_PREFIX_LEAF_BUDGETS:
            prefix_rows.append(
                {
                    "dataset": dataset,
                    "seed": int(seed),
                    "method": method,
                    "prefix_leaf_budget": int(leaf_budget),
                    "test_auc_at_budget": _auc_at_leaf_budget(method_curve, leaf_budget),
                }
            )
        area_rows.append(
            {
                "dataset": dataset,
                "seed": int(seed),
                "method": method,
                "mean_auc_over_prefix_leaves_full": _step_curve_area(method_curve, max_leaves=None),
                "mean_auc_over_prefix_leaves_128": _step_curve_area(method_curve, max_leaves=128),
            }
        )
    prefix_by_seed = pd.DataFrame(prefix_rows).sort_values(["dataset", "seed", "prefix_leaf_budget", "method"]).reset_index(drop=True)
    prefix_aggregate = prefix_by_seed.groupby(["dataset", "method", "prefix_leaf_budget"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        test_auc_at_budget_mean=("test_auc_at_budget", "mean"),
        test_auc_at_budget_std=("test_auc_at_budget", "std"),
    )
    area_by_seed = pd.DataFrame(area_rows).sort_values(["dataset", "seed", "method"]).reset_index(drop=True)
    area_aggregate = area_by_seed.groupby(["dataset", "method"], as_index=False).agg(
        n_seeds=("seed", "nunique"),
        mean_auc_over_prefix_leaves_full_mean=("mean_auc_over_prefix_leaves_full", "mean"),
        mean_auc_over_prefix_leaves_full_std=("mean_auc_over_prefix_leaves_full", "std"),
        mean_auc_over_prefix_leaves_128_mean=("mean_auc_over_prefix_leaves_128", "mean"),
        mean_auc_over_prefix_leaves_128_std=("mean_auc_over_prefix_leaves_128", "std"),
    )
    return prefix_by_seed, prefix_aggregate, area_by_seed, area_aggregate


def _build_summary_markdown(
    *,
    run_dir: Path,
    target_aggregate: pd.DataFrame,
    prefix_aggregate: pd.DataFrame,
    area_aggregate: pd.DataFrame,
) -> str:
    lines = [f"# Rescore Summary", "", f"Run: `{run_dir}`", ""]
    lines.append("## 95 / 98 / 99 Target Leaves")
    for dataset in sorted(target_aggregate["dataset"].unique()):
        lines.append(f"### {dataset}")
        subset = target_aggregate[
            (target_aggregate["dataset"] == dataset)
            & (target_aggregate["anchor"].isin(["raw_xgb", "best_tree"]))
            & (target_aggregate["method"].isin(["budget_xgb", "learned_transform", "raw_xgb"]))
        ].sort_values(["anchor", "target_fraction", "method"])
        for row in subset.itertuples(index=False):
            leaves = "n/a" if not np.isfinite(row.target_leaves_mean) else f"{row.target_leaves_mean:.1f}"
            lines.append(
                f"- anchor={row.anchor} frac={row.target_fraction:.2f} method={row.method}: "
                f"target_leaves={leaves}, reached={row.reached_target_rate:.2f}"
            )
    lines.append("")
    lines.append("## AUC At Fixed Leaf Budgets")
    for dataset in sorted(prefix_aggregate["dataset"].unique()):
        lines.append(f"### {dataset}")
        subset = prefix_aggregate[
            (prefix_aggregate["dataset"] == dataset)
            & (prefix_aggregate["method"].isin(["budget_xgb", "learned_transform", "raw_xgb"]))
        ].sort_values(["prefix_leaf_budget", "method"])
        for row in subset.itertuples(index=False):
            auc_text = "n/a" if not np.isfinite(row.test_auc_at_budget_mean) else f"{row.test_auc_at_budget_mean:.4f}"
            lines.append(f"- leaves={int(row.prefix_leaf_budget)} method={row.method}: auc={auc_text}")
    lines.append("")
    lines.append("## Prefix-Leaf Curve Area")
    for dataset in sorted(area_aggregate["dataset"].unique()):
        lines.append(f"### {dataset}")
        subset = area_aggregate[
            (area_aggregate["dataset"] == dataset)
            & (area_aggregate["method"].isin(["budget_xgb", "learned_transform", "raw_xgb"]))
        ].sort_values("method")
        for row in subset.itertuples(index=False):
            lines.append(
                f"- method={row.method}: full={row.mean_auc_over_prefix_leaves_full_mean:.4f}, "
                f"clip128={row.mean_auc_over_prefix_leaves_128_mean:.4f}"
            )
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Rescore an existing learned_coordinates real-data run without retraining.")
    parser.add_argument("--run-dir", type=str, required=True)
    return parser


def run(args: argparse.Namespace) -> dict[str, pd.DataFrame]:
    run_dir = Path(args.run_dir).expanduser().resolve()
    summary_df = _load_dataframe(run_dir / "summary_table_by_seed.csv")
    tradeoff_df = _load_dataframe(run_dir / "tradeoff_curves.csv")
    rescore_dir = run_dir / "rescore"
    ensure_dir(rescore_dir)

    target_by_seed, target_aggregate = _compute_target_sensitivity(summary_df, tradeoff_df)
    prefix_by_seed, prefix_aggregate, area_by_seed, area_aggregate = _compute_prefix_budget_views(tradeoff_df)

    save_dataframe(target_by_seed, rescore_dir / "target_sensitivity_by_seed.csv")
    save_dataframe(target_aggregate, rescore_dir / "target_sensitivity_aggregate.csv")
    save_dataframe(prefix_by_seed, rescore_dir / "prefix_auc_by_seed.csv")
    save_dataframe(prefix_aggregate, rescore_dir / "prefix_auc_aggregate.csv")
    save_dataframe(area_by_seed, rescore_dir / "curve_area_by_seed.csv")
    save_dataframe(area_aggregate, rescore_dir / "curve_area_aggregate.csv")
    (rescore_dir / "rescore_summary.md").write_text(
        _build_summary_markdown(
            run_dir=run_dir,
            target_aggregate=target_aggregate,
            prefix_aggregate=prefix_aggregate,
            area_aggregate=area_aggregate,
        ),
        encoding="utf-8",
    )
    return {
        "target_sensitivity_by_seed": target_by_seed,
        "target_sensitivity_aggregate": target_aggregate,
        "prefix_auc_by_seed": prefix_by_seed,
        "prefix_auc_aggregate": prefix_aggregate,
        "curve_area_by_seed": area_by_seed,
        "curve_area_aggregate": area_aggregate,
    }


def main() -> None:
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
