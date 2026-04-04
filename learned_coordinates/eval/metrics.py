from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score


def _safe_probabilities(model: Any, features: np.ndarray) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("Expected binary predict_proba output with two columns")
    return probabilities[:, 1]


def _feature_index_from_name(feature_name: Any) -> int | None:
    if pd.isna(feature_name):
        return None
    text = str(feature_name)
    if text == "Leaf":
        return None
    if text.startswith("f"):
        text = text[1:]
    try:
        return int(text)
    except ValueError:
        return None


def _tree_depths_from_dataframe(tree_df: pd.DataFrame) -> dict[str, int]:
    if tree_df.empty:
        return {}
    rows_by_id = {str(row["ID"]): row for _, row in tree_df.iterrows()}
    root_row = tree_df.loc[tree_df["Node"] == tree_df["Node"].min()].iloc[0]
    root_id = str(root_row["ID"])
    depths = {root_id: 0}
    stack = [root_id]
    while stack:
        current_id = stack.pop()
        current_depth = depths[current_id]
        row = rows_by_id[current_id]
        if str(row["Feature"]) == "Leaf":
            continue
        for column in ("Yes", "No"):
            child = row[column]
            if pd.isna(child):
                continue
            child_id = str(child)
            if child_id not in depths:
                depths[child_id] = current_depth + 1
                stack.append(child_id)
    return depths


def compute_tree_complexity_stats(model: Any, *, feature_dim: int) -> dict[str, float]:
    if hasattr(model, "trees_to_dataframe"):
        tree_df = model.trees_to_dataframe()
    else:
        tree_df = model.get_booster().trees_to_dataframe()
    if tree_df.empty:
        return {
            "total_leaves": 0.0,
            "avg_tree_depth": 0.0,
            "feature_usage_entropy": 0.0,
            "n_split_features": 0.0,
        }

    leaf_mask = tree_df["Feature"].astype(str) == "Leaf"
    total_leaves = float(leaf_mask.sum())

    depth_values: list[int] = []
    for _, per_tree in tree_df.groupby("Tree", sort=True):
        depths = _tree_depths_from_dataframe(per_tree)
        if depths:
            depth_values.append(int(max(depths.values())))
    avg_tree_depth = float(np.mean(depth_values)) if depth_values else 0.0

    split_features = tree_df.loc[~leaf_mask, "Feature"].astype(str)
    if split_features.empty:
        entropy = 0.0
        n_split_features = 0.0
    else:
        counts = split_features.value_counts().sort_index().to_numpy(dtype=np.float64)
        probs = counts / counts.sum()
        raw_entropy = float(-(probs * np.log(probs + 1e-12)).sum())
        normalizer = np.log(max(int(feature_dim), 2))
        entropy = float(raw_entropy / normalizer) if normalizer > 0.0 else 0.0
        n_split_features = float(split_features.nunique())

    return {
        "total_leaves": total_leaves,
        "avg_tree_depth": avg_tree_depth,
        "feature_usage_entropy": entropy,
        "n_split_features": n_split_features,
    }


def compute_feature_family_gain_shares(
    model: Any,
    *,
    feature_families: dict[str, list[int] | tuple[int, ...]],
) -> dict[str, float]:
    if hasattr(model, "trees_to_dataframe"):
        tree_df = model.trees_to_dataframe()
    else:
        tree_df = model.get_booster().trees_to_dataframe()
    split_df = tree_df.loc[tree_df["Feature"].astype(str) != "Leaf"].copy()
    if split_df.empty:
        return {family: 0.0 for family in feature_families}
    split_df["feature_index"] = split_df["Feature"].map(_feature_index_from_name)
    split_df = split_df[split_df["feature_index"].notna()].copy()
    if split_df.empty:
        return {family: 0.0 for family in feature_families}
    split_df["feature_index"] = split_df["feature_index"].astype(int)
    if "Gain" in split_df.columns:
        gain_values = pd.to_numeric(split_df["Gain"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        gain_values = np.ones(split_df.shape[0], dtype=np.float64)
    total_gain = float(gain_values.sum())
    if total_gain <= 0.0:
        return {family: 0.0 for family in feature_families}
    split_df["gain_value"] = gain_values
    shares: dict[str, float] = {}
    for family, indices in feature_families.items():
        if not indices:
            shares[family] = 0.0
            continue
        index_set = {int(index) for index in indices}
        family_gain = float(split_df.loc[split_df["feature_index"].isin(index_set), "gain_value"].sum())
        shares[family] = family_gain / total_gain
    return shares


def compute_staged_auc_curve(
    model: Any,
    features: np.ndarray,
    labels: np.ndarray,
    *,
    regime: str | None = None,
    method: str | None = None,
    target_auc: float | None,
    auc_column_name: str = "test_auc",
) -> tuple[pd.DataFrame, float, float, bool]:
    if hasattr(model, "staged_predict_proba_sequence"):
        probabilities, leaf_counts = model.staged_predict_proba_sequence(features)
        num_rounds = min(len(probabilities), int(len(leaf_counts)))
        curve_rows: list[dict[str, float | int | str]] = []
        cumulative_leaves = 0
        rounds_to_target = float("nan")
        leaves_to_target = float("nan")
        reached_target = False
        for boosting_round in range(1, num_rounds + 1):
            cumulative_leaves += int(leaf_counts[boosting_round - 1])
            staged_probs = np.asarray(probabilities[boosting_round - 1], dtype=np.float64)
            staged_auc = float(roc_auc_score(labels, staged_probs))
            row: dict[str, float | int | str] = {
                "boosting_round": boosting_round,
                "cumulative_leaves": cumulative_leaves,
                auc_column_name: staged_auc,
            }
            if regime is not None:
                row["regime"] = regime
            if method is not None:
                row["method"] = method
            curve_rows.append(row)
            if target_auc is not None and not reached_target and staged_auc >= target_auc:
                rounds_to_target = float(boosting_round)
                leaves_to_target = float(cumulative_leaves)
                reached_target = True
        return pd.DataFrame(curve_rows), rounds_to_target, leaves_to_target, reached_target

    booster = model.get_booster()
    tree_df = booster.trees_to_dataframe()
    leaf_counts = (
        tree_df.assign(is_leaf=tree_df["Feature"].astype(str) == "Leaf")
        .groupby("Tree", sort=True)["is_leaf"]
        .sum()
        .to_numpy(dtype=np.int64)
    )
    num_rounds = min(int(booster.num_boosted_rounds()), int(len(leaf_counts)))
    curve_rows: list[dict[str, float | int | str]] = []
    cumulative_leaves = 0
    rounds_to_target = float("nan")
    leaves_to_target = float("nan")
    reached_target = False
    for boosting_round in range(1, num_rounds + 1):
        cumulative_leaves += int(leaf_counts[boosting_round - 1])
        staged_probs = np.asarray(
            model.predict_proba(
                np.ascontiguousarray(features, dtype=np.float32),
                iteration_range=(0, boosting_round),
            ),
            dtype=np.float64,
        )[:, 1]
        staged_auc = float(roc_auc_score(labels, staged_probs))
        row: dict[str, float | int | str] = {
            "boosting_round": boosting_round,
            "cumulative_leaves": cumulative_leaves,
            auc_column_name: staged_auc,
        }
        if regime is not None:
            row["regime"] = regime
        if method is not None:
            row["method"] = method
        curve_rows.append(row)
        if target_auc is not None and not reached_target and staged_auc >= target_auc:
            rounds_to_target = float(boosting_round)
            leaves_to_target = float(cumulative_leaves)
            reached_target = True
    return pd.DataFrame(curve_rows), rounds_to_target, leaves_to_target, reached_target


def step_curve_area(
    curve_df: pd.DataFrame,
    *,
    auc_column_name: str = "test_auc",
    max_leaves: int | None = None,
) -> float:
    curve_df = curve_df.sort_values("cumulative_leaves")
    if curve_df.empty:
        return float("nan")
    cumulative = curve_df["cumulative_leaves"].to_numpy(dtype=np.float64)
    aucs = curve_df[auc_column_name].to_numpy(dtype=np.float64)
    if cumulative.size == 0:
        return float("nan")
    limit = float(cumulative[-1] if max_leaves is None else min(max_leaves, cumulative[-1]))
    if limit <= 0.0:
        return float("nan")
    area = 0.0
    previous_leaves = 0.0
    for current_leaves, auc_value in zip(cumulative, aucs):
        start = previous_leaves
        end = min(float(current_leaves), limit)
        if end > start:
            area += float(auc_value) * (end - start)
        previous_leaves = float(current_leaves)
        if previous_leaves >= limit:
            break
    return area / limit


def summarize_model_performance(
    model: Any,
    *,
    regime: str,
    method: str,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    feature_dim: int,
    target_auc: float | None,
) -> tuple[dict[str, float | str | bool], pd.DataFrame]:
    test_probs = _safe_probabilities(model, test_features)
    test_auc = float(roc_auc_score(test_labels, test_probs))
    test_accuracy = float(accuracy_score(test_labels, test_probs >= 0.5))
    complexity = compute_tree_complexity_stats(model, feature_dim=feature_dim)
    curve_df, rounds_to_target, leaves_to_target, reached_target = compute_staged_auc_curve(
        model,
        features=test_features,
        labels=test_labels,
        regime=regime,
        method=method,
        target_auc=target_auc,
    )
    summary_row: dict[str, float | str | bool] = {
        "regime": regime,
        "method": method,
        "test_auc": test_auc,
        "test_accuracy": test_accuracy,
        "total_leaves": float(complexity["total_leaves"]),
        "avg_tree_depth": float(complexity["avg_tree_depth"]),
        "rounds_to_95pct_raw_auc": rounds_to_target,
        "target_leaves": leaves_to_target,
        "feature_usage_entropy": float(complexity["feature_usage_entropy"]),
        "n_split_features": float(complexity["n_split_features"]),
        "target_auc": float(target_auc) if target_auc is not None else float("nan"),
        "reached_target": bool(reached_target),
    }
    return summary_row, curve_df
