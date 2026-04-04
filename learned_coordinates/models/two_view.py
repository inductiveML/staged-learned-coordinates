from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from learned_coordinates.common import require_xgboost
from learned_coordinates.models.trainer import fit_xgb_classifier


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-logits))


def _rename_feature(feature_name: Any, *, offset: int) -> Any:
    if pd.isna(feature_name):
        return feature_name
    text = str(feature_name)
    if text == "Leaf":
        return text
    if text.startswith("f"):
        try:
            return f"f{int(text[1:]) + offset}"
        except ValueError:
            return text
    return text


@dataclass
class TwoViewRefineArtifacts:
    model: "TwoViewRefineEnsemble"
    prefix_rounds: int
    refinement_rounds: int
    train_view1: np.ndarray
    val_view1: np.ndarray
    test_view1: np.ndarray
    train_view2: np.ndarray
    val_view2: np.ndarray
    test_view2: np.ndarray


class TwoViewRefineEnsemble:
    def __init__(
        self,
        *,
        booster_a: Any,
        booster_b: Any | None,
        raw_numeric_dim: int,
        transformed_dim: int,
    ) -> None:
        self.booster_a = booster_a
        self.booster_b = booster_b
        self.raw_numeric_dim = int(raw_numeric_dim)
        self.transformed_dim = int(transformed_dim)

    @property
    def feature_dim(self) -> int:
        return self.raw_numeric_dim + self.transformed_dim

    def _split_views(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = np.ascontiguousarray(features, dtype=np.float32)
        raw_numeric = features[:, : self.raw_numeric_dim]
        transformed = features[:, self.raw_numeric_dim :]
        if transformed.shape[1] != self.transformed_dim:
            raise ValueError(
                f"Expected transformed view width {self.transformed_dim}, got {transformed.shape[1]}"
            )
        return raw_numeric, transformed

    def _booster_margin(self, booster: Any, features: np.ndarray) -> np.ndarray:
        # Prefer the sklearn wrapper's ndarray path here: on Python 3.14/macOS arm64,
        # manual DMatrix construction can segfault in xgboost 3.2.0 for otherwise-valid arrays.
        return np.asarray(
            booster.predict(np.ascontiguousarray(features, dtype=np.float32), output_margin=True),
            dtype=np.float64,
        )

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        _, transformed = self._split_views(features)
        margin_a = self._booster_margin(self.booster_a, transformed)
        if self.booster_b is None:
            probs = _sigmoid(margin_a)
        else:
            margin_b = self._booster_margin(self.booster_b, features)
            probs = _sigmoid(margin_a + margin_b)
        return np.column_stack([1.0 - probs, probs])

    def staged_predict_proba_sequence(self, features: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        raw_numeric, transformed = self._split_views(features)
        del raw_numeric
        view2 = np.ascontiguousarray(features, dtype=np.float32)

        tree_df_a = self.booster_a.get_booster().trees_to_dataframe()
        leaf_counts_a = (
            tree_df_a.assign(is_leaf=tree_df_a["Feature"].astype(str) == "Leaf")
            .groupby("Tree", sort=True)["is_leaf"]
            .sum()
            .to_numpy(dtype=np.int64)
        )
        probs: list[np.ndarray] = []
        final_margin_a: np.ndarray | None = None
        for round_idx in range(1, len(leaf_counts_a) + 1):
            margin_a = np.asarray(
                self.booster_a.predict(
                    np.ascontiguousarray(transformed, dtype=np.float32),
                    iteration_range=(0, round_idx),
                    output_margin=True,
                ),
                dtype=np.float64,
            )
            final_margin_a = margin_a
            probs.append(_sigmoid(margin_a))

        leaf_counts = list(leaf_counts_a.tolist())
        if self.booster_b is not None:
            tree_df_b = self.booster_b.get_booster().trees_to_dataframe()
            leaf_counts_b = (
                tree_df_b.assign(is_leaf=tree_df_b["Feature"].astype(str) == "Leaf")
                .groupby("Tree", sort=True)["is_leaf"]
                .sum()
                .to_numpy(dtype=np.int64)
            )
            if final_margin_a is None:
                final_margin_a = np.zeros(view2.shape[0], dtype=np.float64)
            for round_idx in range(1, len(leaf_counts_b) + 1):
                margin_b = np.asarray(
                    self.booster_b.predict(view2, iteration_range=(0, round_idx), output_margin=True),
                    dtype=np.float64,
                )
                probs.append(_sigmoid(final_margin_a + margin_b))
            leaf_counts.extend(leaf_counts_b.tolist())
        return probs, np.asarray(leaf_counts, dtype=np.int64)

    def trees_to_dataframe(self) -> pd.DataFrame:
        tree_df_a = self.booster_a.get_booster().trees_to_dataframe().copy()
        tree_df_a["Feature"] = tree_df_a["Feature"].map(lambda name: _rename_feature(name, offset=self.raw_numeric_dim))
        if self.booster_b is None:
            return tree_df_a
        tree_df_b = self.booster_b.get_booster().trees_to_dataframe().copy()
        tree_offset = int(tree_df_a["Tree"].max()) + 1 if not tree_df_a.empty else 0
        tree_df_b["Tree"] = tree_df_b["Tree"].astype(int) + tree_offset
        return pd.concat([tree_df_a, tree_df_b], ignore_index=True)


def _raw_numeric_block(features: np.ndarray, numeric_indices: list[int] | tuple[int, ...] | None) -> np.ndarray:
    if not numeric_indices:
        return np.zeros((features.shape[0], 0), dtype=np.float32)
    return np.ascontiguousarray(features[:, list(numeric_indices)], dtype=np.float32)


def fit_two_view_refine_ensemble(
    *,
    raw_train_features: np.ndarray,
    raw_val_features: np.ndarray,
    raw_test_features: np.ndarray,
    transformed_train_features: np.ndarray,
    transformed_val_features: np.ndarray,
    transformed_test_features: np.ndarray,
    train_labels: np.ndarray,
    numeric_indices: list[int] | tuple[int, ...] | None,
    prefix_rounds: int,
    tree_budget: int,
    tree_depth: int,
    seed: int,
    n_jobs: int,
    learning_rate: float = 0.1,
    tree_method: str = "hist",
) -> TwoViewRefineArtifacts:
    prefix_rounds = int(max(prefix_rounds, 1))
    if prefix_rounds >= int(tree_budget):
        raise ValueError("prefix_rounds must be strictly smaller than tree_budget")
    raw_train_numeric = _raw_numeric_block(raw_train_features, numeric_indices)
    raw_val_numeric = _raw_numeric_block(raw_val_features, numeric_indices)
    raw_test_numeric = _raw_numeric_block(raw_test_features, numeric_indices)

    view1_train = np.ascontiguousarray(transformed_train_features, dtype=np.float32)
    view1_val = np.ascontiguousarray(transformed_val_features, dtype=np.float32)
    view1_test = np.ascontiguousarray(transformed_test_features, dtype=np.float32)

    view2_train = np.ascontiguousarray(np.concatenate([raw_train_numeric, transformed_train_features], axis=1), dtype=np.float32)
    view2_val = np.ascontiguousarray(np.concatenate([raw_val_numeric, transformed_val_features], axis=1), dtype=np.float32)
    view2_test = np.ascontiguousarray(np.concatenate([raw_test_numeric, transformed_test_features], axis=1), dtype=np.float32)

    booster_a = fit_xgb_classifier(
        view1_train,
        train_labels,
        n_estimators=prefix_rounds,
        max_depth=tree_depth,
        seed=seed,
        n_jobs=n_jobs,
        learning_rate=learning_rate,
        tree_method=tree_method,
    )
    refinement_rounds = int(tree_budget - prefix_rounds)
    base_margin_train = np.asarray(
        booster_a.predict(view1_train, output_margin=True),
        dtype=np.float32,
    )
    booster_b = fit_xgb_classifier(
        view2_train,
        train_labels,
        n_estimators=refinement_rounds,
        max_depth=tree_depth,
        seed=seed + 1,
        n_jobs=n_jobs,
        learning_rate=learning_rate,
        base_margin=base_margin_train,
        tree_method=tree_method,
    )
    ensemble = TwoViewRefineEnsemble(
        booster_a=booster_a,
        booster_b=booster_b,
        raw_numeric_dim=raw_train_numeric.shape[1],
        transformed_dim=transformed_train_features.shape[1],
    )
    return TwoViewRefineArtifacts(
        model=ensemble,
        prefix_rounds=prefix_rounds,
        refinement_rounds=refinement_rounds,
        train_view1=view1_train,
        val_view1=view1_val,
        test_view1=view1_test,
        train_view2=view2_train,
        val_view2=view2_val,
        test_view2=view2_test,
    )
