from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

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
class StagedDualBranchArtifacts:
    model: "StagedDualBranchEnsemble"
    phase1_rounds: int
    phase2_rounds: int
    train_view1: np.ndarray
    test_view1: np.ndarray
    train_view2: np.ndarray
    test_view2: np.ndarray


class StagedDualBranchEnsemble:
    def __init__(
        self,
        *,
        booster_a: Any,
        booster_b: Any | None,
        view1_dim: int,
        view2_dim: int,
    ) -> None:
        self.booster_a = booster_a
        self.booster_b = booster_b
        self.view1_dim = int(view1_dim)
        self.view2_dim = int(view2_dim)

    @property
    def feature_dim(self) -> int:
        return self.view1_dim + self.view2_dim

    def _split_views(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        features = np.ascontiguousarray(features, dtype=np.float32)
        view1 = features[:, : self.view1_dim]
        view2 = features[:, self.view1_dim :]
        if view2.shape[1] != self.view2_dim:
            raise ValueError(f"Expected phase-2 view width {self.view2_dim}, got {view2.shape[1]}")
        return view1, view2

    def _booster_margin(self, booster: Any, features: np.ndarray, *, iteration_range: tuple[int, int] | None = None) -> np.ndarray:
        kwargs: dict[str, Any] = {"output_margin": True}
        if iteration_range is not None:
            kwargs["iteration_range"] = iteration_range
        return np.asarray(
            booster.predict(np.ascontiguousarray(features, dtype=np.float32), **kwargs),
            dtype=np.float64,
        )

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        view1, view2 = self._split_views(features)
        margin_a = self._booster_margin(self.booster_a, view1)
        if self.booster_b is None:
            probs = _sigmoid(margin_a)
        else:
            margin_b = self._booster_margin(self.booster_b, view2)
            probs = _sigmoid(margin_a + margin_b)
        return np.column_stack([1.0 - probs, probs])

    def staged_predict_proba_sequence(self, features: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        view1, view2 = self._split_views(features)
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
            margin_a = self._booster_margin(self.booster_a, view1, iteration_range=(0, round_idx))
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
                margin_b = self._booster_margin(self.booster_b, view2, iteration_range=(0, round_idx))
                probs.append(_sigmoid(final_margin_a + margin_b))
            leaf_counts.extend(leaf_counts_b.tolist())
        return probs, np.asarray(leaf_counts, dtype=np.int64)

    def trees_to_dataframe(self) -> pd.DataFrame:
        tree_df_a = self.booster_a.get_booster().trees_to_dataframe().copy()
        if self.booster_b is None:
            return tree_df_a
        tree_df_b = self.booster_b.get_booster().trees_to_dataframe().copy()
        tree_df_b["Feature"] = tree_df_b["Feature"].map(lambda name: _rename_feature(name, offset=self.view1_dim))
        tree_offset = int(tree_df_a["Tree"].max()) + 1 if not tree_df_a.empty else 0
        tree_df_b["Tree"] = tree_df_b["Tree"].astype(int) + tree_offset
        return pd.concat([tree_df_a, tree_df_b], ignore_index=True)


def fit_staged_dual_branch_ensemble(
    *,
    phase1_train_features: np.ndarray,
    phase1_test_features: np.ndarray,
    phase2_train_features: np.ndarray,
    phase2_test_features: np.ndarray,
    train_labels: np.ndarray,
    phase1_rounds: int,
    tree_budget: int,
    tree_depth: int,
    seed: int,
    n_jobs: int,
    learning_rate: float = 0.1,
    tree_method: str = "hist",
) -> StagedDualBranchArtifacts:
    phase1_rounds = int(max(phase1_rounds, 1))
    if phase1_rounds >= int(tree_budget):
        raise ValueError("phase1_rounds must be strictly smaller than tree_budget")

    view1_train = np.ascontiguousarray(phase1_train_features, dtype=np.float32)
    view1_test = np.ascontiguousarray(phase1_test_features, dtype=np.float32)
    view2_train = np.ascontiguousarray(phase2_train_features, dtype=np.float32)
    view2_test = np.ascontiguousarray(phase2_test_features, dtype=np.float32)

    booster_a = fit_xgb_classifier(
        view1_train,
        train_labels,
        n_estimators=phase1_rounds,
        max_depth=tree_depth,
        seed=seed,
        n_jobs=n_jobs,
        learning_rate=learning_rate,
        tree_method=tree_method,
    )
    phase2_rounds = int(tree_budget - phase1_rounds)
    base_margin_train = np.asarray(
        booster_a.predict(view1_train, output_margin=True),
        dtype=np.float32,
    )
    booster_b = fit_xgb_classifier(
        view2_train,
        train_labels,
        n_estimators=phase2_rounds,
        max_depth=tree_depth,
        seed=seed + 1,
        n_jobs=n_jobs,
        learning_rate=learning_rate,
        base_margin=base_margin_train,
        tree_method=tree_method,
    )
    ensemble = StagedDualBranchEnsemble(
        booster_a=booster_a,
        booster_b=booster_b,
        view1_dim=view1_train.shape[1],
        view2_dim=view2_train.shape[1],
    )
    return StagedDualBranchArtifacts(
        model=ensemble,
        phase1_rounds=phase1_rounds,
        phase2_rounds=phase2_rounds,
        train_view1=view1_train,
        test_view1=view1_test,
        train_view2=view2_train,
        test_view2=view2_test,
    )
