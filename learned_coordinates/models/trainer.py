from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from learned_coordinates.common import ScriptLogger, require_xgboost, seed_everything
from learned_coordinates.eval.metrics import compute_staged_auc_curve, compute_tree_complexity_stats, step_curve_area
from learned_coordinates.models.surrogate import (
    SurrogateFitArtifacts,
    SurrogateMLP,
    fit_multiscale_margin_surrogate,
    fit_surrogate,
)
from learned_coordinates.models.transform import TransformNet
from learned_coordinates.io_utils import resolve_device


@dataclass
class LearnedCoordinateArtifacts:
    transform_state_dict: dict[str, torch.Tensor]
    best_epoch: int
    best_val_auc: float
    best_val_loss: float
    best_total_leaves: float
    xgb_model: Any
    history: pd.DataFrame
    transformed_train: np.ndarray
    transformed_val: np.ndarray
    transformed_test: np.ndarray
    transform_model: TransformNet
    gate_statistics: dict[str, float | list[float]] | None = None
    loss_gate_lambda: float | None = None


def _resolve_teacher_tree_budget(
    epoch: int,
    *,
    tree_budget: int,
    teacher_round_caps: list[int] | tuple[int, ...] | None,
) -> int:
    if not teacher_round_caps:
        return int(tree_budget)
    index = min(max(epoch - 1, 0), len(teacher_round_caps) - 1)
    return int(min(tree_budget, max(int(teacher_round_caps[index]), 1)))


def _checkpoint_score(
    *,
    checkpoint_metric: str,
    val_auc: float,
    val_curve_area_full: float,
    val_curve_area_128: float,
    checkpoint_curve_max_leaves: int | None,
) -> float:
    if checkpoint_metric == "val_auc":
        return float(val_auc)
    if checkpoint_curve_max_leaves == 128:
        return float(val_curve_area_128)
    return float(val_curve_area_full)


def _first_curve_leaves_at_target(curve_df: pd.DataFrame, *, auc_column_name: str, target_auc: float | None) -> float:
    if target_auc is None or not np.isfinite(target_auc):
        return float("nan")
    if curve_df.empty or auc_column_name not in curve_df.columns:
        return float("nan")
    hit_rows = curve_df[curve_df[auc_column_name] >= float(target_auc)]
    if hit_rows.empty:
        return float("nan")
    return float(hit_rows.iloc[0]["cumulative_leaves"])


def fit_xgb_classifier(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    *,
    n_estimators: int,
    max_depth: int,
    seed: int,
    n_jobs: int,
    learning_rate: float = 0.1,
    base_margin: np.ndarray | None = None,
    tree_method: str = "hist",
) -> Any:
    xgb = require_xgboost()
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=float(learning_rate),
        tree_method=str(tree_method),
        eval_metric="logloss",
        subsample=1.0,
        colsample_bytree=1.0,
        random_state=int(seed),
        n_jobs=int(n_jobs),
        verbosity=0,
    )
    model.fit(
        np.ascontiguousarray(train_features, dtype=np.float32),
        # XGBoost 3.2.0 on Python 3.14/macOS arm64 can segfault in set_label with integer arrays.
        # Binary float32 labels are accepted and avoid the native crash without changing semantics.
        np.ascontiguousarray(train_labels, dtype=np.float32),
        base_margin=None if base_margin is None else np.ascontiguousarray(base_margin, dtype=np.float32),
    )
    return model


def extract_xgb_margins(
    model: Any,
    features: np.ndarray,
    *,
    rounds: list[int] | tuple[int, ...],
) -> np.ndarray:
    total_rounds = int(model.get_booster().num_boosted_rounds())
    feature_array = np.ascontiguousarray(features, dtype=np.float32)
    margin_columns: list[np.ndarray] = []
    for round_cap in rounds:
        capped = max(1, min(int(round_cap), total_rounds))
        margins = np.asarray(
            model.predict(feature_array, iteration_range=(0, capped), output_margin=True),
            dtype=np.float32,
        )
        margin_columns.append(margins.reshape(-1, 1))
    return np.concatenate(margin_columns, axis=1)


def transform_features(
    transform_model: TransformNet,
    features: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    outputs: list[np.ndarray] = []
    transform_model.eval()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(device)
            transformed = transform_model(batch).detach().cpu().numpy()
            outputs.append(np.ascontiguousarray(transformed, dtype=np.float32))
    return np.concatenate(outputs, axis=0)


def _state_dict_to_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().cpu().clone() for name, parameter in model.state_dict().items()}


def _lift_diversity_penalty(lifted_features: torch.Tensor) -> torch.Tensor:
    if lifted_features.shape[1] <= 1:
        return lifted_features.new_zeros(())
    centered = lifted_features - lifted_features.mean(dim=0, keepdim=True)
    normalized = centered / (torch.linalg.norm(centered, dim=0, keepdim=True) + 1e-8)
    cosine = normalized.transpose(0, 1) @ normalized
    eye = torch.eye(cosine.shape[0], device=cosine.device, dtype=cosine.dtype)
    off_diag = cosine - eye
    return off_diag.pow(2).sum() / max(cosine.numel() - cosine.shape[0], 1)


def _gate_balance_penalty(gate_probs: torch.Tensor) -> torch.Tensor:
    if gate_probs.ndim != 2 or gate_probs.shape[1] <= 1:
        return gate_probs.new_zeros(())
    mean_mass = gate_probs.mean(dim=0)
    target = gate_probs.new_full((gate_probs.shape[1],), 1.0 / gate_probs.shape[1])
    return (mean_mass - target).pow(2).sum()


def summarize_gate_usage(
    transform_model: TransformNet,
    features: np.ndarray,
    *,
    device: torch.device,
    batch_size: int,
) -> dict[str, float | list[float]] | None:
    if transform_model.transform_mode != "atlas_numeric_remap":
        return None
    all_probs: list[np.ndarray] = []
    transform_model.eval()
    with torch.no_grad():
        for start in range(0, features.shape[0], batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(features[start : start + batch_size], dtype=np.float32)).to(device)
            gate_probs = transform_model.gate_probabilities(batch)
            if gate_probs is None:
                break
            all_probs.append(gate_probs.detach().cpu().numpy())
    if not all_probs:
        return None
    probs = np.concatenate(all_probs, axis=0).astype(np.float64)
    mean_mass = probs.mean(axis=0)
    entropy = float(-np.mean(np.sum(probs * np.log(probs + 1e-12), axis=1)))
    top1 = np.argmax(probs, axis=1)
    top1_freq = np.bincount(top1, minlength=probs.shape[1]).astype(np.float64) / max(probs.shape[0], 1)
    return {
        "gate_entropy": entropy,
        "gate_top1_entropy": float(-(top1_freq * np.log(top1_freq + 1e-12)).sum()),
        "gate_mean_max_prob": float(np.mean(np.max(probs, axis=1))),
        "gate_expert_mass": mean_mass.tolist(),
        "gate_top1_frequency": top1_freq.tolist(),
    }


def fit_learned_transform(
    *,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    test_features: np.ndarray,
    input_dim: int,
    n_lift: int,
    seed: int,
    tree_budget: int,
    tree_depth: int,
    n_jobs: int,
    alt_epochs: int,
    alt_patience: int,
    surrogate_epochs: int,
    transform_epochs_per_alt: int,
    batch_size: int,
    device: str | torch.device,
    logger: ScriptLogger | None = None,
    transform_hidden_dim: int = 64,
    transform_hidden_layers: int = 2,
    transform_mode: str = "append",
    numeric_indices: list[int] | tuple[int, ...] | None = None,
    atlas_num_experts: int = 4,
    gate_hidden_dim: int = 64,
    gate_hidden_layers: int = 2,
    transform_learning_rate: float = 1e-3,
    surrogate_learning_rate: float = 1e-3,
    xgb_learning_rate: float = 0.1,
    xgb_tree_method: str = "hist",
    weight_l2_penalty: float = 1e-5,
    lifted_l2_penalty: float = 1e-3,
    lift_diversity_penalty: float = 5e-3,
    orthogonality_penalty: float = 0.0,
    gate_balance_penalty: float = 0.0,
    surrogate_mode: str = "probability",
    surrogate_hidden_dim: int = 128,
    surrogate_hidden_layers: int = 2,
    margin_rounds: list[int] | tuple[int, ...] | None = None,
    margin_loss_weights: list[float] | tuple[float, ...] | None = None,
    margin_bce_weight: float = 0.2,
    loss_gate_beta: float = 0.05,
    checkpoint_auc_tolerance: float = 5e-4,
    teacher_round_caps: list[int] | tuple[int, ...] | None = None,
    checkpoint_metric: str = "val_auc",
    checkpoint_curve_max_leaves: int | None = None,
    checkpoint_target_auc: float | None = None,
) -> LearnedCoordinateArtifacts:
    if checkpoint_metric not in {"val_auc", "val_prefix_auc_area"}:
        raise ValueError("checkpoint_metric must be one of {'val_auc', 'val_prefix_auc_area'}")
    if surrogate_mode not in {"probability", "multiscale_margin", "blended_prob_margin"}:
        raise ValueError("surrogate_mode must be one of {'probability', 'multiscale_margin', 'blended_prob_margin'}")
    if surrogate_mode in {"multiscale_margin", "blended_prob_margin"}:
        if not margin_rounds:
            raise ValueError("margin_rounds must be provided for multiscale_margin mode")
        if not margin_loss_weights or len(margin_loss_weights) != len(margin_rounds):
            raise ValueError("margin_loss_weights must match margin_rounds for multiscale_margin mode")
    seed_everything(seed)
    device_obj = resolve_device(device) if isinstance(device, str) else device

    transform_model = TransformNet(
        input_dim=input_dim,
        hidden_dim=transform_hidden_dim,
        n_hidden_layers=transform_hidden_layers,
        n_lift=n_lift,
        transform_mode=transform_mode,
        numeric_indices=numeric_indices,
        atlas_num_experts=atlas_num_experts,
        gate_hidden_dim=gate_hidden_dim,
        gate_hidden_layers=gate_hidden_layers,
    ).to(device_obj)
    loss_gate_logit: torch.nn.Parameter | None = None
    optimizer_parameters: list[torch.nn.Parameter] = list(transform_model.parameters())
    if surrogate_mode == "blended_prob_margin":
        loss_gate_logit = torch.nn.Parameter(torch.zeros((), device=device_obj))
        optimizer_parameters.append(loss_gate_logit)
    transform_optimizer = torch.optim.Adam(optimizer_parameters, lr=transform_learning_rate)
    history_rows: list[dict[str, float | int]] = []
    epoch_candidates: list[dict[str, Any]] = []
    running_best_primary_score = float("-inf")
    epochs_without_improvement = 0

    for epoch in range(1, alt_epochs + 1):
        transformed_train = transform_features(transform_model, train_features, device=device_obj, batch_size=batch_size)
        transformed_val = transform_features(transform_model, val_features, device=device_obj, batch_size=batch_size)
        teacher_tree_budget = _resolve_teacher_tree_budget(
            epoch,
            tree_budget=tree_budget,
            teacher_round_caps=teacher_round_caps,
        )

        xgb_model = fit_xgb_classifier(
            transformed_train,
            train_labels,
            n_estimators=teacher_tree_budget,
            max_depth=tree_depth,
            seed=seed + epoch,
            n_jobs=n_jobs,
            learning_rate=xgb_learning_rate,
            tree_method=xgb_tree_method,
        )
        val_probs = np.asarray(xgb_model.predict_proba(transformed_val), dtype=np.float64)[:, 1]
        val_auc = float(roc_auc_score(val_labels, val_probs))
        val_loss = float(log_loss(val_labels, val_probs, labels=[0, 1]))
        complexity = compute_tree_complexity_stats(xgb_model, feature_dim=transformed_train.shape[1])
        val_curve_df, _, _, _ = compute_staged_auc_curve(
            xgb_model,
            features=transformed_val,
            labels=val_labels,
            regime=None,
            method=None,
            target_auc=None,
            auc_column_name="val_auc",
        )
        val_curve_area_full = step_curve_area(val_curve_df, auc_column_name="val_auc", max_leaves=None)
        val_curve_area_128 = step_curve_area(val_curve_df, auc_column_name="val_auc", max_leaves=128)
        val_target_leaves = _first_curve_leaves_at_target(
            val_curve_df,
            auc_column_name="val_auc",
            target_auc=checkpoint_target_auc,
        )
        primary_score = _checkpoint_score(
            checkpoint_metric=checkpoint_metric,
            val_auc=val_auc,
            val_curve_area_full=val_curve_area_full,
            val_curve_area_128=val_curve_area_128,
            checkpoint_curve_max_leaves=checkpoint_curve_max_leaves,
        )

        if primary_score > running_best_primary_score + 1e-6:
            running_best_primary_score = primary_score
            epochs_without_improvement = 0
            if logger is not None:
                logger.log(
                    f"New best learned-transform epoch={epoch} teacher_budget={teacher_tree_budget} "
                    f"metric={checkpoint_metric} score={primary_score:.4f} val_auc={val_auc:.4f} "
                    f"val_loss={val_loss:.4f} leaves={complexity['total_leaves']:.0f}"
                )
        else:
            epochs_without_improvement += 1

        epoch_candidates.append(
            {
                "epoch": epoch,
                "teacher_tree_budget": teacher_tree_budget,
                "checkpoint_score": primary_score,
                "val_auc": val_auc,
                "val_loss": val_loss,
                "val_curve_area_full": val_curve_area_full,
                "val_curve_area_128": val_curve_area_128,
                "val_target_leaves": val_target_leaves,
                "total_leaves": float(complexity["total_leaves"]),
                "state_dict": _state_dict_to_cpu(transform_model),
                "xgb_model": xgb_model,
                "loss_gate_lambda": float(torch.sigmoid(loss_gate_logit).detach().item()) if loss_gate_logit is not None else float("nan"),
            }
        )

        if surrogate_mode == "multiscale_margin":
            margin_targets = extract_xgb_margins(
                xgb_model,
                transformed_train,
                rounds=margin_rounds or (),
            )
            train_dataset = TensorDataset(
                torch.from_numpy(np.ascontiguousarray(train_features, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(train_labels, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(margin_targets, dtype=np.float32)),
            )
            surrogate = SurrogateMLP(
                input_dim=transformed_train.shape[1],
                hidden_dim=surrogate_hidden_dim,
                n_hidden_layers=surrogate_hidden_layers,
                output_dim=len(margin_rounds or ()),
            ).to(device_obj)
            surrogate_artifacts = fit_multiscale_margin_surrogate(
                surrogate,
                transformed_train,
                margin_targets,
                train_labels,
                margin_weights=margin_loss_weights or (),
                bce_weight=margin_bce_weight,
                epochs=surrogate_epochs,
                batch_size=batch_size,
                device=device_obj,
                learning_rate=surrogate_learning_rate,
            )
        elif surrogate_mode == "probability":
            train_dataset = TensorDataset(
                torch.from_numpy(np.ascontiguousarray(train_features, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(train_labels, dtype=np.float32)),
            )
            surrogate = SurrogateMLP(
                input_dim=transformed_train.shape[1],
                hidden_dim=surrogate_hidden_dim,
                n_hidden_layers=surrogate_hidden_layers,
                output_dim=1,
            ).to(device_obj)
            surrogate_artifacts = fit_surrogate(
                surrogate,
                transformed_train,
                np.asarray(xgb_model.predict_proba(transformed_train), dtype=np.float32)[:, 1],
                epochs=surrogate_epochs,
                batch_size=batch_size,
                device=device_obj,
                learning_rate=surrogate_learning_rate,
            )
        else:
            margin_targets = extract_xgb_margins(
                xgb_model,
                transformed_train,
                rounds=margin_rounds or (),
            )
            probability_surrogate = SurrogateMLP(
                input_dim=transformed_train.shape[1],
                hidden_dim=surrogate_hidden_dim,
                n_hidden_layers=surrogate_hidden_layers,
                output_dim=1,
            ).to(device_obj)
            probability_artifacts = fit_surrogate(
                probability_surrogate,
                transformed_train,
                np.asarray(xgb_model.predict_proba(transformed_train), dtype=np.float32)[:, 1],
                epochs=surrogate_epochs,
                batch_size=batch_size,
                device=device_obj,
                learning_rate=surrogate_learning_rate,
            )
            teacher_surrogate = SurrogateMLP(
                input_dim=transformed_train.shape[1],
                hidden_dim=surrogate_hidden_dim,
                n_hidden_layers=surrogate_hidden_layers,
                output_dim=len(margin_rounds or ()),
            ).to(device_obj)
            teacher_artifacts = fit_multiscale_margin_surrogate(
                teacher_surrogate,
                transformed_train,
                margin_targets,
                train_labels,
                margin_weights=margin_loss_weights or (),
                bce_weight=margin_bce_weight,
                epochs=surrogate_epochs,
                batch_size=batch_size,
                device=device_obj,
                learning_rate=surrogate_learning_rate,
            )
            train_dataset = TensorDataset(
                torch.from_numpy(np.ascontiguousarray(train_features, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(train_labels, dtype=np.float32)),
                torch.from_numpy(np.ascontiguousarray(margin_targets, dtype=np.float32)),
            )
            surrogate = probability_surrogate
            surrogate_artifacts = SurrogateFitArtifacts(
                history=pd.DataFrame(),
                final_loss=float(probability_artifacts.final_loss + teacher_artifacts.final_loss),
            )
            surrogate.eval()
            for parameter in probability_surrogate.parameters():
                parameter.requires_grad_(False)
            teacher_surrogate.eval()
            for parameter in teacher_surrogate.parameters():
                parameter.requires_grad_(False)
            data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
            train_loss_running = 0.0
            train_items = 0
            diversity_running = 0.0
            gate_balance_running = 0.0
            gate_entropy_running = 0.0
            gate_max_prob_running = 0.0
            probability_running = 0.0
            teacher_running = 0.0
            mix_running = 0.0
            transform_model.train()
            margin_weight_tensor = torch.tensor(margin_loss_weights, dtype=torch.float32, device=device_obj)
            for _ in range(transform_epochs_per_alt):
                for batch_payload in data_loader:
                    batch_features = batch_payload[0].to(device_obj)
                    batch_labels = batch_payload[1].to(device_obj)
                    batch_margin_targets = batch_payload[2].to(device_obj)
                    transform_optimizer.zero_grad(set_to_none=True)
                    transformed_batch, aux = transform_model.forward_with_aux(batch_features)
                    prob_logits = probability_surrogate(transformed_batch).squeeze(-1)
                    prob_loss = torch.nn.functional.binary_cross_entropy_with_logits(prob_logits, batch_labels)
                    teacher_margins = teacher_surrogate(transformed_batch)
                    mse_terms = (teacher_margins - batch_margin_targets).pow(2).mean(dim=0)
                    teacher_loss = (mse_terms * margin_weight_tensor.to(dtype=teacher_margins.dtype)).sum()
                    teacher_loss = teacher_loss + float(margin_bce_weight) * torch.nn.functional.binary_cross_entropy_with_logits(
                        teacher_margins[:, -1],
                        batch_labels,
                    )
                    lambda_prob = torch.sigmoid(loss_gate_logit)
                    mix_penalty = float(loss_gate_beta) * lambda_prob * (1.0 - lambda_prob)
                    clf_loss = lambda_prob * prob_loss + (1.0 - lambda_prob) * teacher_loss + mix_penalty
                    param_penalty = sum(parameter.pow(2).mean() for parameter in transform_model.parameters())
                    lifted_penalty = transformed_batch[:, input_dim:].pow(2).mean()
                    diversity_penalty = _lift_diversity_penalty(transformed_batch[:, input_dim:])
                    orth_penalty = transform_model.orthogonality_penalty()
                    gate_probs = aux.get("gate_probs")
                    if gate_probs is None:
                        gate_balance = transformed_batch.new_zeros(())
                        gate_entropy = transformed_batch.new_zeros(())
                        gate_max_prob = transformed_batch.new_zeros(())
                    else:
                        gate_balance = _gate_balance_penalty(gate_probs)
                        gate_entropy = -torch.mean(torch.sum(gate_probs * torch.log(gate_probs + 1e-12), dim=1))
                        gate_max_prob = torch.mean(torch.max(gate_probs, dim=1).values)
                    total_loss = (
                        clf_loss
                        + weight_l2_penalty * param_penalty
                        + lifted_l2_penalty * lifted_penalty
                        + lift_diversity_penalty * diversity_penalty
                        + orthogonality_penalty * orth_penalty
                        + gate_balance_penalty * gate_balance
                    )
                    total_loss.backward()
                    transform_optimizer.step()
                    batch_size_actual = batch_features.shape[0]
                    train_loss_running += float(total_loss.detach().item()) * batch_size_actual
                    diversity_running += float(diversity_penalty.detach().item()) * batch_size_actual
                    gate_balance_running += float(gate_balance.detach().item()) * batch_size_actual
                    gate_entropy_running += float(gate_entropy.detach().item()) * batch_size_actual
                    gate_max_prob_running += float(gate_max_prob.detach().item()) * batch_size_actual
                    probability_running += float(prob_loss.detach().item()) * batch_size_actual
                    teacher_running += float(teacher_loss.detach().item()) * batch_size_actual
                    mix_running += float(mix_penalty.detach().item()) * batch_size_actual
                    train_items += batch_size_actual

            train_loss = train_loss_running / max(train_items, 1)
            avg_diversity_penalty = diversity_running / max(train_items, 1)
            avg_gate_balance_penalty = gate_balance_running / max(train_items, 1)
            avg_gate_entropy = gate_entropy_running / max(train_items, 1)
            avg_gate_max_prob = gate_max_prob_running / max(train_items, 1)
            avg_probability_loss = probability_running / max(train_items, 1)
            avg_teacher_loss = teacher_running / max(train_items, 1)
            avg_mix_penalty = mix_running / max(train_items, 1)
            current_lambda = float(torch.sigmoid(loss_gate_logit).detach().item())
            history_rows.append(
                {
                    "epoch": epoch,
                    "teacher_tree_budget": teacher_tree_budget,
                    "checkpoint_score": primary_score,
                    "val_auc": val_auc,
                    "val_loss": val_loss,
                    "val_curve_area_full": val_curve_area_full,
                    "val_curve_area_128": val_curve_area_128,
                    "val_target_leaves": val_target_leaves,
                    "train_objective": train_loss,
                    "surrogate_loss": float(surrogate_artifacts.final_loss),
                    "probability_loss_component": avg_probability_loss,
                    "teacher_loss_component": avg_teacher_loss,
                    "loss_gate_mixing_penalty": avg_mix_penalty,
                    "loss_gate_lambda": current_lambda,
                    "total_leaves": float(complexity["total_leaves"]),
                    "avg_tree_depth": float(complexity["avg_tree_depth"]),
                    "diversity_penalty": avg_diversity_penalty,
                    "orthogonality_penalty": float(transform_model.orthogonality_penalty().detach().item()),
                    "gate_balance_penalty": avg_gate_balance_penalty,
                    "gate_entropy": avg_gate_entropy,
                    "gate_mean_max_prob": avg_gate_max_prob,
                    "surrogate_mode": 2,
                    "feature_usage_entropy": float(complexity["feature_usage_entropy"]),
                    "n_split_features": float(complexity["n_split_features"]),
                }
            )
            if logger is not None:
                logger.log(
                    f"Learned-transform epoch={epoch} teacher_budget={teacher_tree_budget} "
                    f"val_auc={val_auc:.4f} val_loss={val_loss:.4f} "
                    f"val_curve_area_full={val_curve_area_full:.4f} val_curve_area_128={val_curve_area_128:.4f} "
                    f"surrogate_loss={surrogate_artifacts.final_loss:.4f} train_objective={train_loss:.4f} "
                    f"loss_gate_lambda={current_lambda:.4f}"
                )
            if epochs_without_improvement >= alt_patience:
                if logger is not None:
                    logger.log(f"Early stopping learned transform after epoch {epoch}")
                break
            continue
        surrogate.eval()
        for parameter in surrogate.parameters():
            parameter.requires_grad_(False)

        data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        train_loss_running = 0.0
        train_items = 0
        diversity_running = 0.0
        gate_balance_running = 0.0
        gate_entropy_running = 0.0
        gate_max_prob_running = 0.0
        transform_model.train()
        for _ in range(transform_epochs_per_alt):
            for batch_payload in data_loader:
                batch_features = batch_payload[0].to(device_obj)
                batch_labels = batch_payload[1].to(device_obj)
                batch_margin_targets = batch_payload[2].to(device_obj) if surrogate_mode == "multiscale_margin" else None
                transform_optimizer.zero_grad(set_to_none=True)
                transformed_batch, aux = transform_model.forward_with_aux(batch_features)
                surrogate_outputs = surrogate(transformed_batch)
                if surrogate_mode == "multiscale_margin":
                    if batch_margin_targets is None:
                        raise RuntimeError("Missing batch margin targets for multiscale_margin mode")
                    predicted_margins = surrogate_outputs
                    mse_terms = (predicted_margins - batch_margin_targets).pow(2).mean(dim=0)
                    clf_loss = (
                        mse_terms * torch.tensor(margin_loss_weights, dtype=predicted_margins.dtype, device=device_obj)
                    ).sum()
                    clf_loss = clf_loss + float(margin_bce_weight) * torch.nn.functional.binary_cross_entropy_with_logits(
                        predicted_margins[:, -1],
                        batch_labels,
                    )
                else:
                    surrogate_logits = surrogate_outputs.squeeze(-1)
                    clf_loss = torch.nn.functional.binary_cross_entropy_with_logits(surrogate_logits, batch_labels)
                param_penalty = sum(parameter.pow(2).mean() for parameter in transform_model.parameters())
                lifted_penalty = transformed_batch[:, input_dim:].pow(2).mean()
                diversity_penalty = _lift_diversity_penalty(transformed_batch[:, input_dim:])
                orth_penalty = transform_model.orthogonality_penalty()
                gate_probs = aux.get("gate_probs")
                if gate_probs is None:
                    gate_balance = transformed_batch.new_zeros(())
                    gate_entropy = transformed_batch.new_zeros(())
                    gate_max_prob = transformed_batch.new_zeros(())
                else:
                    gate_balance = _gate_balance_penalty(gate_probs)
                    gate_entropy = -torch.mean(torch.sum(gate_probs * torch.log(gate_probs + 1e-12), dim=1))
                    gate_max_prob = torch.mean(torch.max(gate_probs, dim=1).values)
                total_loss = (
                    clf_loss
                    + weight_l2_penalty * param_penalty
                    + lifted_l2_penalty * lifted_penalty
                    + lift_diversity_penalty * diversity_penalty
                    + orthogonality_penalty * orth_penalty
                    + gate_balance_penalty * gate_balance
                )
                total_loss.backward()
                transform_optimizer.step()
                batch_size_actual = batch_features.shape[0]
                train_loss_running += float(total_loss.detach().item()) * batch_size_actual
                diversity_running += float(diversity_penalty.detach().item()) * batch_size_actual
                gate_balance_running += float(gate_balance.detach().item()) * batch_size_actual
                gate_entropy_running += float(gate_entropy.detach().item()) * batch_size_actual
                gate_max_prob_running += float(gate_max_prob.detach().item()) * batch_size_actual
                train_items += batch_size_actual

        train_loss = train_loss_running / max(train_items, 1)
        avg_diversity_penalty = diversity_running / max(train_items, 1)
        avg_gate_balance_penalty = gate_balance_running / max(train_items, 1)
        avg_gate_entropy = gate_entropy_running / max(train_items, 1)
        avg_gate_max_prob = gate_max_prob_running / max(train_items, 1)
        history_rows.append(
            {
                "epoch": epoch,
                "teacher_tree_budget": teacher_tree_budget,
                "checkpoint_score": primary_score,
                "val_auc": val_auc,
                "val_loss": val_loss,
                "val_curve_area_full": val_curve_area_full,
                "val_curve_area_128": val_curve_area_128,
                "val_target_leaves": val_target_leaves,
                "train_objective": train_loss,
                "surrogate_loss": float(surrogate_artifacts.final_loss),
                "total_leaves": float(complexity["total_leaves"]),
                "avg_tree_depth": float(complexity["avg_tree_depth"]),
                "diversity_penalty": avg_diversity_penalty,
                "orthogonality_penalty": float(transform_model.orthogonality_penalty().detach().item()),
                "gate_balance_penalty": avg_gate_balance_penalty,
                "gate_entropy": avg_gate_entropy,
                "gate_mean_max_prob": avg_gate_max_prob,
                "surrogate_mode": 1 if surrogate_mode == "multiscale_margin" else 0,
                "loss_gate_lambda": float(torch.sigmoid(loss_gate_logit).detach().item()) if loss_gate_logit is not None else float("nan"),
                "feature_usage_entropy": float(complexity["feature_usage_entropy"]),
                "n_split_features": float(complexity["n_split_features"]),
            }
        )
        if logger is not None:
            logger.log(
                f"Learned-transform epoch={epoch} teacher_budget={teacher_tree_budget} "
                f"val_auc={val_auc:.4f} val_loss={val_loss:.4f} "
                f"val_curve_area_full={val_curve_area_full:.4f} val_curve_area_128={val_curve_area_128:.4f} "
                f"surrogate_loss={surrogate_artifacts.final_loss:.4f} train_objective={train_loss:.4f}"
            )
        if epochs_without_improvement >= alt_patience:
            if logger is not None:
                logger.log(f"Early stopping learned transform after epoch {epoch}")
            break

    if not epoch_candidates:
        raise RuntimeError("Failed to fit learned transform; no XGBoost model was produced")

    if checkpoint_metric == "val_prefix_auc_area":
        best_checkpoint_score = max(float(candidate["checkpoint_score"]) for candidate in epoch_candidates)
        eligible_candidates = [
            candidate
            for candidate in epoch_candidates
            if float(candidate["checkpoint_score"]) >= best_checkpoint_score - checkpoint_auc_tolerance
        ]
        best_candidate = min(
            eligible_candidates,
            key=lambda candidate: (
                -float(candidate["val_auc"]),
                float(candidate["val_target_leaves"])
                if np.isfinite(float(candidate["val_target_leaves"]))
                else float("inf"),
                float(candidate["total_leaves"]),
                int(candidate["epoch"]),
            ),
        )
        best_val_auc = float(best_candidate["val_auc"])
    else:
        best_val_auc = max(float(candidate["val_auc"]) for candidate in epoch_candidates)
        best_checkpoint_score = best_val_auc
        eligible_candidates = [
            candidate
            for candidate in epoch_candidates
            if float(candidate["val_auc"]) >= best_val_auc - checkpoint_auc_tolerance
        ]
        best_candidate = min(
            eligible_candidates,
            key=lambda candidate: (
                float(candidate["total_leaves"]),
                float(candidate["val_loss"]),
                int(candidate["epoch"]),
            ),
        )
    best_epoch = int(best_candidate["epoch"])
    best_state_dict = best_candidate["state_dict"]
    best_val_loss = float(best_candidate["val_loss"])
    best_total_leaves = float(best_candidate["total_leaves"])
    if logger is not None:
        logger.log(
            f"Selected checkpoint epoch={best_epoch} teacher_budget={int(best_candidate['teacher_tree_budget'])} "
            f"metric={checkpoint_metric} best_score={best_checkpoint_score:.4f} "
            f"selected_val_auc={float(best_candidate['val_auc']):.4f} "
            f"selected_val_target_leaves={float(best_candidate['val_target_leaves']):.0f} "
            f"selected_leaves={best_total_leaves:.0f} tolerance={checkpoint_auc_tolerance:.1e}"
            + (
                f" loss_gate_lambda={float(best_candidate['loss_gate_lambda']):.4f}"
                if np.isfinite(float(best_candidate["loss_gate_lambda"]))
                else ""
            )
        )

    history_df = pd.DataFrame(history_rows)
    if not history_df.empty:
        history_df["selected_epoch"] = history_df["epoch"].eq(best_epoch).astype(int)
        if checkpoint_metric == "val_prefix_auc_area":
            history_df["within_auc_tolerance"] = history_df["checkpoint_score"].ge(best_checkpoint_score - checkpoint_auc_tolerance).astype(int)
        else:
            history_df["within_auc_tolerance"] = history_df["val_auc"].ge(best_val_auc - checkpoint_auc_tolerance).astype(int)

    best_transform = TransformNet(
        input_dim=input_dim,
        hidden_dim=transform_hidden_dim,
        n_hidden_layers=transform_hidden_layers,
        n_lift=n_lift,
        transform_mode=transform_mode,
        numeric_indices=numeric_indices,
        atlas_num_experts=atlas_num_experts,
        gate_hidden_dim=gate_hidden_dim,
        gate_hidden_layers=gate_hidden_layers,
    ).to(device_obj)
    best_transform.load_state_dict(best_state_dict, strict=True)
    best_transform.eval()

    best_transformed_train = transform_features(best_transform, train_features, device=device_obj, batch_size=batch_size)
    best_transformed_val = transform_features(best_transform, val_features, device=device_obj, batch_size=batch_size)
    best_transformed_test = transform_features(best_transform, test_features, device=device_obj, batch_size=batch_size)
    if teacher_round_caps:
        best_xgb_model = fit_xgb_classifier(
            best_transformed_train,
            train_labels,
            n_estimators=tree_budget,
            max_depth=tree_depth,
            seed=seed + 10_000 + best_epoch,
            n_jobs=n_jobs,
            learning_rate=xgb_learning_rate,
            tree_method=xgb_tree_method,
        )
        if logger is not None:
            refit_val_probs = np.asarray(best_xgb_model.predict_proba(best_transformed_val), dtype=np.float64)[:, 1]
            refit_val_auc = float(roc_auc_score(val_labels, refit_val_probs))
            logger.log(
                f"Refit full-budget booster after curriculum selection epoch={best_epoch} "
                f"tree_budget={tree_budget} val_auc={refit_val_auc:.4f}"
            )
    else:
        best_xgb_model = best_candidate["xgb_model"]

    gate_stats = summarize_gate_usage(
        best_transform,
        test_features,
        device=device_obj,
        batch_size=batch_size,
    )

    return LearnedCoordinateArtifacts(
        transform_state_dict=best_state_dict,
        best_epoch=best_epoch,
        best_val_auc=best_val_auc,
        best_val_loss=best_val_loss,
        best_total_leaves=best_total_leaves,
        xgb_model=best_xgb_model,
        history=history_df,
        transformed_train=best_transformed_train,
        transformed_val=best_transformed_val,
        transformed_test=best_transformed_test,
        transform_model=best_transform,
        gate_statistics=gate_stats,
        loss_gate_lambda=float(best_candidate["loss_gate_lambda"]) if np.isfinite(float(best_candidate["loss_gate_lambda"])) else None,
    )
