from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class SurrogateMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        n_hidden_layers: int = 2,
        output_dim: int = 1,
    ) -> None:
        super().__init__()
        if n_hidden_layers < 1:
            raise ValueError("n_hidden_layers must be >= 1")
        layers: list[nn.Module] = []
        current_dim = int(input_dim)
        for _ in range(n_hidden_layers):
            layers.append(nn.Linear(current_dim, hidden_dim))
            layers.append(nn.GELU())
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


@dataclass
class SurrogateFitArtifacts:
    history: pd.DataFrame
    final_loss: float


def fit_surrogate(
    surrogate: SurrogateMLP,
    train_features: np.ndarray,
    soft_targets: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    device: torch.device,
    learning_rate: float = 1e-3,
) -> SurrogateFitArtifacts:
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(train_features, dtype=np.float32)),
        torch.from_numpy(np.ascontiguousarray(soft_targets, dtype=np.float32)).unsqueeze(-1),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(surrogate.parameters(), lr=learning_rate)
    history_rows: list[dict[str, float]] = []
    final_loss = float("nan")
    surrogate.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        running_items = 0
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = surrogate(batch_features)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch_targets)
            loss.backward()
            optimizer.step()
            batch_size_actual = batch_features.shape[0]
            running_loss += float(loss.detach().item()) * batch_size_actual
            running_items += batch_size_actual
        final_loss = running_loss / max(running_items, 1)
        history_rows.append({"surrogate_epoch": epoch, "surrogate_loss": final_loss})
    surrogate.eval()
    return SurrogateFitArtifacts(history=pd.DataFrame(history_rows), final_loss=final_loss)


def fit_multiscale_margin_surrogate(
    surrogate: SurrogateMLP,
    train_features: np.ndarray,
    margin_targets: np.ndarray,
    labels: np.ndarray,
    *,
    margin_weights: list[float] | tuple[float, ...],
    bce_weight: float,
    epochs: int,
    batch_size: int,
    device: torch.device,
    learning_rate: float = 1e-3,
) -> SurrogateFitArtifacts:
    margin_targets = np.ascontiguousarray(margin_targets, dtype=np.float32)
    labels = np.ascontiguousarray(labels, dtype=np.float32)
    if margin_targets.ndim != 2:
        raise ValueError("margin_targets must be a 2D array")
    if margin_targets.shape[1] != len(margin_weights):
        raise ValueError("margin_weights length must match the number of surrogate heads")
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(train_features, dtype=np.float32)),
        torch.from_numpy(margin_targets),
        torch.from_numpy(labels).unsqueeze(-1),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.Adam(surrogate.parameters(), lr=learning_rate)
    history_rows: list[dict[str, float]] = []
    final_loss = float("nan")
    weights_tensor = torch.tensor(margin_weights, dtype=torch.float32, device=device).view(1, -1)
    surrogate.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        running_items = 0
        for batch_features, batch_targets, batch_labels in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            predicted_margins = surrogate(batch_features)
            mse_terms = (predicted_margins - batch_targets).pow(2).mean(dim=0, keepdim=True)
            final_logits = predicted_margins[:, -1:]
            bce_term = torch.nn.functional.binary_cross_entropy_with_logits(final_logits, batch_labels)
            loss = (mse_terms * weights_tensor).sum() + float(bce_weight) * bce_term
            loss.backward()
            optimizer.step()
            batch_size_actual = batch_features.shape[0]
            running_loss += float(loss.detach().item()) * batch_size_actual
            running_items += batch_size_actual
        final_loss = running_loss / max(running_items, 1)
        history_rows.append({"surrogate_epoch": epoch, "surrogate_loss": final_loss})
    surrogate.eval()
    return SurrogateFitArtifacts(history=pd.DataFrame(history_rows), final_loss=final_loss)
