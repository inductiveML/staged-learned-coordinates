from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn


def _build_mlp(input_dim: int, hidden_dim: int, n_hidden_layers: int) -> tuple[nn.Sequential, int]:
    layers: list[nn.Module] = []
    current_dim = int(input_dim)
    for _ in range(n_hidden_layers):
        layers.append(nn.Linear(current_dim, hidden_dim))
        layers.append(nn.GELU())
        current_dim = int(hidden_dim)
    return nn.Sequential(*layers), current_dim


class TransformNet(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_hidden_layers: int = 2,
        n_lift: int = 3,
        transform_mode: str = "append",
        numeric_indices: Sequence[int] | None = None,
        atlas_num_experts: int = 4,
        gate_hidden_dim: int = 64,
        gate_hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        if n_hidden_layers < 1:
            raise ValueError("n_hidden_layers must be >= 1")
        if gate_hidden_layers < 1:
            raise ValueError("gate_hidden_layers must be >= 1")
        if transform_mode not in {"append", "numeric_remap", "atlas_numeric_remap"}:
            raise ValueError("transform_mode must be one of {'append', 'numeric_remap', 'atlas_numeric_remap'}")
        self.input_dim = int(input_dim)
        self.n_lift = int(n_lift)
        self.transform_mode = str(transform_mode)
        self.atlas_num_experts = int(atlas_num_experts)
        if numeric_indices is None:
            numeric_indices = tuple(range(self.input_dim))
        normalized_indices = tuple(sorted({int(index) for index in numeric_indices}))
        if not normalized_indices:
            raise ValueError("numeric_indices must contain at least one feature index")
        if normalized_indices[0] < 0 or normalized_indices[-1] >= self.input_dim:
            raise ValueError("numeric_indices must be within [0, input_dim)")
        self.numeric_dim = len(normalized_indices)
        self.register_buffer(
            "numeric_indices",
            torch.tensor(normalized_indices, dtype=torch.long),
            persistent=False,
        )
        if self.transform_mode == "atlas_numeric_remap" and self.atlas_num_experts < 1:
            raise ValueError("atlas_num_experts must be >= 1")

        self.trunk: nn.Sequential | None = None
        self.remap_linear: nn.Linear | None = None
        self.delta_head: nn.Linear | None = None
        self.expert_trunks: nn.ModuleList | None = None
        self.expert_linears: nn.ModuleList | None = None
        self.expert_delta_heads: nn.ModuleList | None = None
        self.gate_trunk: nn.Sequential | None = None
        self.gate_head: nn.Linear | None = None
        self.lift_trunk: nn.Sequential | None = None

        if self.transform_mode in {"append", "numeric_remap"}:
            trunk_input_dim = self.input_dim if self.transform_mode == "append" else self.numeric_dim
            self.trunk, trunk_out_dim = _build_mlp(trunk_input_dim, hidden_dim, n_hidden_layers)
            if self.transform_mode == "numeric_remap":
                self.remap_linear = nn.Linear(self.numeric_dim, self.numeric_dim, bias=False)
                self.delta_head = nn.Linear(trunk_out_dim, self.numeric_dim)
                nn.init.eye_(self.remap_linear.weight)
                nn.init.zeros_(self.delta_head.weight)
                nn.init.zeros_(self.delta_head.bias)
            self.lift_head = nn.Linear(trunk_out_dim, self.n_lift)
            nn.init.zeros_(self.lift_head.weight)
            nn.init.zeros_(self.lift_head.bias)
        else:
            self.expert_trunks = nn.ModuleList()
            self.expert_linears = nn.ModuleList()
            self.expert_delta_heads = nn.ModuleList()
            for _ in range(self.atlas_num_experts):
                expert_trunk, expert_out_dim = _build_mlp(self.numeric_dim, hidden_dim, n_hidden_layers)
                expert_linear = nn.Linear(self.numeric_dim, self.numeric_dim, bias=False)
                expert_delta_head = nn.Linear(expert_out_dim, self.numeric_dim)
                nn.init.eye_(expert_linear.weight)
                nn.init.zeros_(expert_delta_head.weight)
                nn.init.zeros_(expert_delta_head.bias)
                self.expert_trunks.append(expert_trunk)
                self.expert_linears.append(expert_linear)
                self.expert_delta_heads.append(expert_delta_head)
            self.gate_trunk, gate_out_dim = _build_mlp(self.input_dim, gate_hidden_dim, gate_hidden_layers)
            self.gate_head = nn.Linear(gate_out_dim, self.atlas_num_experts)
            nn.init.zeros_(self.gate_head.weight)
            nn.init.zeros_(self.gate_head.bias)
            self.lift_trunk, lift_out_dim = _build_mlp(self.input_dim, hidden_dim, n_hidden_layers)
            self.lift_head = nn.Linear(lift_out_dim, self.n_lift)
            nn.init.zeros_(self.lift_head.weight)
            nn.init.zeros_(self.lift_head.bias)

    @property
    def output_dim(self) -> int:
        return self.input_dim + self.n_lift

    def _trunk_input(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.transform_mode == "append":
            return inputs
        return torch.index_select(inputs, dim=1, index=self.numeric_indices)

    def _trunk_hidden(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.trunk is None:
            raise RuntimeError("Transform trunk is not available for this mode")
        return self.trunk(self._trunk_input(inputs))

    def _gate_probabilities(self, inputs: torch.Tensor) -> torch.Tensor:
        if self.transform_mode != "atlas_numeric_remap" or self.gate_trunk is None or self.gate_head is None:
            raise RuntimeError("Gate probabilities are only available for atlas_numeric_remap")
        gate_hidden = self.gate_trunk(inputs)
        return torch.softmax(self.gate_head(gate_hidden), dim=-1)

    def lifted_features(self, inputs: torch.Tensor) -> torch.Tensor:
        _, lifted, _ = self.forward_with_aux(inputs)
        return lifted

    def gate_probabilities(self, inputs: torch.Tensor) -> torch.Tensor | None:
        if self.transform_mode != "atlas_numeric_remap":
            return None
        return self._gate_probabilities(inputs)

    def orthogonality_penalty(self) -> torch.Tensor:
        parameter = next(self.parameters())
        if self.transform_mode == "numeric_remap" and self.remap_linear is not None:
            weight = self.remap_linear.weight
            eye = torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype)
            return (weight.transpose(0, 1) @ weight - eye).pow(2).mean()
        if self.transform_mode != "atlas_numeric_remap" or self.expert_linears is None:
            return parameter.new_zeros(())
        penalties: list[torch.Tensor] = []
        for expert_linear in self.expert_linears:
            weight = expert_linear.weight
            eye = torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype)
            penalties.append((weight.transpose(0, 1) @ weight - eye).pow(2).mean())
        return torch.stack(penalties).mean() if penalties else parameter.new_zeros(())

    def forward_with_aux(self, inputs: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        base: torch.Tensor
        lifted: torch.Tensor
        aux: dict[str, torch.Tensor] = {}
        if self.transform_mode == "append":
            hidden = self._trunk_hidden(inputs)
            base = inputs
            lifted = self.lift_head(hidden)
        elif self.transform_mode == "numeric_remap":
            hidden = self._trunk_hidden(inputs)
            numeric_inputs = torch.index_select(inputs, dim=1, index=self.numeric_indices)
            if self.remap_linear is None or self.delta_head is None:
                raise RuntimeError("Numeric remap parameters are not initialized")
            remapped_numeric = self.remap_linear(numeric_inputs) + self.delta_head(hidden)
            base = inputs.clone()
            base.index_copy_(1, self.numeric_indices, remapped_numeric)
            lifted = self.lift_head(hidden)
        else:
            numeric_inputs = torch.index_select(inputs, dim=1, index=self.numeric_indices)
            gate_probs = self._gate_probabilities(inputs)
            if self.expert_trunks is None or self.expert_linears is None or self.expert_delta_heads is None:
                raise RuntimeError("Atlas expert parameters are not initialized")
            expert_outputs: list[torch.Tensor] = []
            for expert_trunk, expert_linear, expert_delta_head in zip(
                self.expert_trunks,
                self.expert_linears,
                self.expert_delta_heads,
                strict=True,
            ):
                expert_hidden = expert_trunk(numeric_inputs)
                expert_outputs.append(expert_linear(numeric_inputs) + expert_delta_head(expert_hidden))
            stacked_outputs = torch.stack(expert_outputs, dim=1)
            remapped_numeric = torch.sum(gate_probs.unsqueeze(-1) * stacked_outputs, dim=1)
            base = inputs.clone()
            base.index_copy_(1, self.numeric_indices, remapped_numeric)
            if self.lift_trunk is None:
                raise RuntimeError("Lift trunk is not initialized for atlas remap")
            lift_hidden = self.lift_trunk(base)
            lifted = self.lift_head(lift_hidden)
            aux["gate_probs"] = gate_probs
        transformed = torch.cat([base, lifted], dim=-1)
        aux["base"] = base
        aux["lifted"] = lifted
        return transformed, aux

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        transformed, _ = self.forward_with_aux(inputs)
        return transformed
