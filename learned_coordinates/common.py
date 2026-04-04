from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from learned_coordinates.io_utils import ensure_dir, save_dataframe, seed_everything


@dataclass(frozen=True)
class SplitData:
    name: str
    features: np.ndarray
    labels: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "features", np.ascontiguousarray(self.features, dtype=np.float32))
        object.__setattr__(self, "labels", np.ascontiguousarray(self.labels, dtype=np.int64))

    @property
    def size(self) -> int:
        return int(self.features.shape[0])


@dataclass(frozen=True)
class DatasetBundle:
    regime: str
    train: SplitData
    val: SplitData
    test: SplitData
    input_dim: int
    metadata: dict[str, Any]


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def experiment_root() -> Path:
    return project_root()


def default_results_root() -> Path:
    path = experiment_root() / "results"
    ensure_dir(path)
    return path


def build_run_name(seed: int) -> str:
    return f"learned_coordinates_seed{seed}_{time.strftime('%Y%m%d_%H%M%S')}"


def resolve_run_dir(seed: int, results_dir: str | None = None) -> Path:
    if results_dir:
        path = Path(results_dir).expanduser().resolve()
    else:
        path = default_results_root() / build_run_name(seed)
    ensure_dir(path)
    return path


def figures_dir(run_dir: Path) -> Path:
    path = run_dir / "figures"
    ensure_dir(path)
    return path


def logs_dir(run_dir: Path) -> Path:
    path = run_dir / "logs"
    ensure_dir(path)
    return path


def metadata_dir(run_dir: Path) -> Path:
    path = run_dir / "metadata"
    ensure_dir(path)
    return path


def checkpoints_dir(run_dir: Path) -> Path:
    path = run_dir / "checkpoints"
    ensure_dir(path)
    return path


def save_json(payload: Any, path: Path) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class ScriptLogger:
    def __init__(self, name: str, run_dir: Path) -> None:
        self.name = name
        self.path = logs_dir(run_dir) / f"{name}.log"
        self._handle = self.path.open("a", encoding="utf-8")
        self.log(f"SESSION START pid={os.getpid()} cwd={project_root()}")

    def log(self, message: str, *, step: str | None = None) -> None:
        parts = [f"[{now_str()}]", f"[{self.name}]"]
        if step is not None:
            parts.append(f"[{step}]")
        parts.append(message)
        line = " ".join(parts)
        print(line, flush=True)
        self._handle.write(line + "\n")
        self._handle.flush()

    def close(self) -> None:
        self.log("SESSION END")
        self._handle.close()


def maybe_import_xgboost():
    try:
        import xgboost as xgb  # type: ignore
    except ModuleNotFoundError:
        return None
    return xgb


def require_xgboost():
    xgb = maybe_import_xgboost()
    if xgb is None:
        raise RuntimeError(
            "xgboost is required for learned_coordinates. Install dependencies first "
            "(for example `uv sync` after adding `xgboost` to the environment)."
        )
    return xgb


def maybe_import_openml():
    try:
        import openml  # type: ignore
    except ModuleNotFoundError:
        return None
    return openml


def require_openml():
    openml = maybe_import_openml()
    if openml is None:
        raise RuntimeError(
            "openml is required for learned_coordinates real-data experiments. "
            "Install dependencies first (for example `uv sync`)."
        )
    return openml


__all__ = [
    "DatasetBundle",
    "ScriptLogger",
    "SplitData",
    "build_run_name",
    "checkpoints_dir",
    "default_results_root",
    "ensure_dir",
    "experiment_root",
    "figures_dir",
    "logs_dir",
    "maybe_import_openml",
    "maybe_import_xgboost",
    "metadata_dir",
    "project_root",
    "require_openml",
    "require_xgboost",
    "resolve_run_dir",
    "save_dataframe",
    "save_json",
    "seed_everything",
]
