from __future__ import annotations

import json
import random
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str) -> torch.device:
    pref = device_pref.lower()
    if pref == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        warnings.warn("CUDA requested but unavailable; falling back to CPU.", stacklevel=2)
        return torch.device("cpu")
    if pref == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        warnings.warn("MPS requested but unavailable; falling back to CPU.", stacklevel=2)
        return torch.device("cpu")
    if pref == "cpu":
        return torch.device("cpu")
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        warnings.warn("CUDA/MPS unavailable; using CPU.", stacklevel=2)
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference: {device_pref}")


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    ensure_dir(path.parent)
    df.to_csv(path, index=False)
    json_path = path.with_suffix(".json")
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(df.to_dict(orient="records"), handle, indent=2)
