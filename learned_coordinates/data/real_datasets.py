from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from learned_coordinates.common import DatasetBundle, SplitData, require_openml


@dataclass(frozen=True)
class OpenMLDatasetSpec:
    key: str
    openml_id: int
    display_name: str
    group: str


REAL_DATASET_SPECS: dict[str, OpenMLDatasetSpec] = {
    "phoneme_spectra": OpenMLDatasetSpec(
        key="phoneme_spectra",
        openml_id=1489,
        display_name="PhonemeSpectra",
        group="likely_benefit",
    ),
    "har": OpenMLDatasetSpec(
        key="har",
        openml_id=1478,
        display_name="har",
        group="likely_benefit",
    ),
    "magic_telescope": OpenMLDatasetSpec(
        key="magic_telescope",
        openml_id=1120,
        display_name="MagicTelescope",
        group="likely_benefit",
    ),
    "credit_g": OpenMLDatasetSpec(
        key="credit_g",
        openml_id=31,
        display_name="credit-g",
        group="likely_neutral",
    ),
    "adult": OpenMLDatasetSpec(
        key="adult",
        openml_id=1590,
        display_name="adult",
        group="likely_neutral",
    ),
    "vehicle": OpenMLDatasetSpec(
        key="vehicle",
        openml_id=54,
        display_name="vehicle",
        group="unknown",
    ),
}

REAL_DATASET_GROUP_TITLES = {
    "likely_benefit": "Likely to Benefit",
    "likely_neutral": "Likely Neutral",
    "unknown": "Unknown / Interesting",
    "continuous_validation": "Continuous Validation",
}

DEFAULT_REAL_DATASETS = tuple(REAL_DATASET_SPECS)
REAL_DATASET_TITLES = {key: spec.display_name for key, spec in REAL_DATASET_SPECS.items()}
CONTINUOUS_BENCHMARK_EXCLUDE_PATTERNS = (
    r"^fri_",
    r"^ringnorm$",
    r"^twonorm$",
    r"^waveform-5000$",
    r"^hill-valley$",
    r"^pol$",
    r"^pol_seed_",
    r"^autoUniv",
    r"^test_dataset$",
    r".*reproduced.*",
    r"^clean2$",
)


def _slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    return slug or "dataset"


def register_real_dataset_spec(spec: OpenMLDatasetSpec, *, group_title: str | None = None) -> None:
    REAL_DATASET_SPECS[spec.key] = spec
    REAL_DATASET_TITLES[spec.key] = spec.display_name
    if group_title is not None:
        REAL_DATASET_GROUP_TITLES[spec.group] = group_title
    else:
        REAL_DATASET_GROUP_TITLES.setdefault(spec.group, spec.group.replace("_", " ").title())


def make_openml_dataset_spec(
    *,
    openml_id: int,
    display_name: str,
    group: str = "continuous_validation",
    key: str | None = None,
) -> OpenMLDatasetSpec:
    resolved_key = key or f"openml_{int(openml_id)}_{_slugify_name(display_name)}"
    return OpenMLDatasetSpec(
        key=resolved_key,
        openml_id=int(openml_id),
        display_name=str(display_name),
        group=str(group),
    )


def select_continuous_validation_specs(
    *,
    additional_count: int = 5,
    exclude_dataset_ids: set[int] | None = None,
    min_instances: int = 1_000,
    max_instances: int = 50_000,
    min_features: int = 5,
    max_features: int = 200,
    min_minority_fraction: float = 0.15,
    min_numeric_ratio: float = 0.95,
    strict_preprocessing: bool = False,
    preprocess_seed: int = 42,
    max_train_size: int = 20_000,
    max_val_size: int = 5_000,
    max_test_size: int = 5_000,
    subsample_threshold: int = 50_000,
    categorical_encoding: str = "ordinal",
    allow_multiclass_reduction: bool = False,
) -> tuple[list[OpenMLDatasetSpec], pd.DataFrame]:
    openml = require_openml()
    exclude_ids = set(exclude_dataset_ids or set())
    catalog = openml.datasets.list_datasets(output_format="dataframe").reset_index(drop=True)
    numeric_ratio = catalog["NumberOfNumericFeatures"] / catalog["NumberOfFeatures"].replace(0, np.nan)
    minority_fraction = catalog["MinorityClassSize"] / catalog["NumberOfInstances"].replace(0, np.nan)
    exclude_regex = re.compile("|".join(CONTINUOUS_BENCHMARK_EXCLUDE_PATTERNS), re.IGNORECASE)

    filtered = catalog[
        (catalog["NumberOfClasses"] == 2)
        & (catalog["NumberOfInstances"] >= float(min_instances))
        & (catalog["NumberOfInstances"] <= float(max_instances))
        & (catalog["NumberOfFeatures"] >= float(min_features))
        & (catalog["NumberOfFeatures"] <= float(max_features))
        & (minority_fraction >= float(min_minority_fraction))
        & (numeric_ratio >= float(min_numeric_ratio))
        & (~catalog["did"].isin(exclude_ids))
        & (~catalog["name"].astype("string").str.match(exclude_regex, na=False))
    ].copy()
    filtered["numeric_ratio"] = numeric_ratio.loc[filtered.index].astype(float)
    filtered["minority_fraction"] = minority_fraction.loc[filtered.index].astype(float)
    filtered = filtered.sort_values(["did", "name"]).reset_index(drop=True)

    selected_specs: list[OpenMLDatasetSpec] = []
    selected_rows: list[dict[str, Any]] = []
    for row in filtered.itertuples(index=False):
        if len(selected_specs) >= additional_count:
            break
        spec = make_openml_dataset_spec(
            openml_id=int(row.did),
            display_name=str(row.name),
            group="continuous_validation",
        )
        if strict_preprocessing:
            try:
                _load_real_dataset_from_spec(
                    spec,
                    seed=int(preprocess_seed),
                    max_train_size=int(max_train_size),
                    max_val_size=int(max_val_size),
                    max_test_size=int(max_test_size),
                    subsample_threshold=int(subsample_threshold),
                    categorical_encoding=str(categorical_encoding),
                    allow_multiclass_reduction=bool(allow_multiclass_reduction),
                )
            except Exception:
                continue
        selected_specs.append(spec)
        selected_rows.append(
            {
                "key": spec.key,
                "openml_id": spec.openml_id,
                "display_name": spec.display_name,
                "group": spec.group,
                "n_rows": int(row.NumberOfInstances),
                "n_features": int(row.NumberOfFeatures),
                "minority_fraction": float(row.minority_fraction),
                "numeric_ratio": float(row.numeric_ratio),
                "n_numeric": int(row.NumberOfNumericFeatures),
                "n_symbolic": int(row.NumberOfSymbolicFeatures),
            }
        )

    if len(selected_specs) < additional_count:
        raise RuntimeError(
            f"Only found {len(selected_specs)} eligible continuous datasets, expected {additional_count}."
        )

    selected_df = pd.DataFrame(selected_rows).sort_values("openml_id").reset_index(drop=True)
    return selected_specs, selected_df


def _as_dataframe(data: Any, attribute_names: list[str]) -> pd.DataFrame:
    if isinstance(data, pd.DataFrame):
        return data.reset_index(drop=True).copy()
    return pd.DataFrame(data, columns=attribute_names).reset_index(drop=True)


def _encode_target(target: Any, *, allow_multiclass_reduction: bool = True) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    target_series = pd.Series(target).reset_index(drop=True)
    missing_count = int(target_series.isna().sum())
    keep_mask = ~target_series.isna().to_numpy()
    target_text = target_series.loc[keep_mask].reset_index(drop=True).astype("string")
    class_counts = target_text.value_counts(dropna=False)
    if class_counts.shape[0] < 2:
        raise ValueError("Dataset target must have at least two classes after dropping missing targets.")
    selected_classes = class_counts.index.tolist()
    multiclass_reduced = False
    if class_counts.shape[0] > 2:
        if not allow_multiclass_reduction:
            raise ValueError("Dataset target has more than two classes and multiclass reduction is disabled.")
        selected_classes = class_counts.index[:2].tolist()
        selected_mask = target_text.isin(selected_classes).to_numpy()
        target_text = target_text.loc[selected_mask].reset_index(drop=True)
        kept_rows = np.flatnonzero(keep_mask)
        reduced_keep_mask = np.zeros_like(keep_mask, dtype=bool)
        reduced_keep_mask[kept_rows[selected_mask]] = True
        keep_mask = reduced_keep_mask
        multiclass_reduced = True
    positive_class = str(selected_classes[0])
    encoded = (target_text == positive_class).astype(np.int64).to_numpy()
    metadata = {
        "selected_target_labels": [str(label) for label in selected_classes[:2]],
        "positive_target_label": positive_class,
        "multiclass_reduced": bool(multiclass_reduced),
        "target_class_counts_before_filter": {str(label): int(count) for label, count in class_counts.items()},
        "target_missing_count": missing_count,
    }
    return encoded, keep_mask, metadata


def _encode_features(frame: pd.DataFrame, categorical_indicator: list[bool]) -> tuple[np.ndarray, dict[str, Any]]:
    encoded = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.float32)
    missing_values_total = 0
    categorical_count = 0
    numeric_count = 0
    categorical_cardinality: dict[str, int] = {}
    numeric_feature_indices: list[int] = []
    categorical_feature_indices: list[int] = []

    for col_idx, column_name in enumerate(frame.columns):
        series = frame.iloc[:, col_idx]
        is_categorical = bool(categorical_indicator[col_idx]) or not pd.api.types.is_numeric_dtype(series)
        missing_values_total += int(series.isna().sum())
        if is_categorical:
            categorical_count += 1
            categorical_feature_indices.append(col_idx)
            categorical_series = series.astype("string").fillna("__MISSING__")
            codes, uniques = pd.factorize(categorical_series, sort=True)
            encoded[:, col_idx] = codes.astype(np.float32, copy=False)
            categorical_cardinality[str(column_name)] = int(len(uniques))
        else:
            numeric_count += 1
            numeric_feature_indices.append(col_idx)
            numeric_series = pd.to_numeric(series, errors="coerce").astype(np.float32)
            fill_value = float(numeric_series.median(skipna=True))
            if not np.isfinite(fill_value):
                fill_value = 0.0
            encoded[:, col_idx] = numeric_series.fillna(fill_value).to_numpy(dtype=np.float32, copy=False)

    metadata = {
        "categorical_feature_count": categorical_count,
        "numeric_feature_count": numeric_count,
        "numeric_feature_indices": numeric_feature_indices,
        "categorical_feature_indices": categorical_feature_indices,
        "categorical_cardinality": categorical_cardinality,
        "missing_value_count": int(missing_values_total),
        "missing_value_fraction": float(missing_values_total / max(frame.shape[0] * frame.shape[1], 1)),
    }
    return np.ascontiguousarray(encoded, dtype=np.float32), metadata


def _feature_type_masks(frame: pd.DataFrame, categorical_indicator: list[bool]) -> tuple[list[int], list[int]]:
    numeric_feature_indices: list[int] = []
    categorical_feature_indices: list[int] = []
    for col_idx, _ in enumerate(frame.columns):
        series = frame.iloc[:, col_idx]
        is_categorical = bool(categorical_indicator[col_idx]) or not pd.api.types.is_numeric_dtype(series)
        if is_categorical:
            categorical_feature_indices.append(col_idx)
        else:
            numeric_feature_indices.append(col_idx)
    return numeric_feature_indices, categorical_feature_indices


def _downsample_frame_if_needed(
    frame: pd.DataFrame,
    labels: np.ndarray,
    *,
    seed: int,
    max_total_samples: int,
    subsample_threshold: int,
) -> tuple[pd.DataFrame, np.ndarray, bool]:
    if frame.shape[0] <= subsample_threshold or frame.shape[0] <= max_total_samples:
        return frame.reset_index(drop=True).copy(), labels, False
    selected_idx, _ = train_test_split(
        np.arange(frame.shape[0]),
        train_size=max_total_samples,
        stratify=labels,
        random_state=seed,
    )
    selected_idx = np.sort(selected_idx)
    return frame.iloc[selected_idx].reset_index(drop=True).copy(), labels[selected_idx], True


def _split_frame(
    *,
    frame: pd.DataFrame,
    labels: np.ndarray,
    seed: int,
    exact_train_size: int | None,
    exact_val_size: int | None,
    exact_test_size: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    if exact_train_size is not None and exact_val_size is not None and exact_test_size is not None:
        train_idx, holdout_idx = train_test_split(
            np.arange(frame.shape[0]),
            train_size=exact_train_size,
            test_size=exact_val_size + exact_test_size,
            stratify=labels,
            random_state=seed,
        )
        val_idx, test_idx = train_test_split(
            holdout_idx,
            train_size=exact_val_size,
            test_size=exact_test_size,
            stratify=labels[holdout_idx],
            random_state=seed + 1,
        )
    else:
        trainval_idx, test_idx = train_test_split(
            np.arange(frame.shape[0]),
            test_size=0.2,
            random_state=seed,
            stratify=labels,
        )
        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=0.2,
            random_state=seed + 1,
            stratify=labels[trainval_idx],
        )
    train_idx = np.sort(np.asarray(train_idx, dtype=np.int64))
    val_idx = np.sort(np.asarray(val_idx, dtype=np.int64))
    test_idx = np.sort(np.asarray(test_idx, dtype=np.int64))
    return (
        frame.iloc[train_idx].reset_index(drop=True).copy(),
        frame.iloc[val_idx].reset_index(drop=True).copy(),
        frame.iloc[test_idx].reset_index(drop=True).copy(),
        labels[train_idx],
        labels[val_idx],
        labels[test_idx],
    )


def _make_one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float32)


def _fit_numeric_blocks(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    numeric_columns: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    if not numeric_columns:
        empty_train = np.zeros((len(train_frame), 0), dtype=np.float32)
        empty_val = np.zeros((len(val_frame), 0), dtype=np.float32)
        empty_test = np.zeros((len(test_frame), 0), dtype=np.float32)
        return empty_train, empty_val, empty_test, {"scaler_mean": [], "scaler_scale": []}

    train_numeric = train_frame.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    val_numeric = val_frame.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce").astype(np.float32)
    test_numeric = test_frame.loc[:, numeric_columns].apply(pd.to_numeric, errors="coerce").astype(np.float32)

    fill_values = train_numeric.median(skipna=True).fillna(0.0).astype(np.float32)
    train_numeric = train_numeric.fillna(fill_values)
    val_numeric = val_numeric.fillna(fill_values)
    test_numeric = test_numeric.fillna(fill_values)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_numeric).astype(np.float32)
    val_scaled = scaler.transform(val_numeric).astype(np.float32)
    test_scaled = scaler.transform(test_numeric).astype(np.float32)
    return train_scaled, val_scaled, test_scaled, {
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def _preprocess_one_hot_splits(
    *,
    dataset_key: str,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    train_labels: np.ndarray,
    val_labels: np.ndarray,
    test_labels: np.ndarray,
    categorical_indicator: list[bool],
    metadata: dict[str, Any],
) -> DatasetBundle:
    numeric_input_indices, categorical_input_indices = _feature_type_masks(train_frame, categorical_indicator)
    numeric_columns = [str(train_frame.columns[idx]) for idx in numeric_input_indices]
    categorical_columns = [str(train_frame.columns[idx]) for idx in categorical_input_indices]

    train_numeric, val_numeric, test_numeric, scaler_payload = _fit_numeric_blocks(
        train_frame,
        val_frame,
        test_frame,
        numeric_columns,
    )

    if categorical_columns:
        train_categorical = train_frame.loc[:, categorical_columns].astype("string").fillna("__MISSING__")
        val_categorical = val_frame.loc[:, categorical_columns].astype("string").fillna("__MISSING__")
        test_categorical = test_frame.loc[:, categorical_columns].astype("string").fillna("__MISSING__")
        encoder = _make_one_hot_encoder()
        train_categorical_encoded = encoder.fit_transform(train_categorical).astype(np.float32)
        val_categorical_encoded = encoder.transform(val_categorical).astype(np.float32)
        test_categorical_encoded = encoder.transform(test_categorical).astype(np.float32)
        encoded_feature_names = list(numeric_columns) + list(encoder.get_feature_names_out(categorical_columns))
        categorical_cardinality = {
            str(column_name): int(len(categories))
            for column_name, categories in zip(categorical_columns, encoder.categories_)
        }
    else:
        train_categorical_encoded = np.zeros((len(train_frame), 0), dtype=np.float32)
        val_categorical_encoded = np.zeros((len(val_frame), 0), dtype=np.float32)
        test_categorical_encoded = np.zeros((len(test_frame), 0), dtype=np.float32)
        encoded_feature_names = list(numeric_columns)
        categorical_cardinality = {}

    train_features = np.ascontiguousarray(
        np.concatenate([train_numeric, train_categorical_encoded], axis=1),
        dtype=np.float32,
    )
    val_features = np.ascontiguousarray(
        np.concatenate([val_numeric, val_categorical_encoded], axis=1),
        dtype=np.float32,
    )
    test_features = np.ascontiguousarray(
        np.concatenate([test_numeric, test_categorical_encoded], axis=1),
        dtype=np.float32,
    )

    bundle_metadata = dict(metadata)
    bundle_metadata.update(
        {
            "categorical_encoding": "one_hot",
            "encoded_attribute_names": encoded_feature_names,
            "one_hot_feature_count": int(train_categorical_encoded.shape[1]),
            "numeric_feature_indices": list(range(train_numeric.shape[1])),
            "categorical_feature_indices": list(range(train_numeric.shape[1], train_features.shape[1])),
            "numeric_feature_names": numeric_columns,
            "categorical_feature_names": categorical_columns,
            "categorical_cardinality": categorical_cardinality,
        }
    )
    bundle_metadata["class_balance"] = {
        "train": float(np.mean(train_labels)),
        "val": float(np.mean(val_labels)),
        "test": float(np.mean(test_labels)),
    }
    bundle_metadata["split_sizes"] = {
        "train": int(train_features.shape[0]),
        "val": int(val_features.shape[0]),
        "test": int(test_features.shape[0]),
    }
    bundle_metadata.update(scaler_payload)

    return DatasetBundle(
        regime=dataset_key,
        train=SplitData("train", train_features, train_labels),
        val=SplitData("val", val_features, val_labels),
        test=SplitData("test", test_features, test_labels),
        input_dim=int(train_features.shape[1]),
        metadata=bundle_metadata,
    )


def _downsample_if_needed(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    max_total_samples: int,
    subsample_threshold: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if features.shape[0] <= subsample_threshold or features.shape[0] <= max_total_samples:
        return features, labels, False
    selected_idx, _ = train_test_split(
        np.arange(features.shape[0]),
        train_size=max_total_samples,
        stratify=labels,
        random_state=seed,
    )
    selected_idx = np.sort(selected_idx)
    return features[selected_idx], labels[selected_idx], True


def _split_and_scale(
    *,
    dataset_key: str,
    features: np.ndarray,
    labels: np.ndarray,
    seed: int,
    exact_train_size: int | None,
    exact_val_size: int | None,
    exact_test_size: int | None,
    metadata: dict[str, Any],
) -> DatasetBundle:
    if exact_train_size is not None and exact_val_size is not None and exact_test_size is not None:
        x_train, x_holdout, y_train, y_holdout = train_test_split(
            features,
            labels,
            train_size=exact_train_size,
            test_size=exact_val_size + exact_test_size,
            stratify=labels,
            random_state=seed,
        )
        x_val, x_test, y_val, y_test = train_test_split(
            x_holdout,
            y_holdout,
            train_size=exact_val_size,
            test_size=exact_test_size,
            stratify=y_holdout,
            random_state=seed + 1,
        )
    else:
        x_trainval, x_test, y_trainval, y_test = train_test_split(
            features,
            labels,
            test_size=0.2,
            random_state=seed,
            stratify=labels,
        )
        x_train, x_val, y_train, y_val = train_test_split(
            x_trainval,
            y_trainval,
            test_size=0.2,
            random_state=seed + 1,
            stratify=y_trainval,
        )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)
    x_test = scaler.transform(x_test).astype(np.float32)

    bundle_metadata = dict(metadata)
    bundle_metadata["class_balance"] = {
        "train": float(np.mean(y_train)),
        "val": float(np.mean(y_val)),
        "test": float(np.mean(y_test)),
    }
    bundle_metadata["split_sizes"] = {
        "train": int(x_train.shape[0]),
        "val": int(x_val.shape[0]),
        "test": int(x_test.shape[0]),
    }
    bundle_metadata["scaler_mean"] = scaler.mean_.tolist()
    bundle_metadata["scaler_scale"] = scaler.scale_.tolist()

    return DatasetBundle(
        regime=dataset_key,
        train=SplitData("train", x_train, y_train),
        val=SplitData("val", x_val, y_val),
        test=SplitData("test", x_test, y_test),
        input_dim=int(x_train.shape[1]),
        metadata=bundle_metadata,
    )


def _load_real_dataset_from_spec(
    spec: OpenMLDatasetSpec,
    *,
    seed: int = 42,
    max_train_size: int = 20_000,
    max_val_size: int = 5_000,
    max_test_size: int = 5_000,
    subsample_threshold: int = 50_000,
    categorical_encoding: str = "ordinal",
    allow_multiclass_reduction: bool = True,
) -> DatasetBundle:
    if categorical_encoding not in {"ordinal", "one_hot"}:
        raise ValueError("categorical_encoding must be one of {'ordinal', 'one_hot'}")
    openml = require_openml()
    dataset = openml.datasets.get_dataset(spec.openml_id)
    target_attribute = dataset.default_target_attribute
    features_raw, target_raw, categorical_indicator, attribute_names = dataset.get_data(
        target=target_attribute,
        dataset_format="dataframe",
    )

    attribute_names = list(attribute_names)
    categorical_indicator = [bool(flag) for flag in categorical_indicator]
    frame = _as_dataframe(features_raw, attribute_names)
    numeric_input_indices, categorical_input_indices = _feature_type_masks(frame, categorical_indicator)
    encoded_target, target_filter_mask, target_metadata = _encode_target(
        target_raw,
        allow_multiclass_reduction=allow_multiclass_reduction,
    )
    frame = frame.iloc[target_filter_mask].reset_index(drop=True)

    original_rows = int(len(features_raw))
    filtered_rows = int(frame.shape[0])
    max_total = int(max_train_size + max_val_size + max_test_size)
    missing_values_total = int(frame.isna().sum().sum())
    base_feature_metadata = {
        "categorical_encoding": categorical_encoding,
        "categorical_feature_count": int(len(categorical_input_indices)),
        "numeric_feature_count": int(len(numeric_input_indices)),
        "numeric_input_feature_indices": numeric_input_indices,
        "categorical_input_feature_indices": categorical_input_indices,
        "missing_value_count": missing_values_total,
        "missing_value_fraction": float(missing_values_total / max(frame.shape[0] * frame.shape[1], 1)),
    }

    if categorical_encoding == "one_hot":
        frame, encoded_target, was_downsampled = _downsample_frame_if_needed(
            frame,
            encoded_target,
            seed=seed,
            max_total_samples=max_total,
            subsample_threshold=subsample_threshold,
        )
        split_payload = _split_frame(
            frame=frame,
            labels=encoded_target,
            seed=seed,
            exact_train_size=max_train_size if was_downsampled else None,
            exact_val_size=max_val_size if was_downsampled else None,
            exact_test_size=max_test_size if was_downsampled else None,
        )
        train_frame, val_frame, test_frame, train_labels, val_labels, test_labels = split_payload
    else:
        encoded_features, feature_metadata = _encode_features(frame, categorical_indicator)
        encoded_features, encoded_target, was_downsampled = _downsample_if_needed(
            encoded_features,
            encoded_target,
            seed=seed,
            max_total_samples=max_total,
            subsample_threshold=subsample_threshold,
        )

    metadata: dict[str, Any] = {
        "dataset_id": spec.openml_id,
        "dataset_name": spec.display_name,
        "dataset_key": spec.key,
        "dataset_group": spec.group,
        "dataset_group_title": REAL_DATASET_GROUP_TITLES[spec.group],
        "target_attribute": str(target_attribute),
        "attribute_names": attribute_names,
        "categorical_indicator": categorical_indicator,
        "n_rows_original": original_rows,
        "n_rows_after_target_filter": filtered_rows,
        "n_rows_used": int(len(frame) if categorical_encoding == "one_hot" else encoded_features.shape[0]),
        "downsampled": bool(was_downsampled),
        "subsample_threshold": int(subsample_threshold),
        "max_total_samples": max_total,
        "seed": int(seed),
    }
    metadata.update(target_metadata)
    metadata.update(base_feature_metadata)

    if categorical_encoding == "one_hot":
        return _preprocess_one_hot_splits(
            dataset_key=spec.key,
            train_frame=train_frame,
            val_frame=val_frame,
            test_frame=test_frame,
            train_labels=train_labels,
            val_labels=val_labels,
            test_labels=test_labels,
            categorical_indicator=categorical_indicator,
            metadata=metadata,
        )

    metadata.update(feature_metadata)

    if was_downsampled:
        return _split_and_scale(
            dataset_key=spec.key,
            features=encoded_features,
            labels=encoded_target,
            seed=seed,
            exact_train_size=max_train_size,
            exact_val_size=max_val_size,
            exact_test_size=max_test_size,
            metadata=metadata,
        )
    return _split_and_scale(
        dataset_key=spec.key,
        features=encoded_features,
        labels=encoded_target,
        seed=seed,
        exact_train_size=None,
        exact_val_size=None,
        exact_test_size=None,
        metadata=metadata,
    )


def load_real_dataset(
    dataset_key: str,
    *,
    seed: int = 42,
    max_train_size: int = 20_000,
    max_val_size: int = 5_000,
    max_test_size: int = 5_000,
    subsample_threshold: int = 50_000,
    categorical_encoding: str = "ordinal",
    allow_multiclass_reduction: bool = True,
) -> DatasetBundle:
    if dataset_key not in REAL_DATASET_SPECS:
        raise KeyError(f"Unknown real dataset: {dataset_key}")
    return _load_real_dataset_from_spec(
        REAL_DATASET_SPECS[dataset_key],
        seed=seed,
        max_train_size=max_train_size,
        max_val_size=max_val_size,
        max_test_size=max_test_size,
        subsample_threshold=subsample_threshold,
        categorical_encoding=categorical_encoding,
        allow_multiclass_reduction=allow_multiclass_reduction,
    )


__all__ = [
    "DEFAULT_REAL_DATASETS",
    "OpenMLDatasetSpec",
    "REAL_DATASET_GROUP_TITLES",
    "REAL_DATASET_SPECS",
    "REAL_DATASET_TITLES",
    "load_real_dataset",
]
