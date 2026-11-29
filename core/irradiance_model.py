"""Train-only-imputed ridge regression for clear-sky-index estimation."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import Any

import numpy as np
import pandas as pd

from core.irradiance_estimation import (
    MIN_CLEAR_SKY_GHI_W_M2,
    MIN_SOLAR_ELEVATION_DEGREES,
    MODEL_FEATURE_NAMES,
    estimate_coverage_baseline,
    operating_status,
    prepare_model_features,
    validate_solar_inputs,
)

TARGET_COLUMN = "actual_ghi_w_m2"
_RIDGE_ALPHA = 1.0


@dataclass(frozen=True)
class RidgeClearSkyIndexModel:
    feature_names: tuple[str, ...]
    medians: np.ndarray
    means: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    alpha: float


def _chronological_group_split(
    timestamps: pd.Series,
    sequence_ids: pd.Series | None,
    local_days: pd.Series,
    test_fraction: float,
) -> tuple[np.ndarray, np.ndarray]:
    parents = list(range(len(timestamps)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        parents[find(second)] = find(first)

    seen_days: dict[str, int] = {}
    seen_sequences: dict[str, int] = {}
    for index, local_day in enumerate(local_days.astype(str)):
        if local_day in seen_days:
            union(index, seen_days[local_day])
        else:
            seen_days[local_day] = index
        if sequence_ids is not None:
            sequence_id = str(sequence_ids.iloc[index]).strip()
            if sequence_id and sequence_id.lower() != "nan":
                if sequence_id in seen_sequences:
                    union(index, seen_sequences[sequence_id])
                else:
                    seen_sequences[sequence_id] = index
    groups = np.asarray([find(index) for index in range(len(timestamps))])
    group_frame = pd.DataFrame(
        {"group": groups, "timestamp": timestamps}
    ).groupby("group", sort=False)["timestamp"].max().sort_values()
    group_names = group_frame.index.to_list()
    if len(group_names) < 2:
        raise ValueError(
            "At least two independent observation days/sequences are required "
            "for a leakage-resistant chronological train-test split."
        )
    test_group_count = max(1, int(ceil(len(group_names) * test_fraction)))
    test_group_count = min(test_group_count, len(group_names) - 1)
    test_groups = set(group_names[-test_group_count:])
    group_values = np.asarray(groups)
    test_mask = np.isin(group_values, list(test_groups))
    return np.flatnonzero(~test_mask), np.flatnonzero(test_mask)


def _fit_ridge(
    matrix: np.ndarray,
    target: np.ndarray,
    alpha: float,
) -> RidgeClearSkyIndexModel:
    finite_columns = np.any(np.isfinite(matrix), axis=0)
    if not np.any(finite_columns):
        raise ValueError("No usable solar or CFA features are available for model training.")
    matrix = matrix[:, finite_columns]
    feature_names = tuple(
        name for name, usable in zip(MODEL_FEATURE_NAMES, finite_columns) if usable
    )
    medians = np.nanmedian(matrix, axis=0)
    matrix = np.where(np.isfinite(matrix), matrix, medians)
    means = np.mean(matrix, axis=0)
    scales = np.std(matrix, axis=0)
    scales[scales < 1e-12] = 1.0
    standardized = (matrix - means) / scales
    design = np.column_stack((np.ones(len(standardized)), standardized))
    penalty = np.eye(design.shape[1], dtype=np.float64) * alpha
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T @ design + penalty,
        design.T @ target,
    )
    return RidgeClearSkyIndexModel(
        feature_names=feature_names,
        medians=medians,
        means=means,
        scales=scales,
        coefficients=coefficients,
        alpha=alpha,
    )


def _predict_clear_sky_index(
    record: dict[str, Any],
    model: RidgeClearSkyIndexModel,
) -> float:
    all_values = prepare_model_features(record)
    feature_indices = [MODEL_FEATURE_NAMES.index(name) for name in model.feature_names]
    values = all_values[feature_indices]
    values = np.where(np.isfinite(values), values, model.medians)
    standardized = (values - model.means) / model.scales
    design = np.concatenate(([1.0], standardized))
    prediction = float(design @ model.coefficients)
    if not np.isfinite(prediction):
        raise ValueError("Model produced a non-finite clear-sky-index prediction.")
    return max(0.0, prediction)


def predict_ghi(
    record: dict[str, Any],
    model: RidgeClearSkyIndexModel,
) -> dict[str, Any]:
    """Predict GHI from a trained clear-sky-index model; no upper Kc cap is imposed."""
    solar = validate_solar_inputs(record)
    status, reason = operating_status(solar)
    if status != "ready":
        return {
            "status": status,
            "reason": reason,
            "method": "trained_ridge_clear_sky_index",
            "estimated_ghi": None,
            "cloud_correction_factor": None,
            "clear_sky_ghi": solar["clear_sky_ghi"],
        }
    clear_sky_index = _predict_clear_sky_index(record, model)
    return {
        "status": "estimated",
        "reason": None,
        "method": "trained_ridge_clear_sky_index",
        "estimated_ghi": solar["clear_sky_ghi"] * clear_sky_index,
        "cloud_correction_factor": clear_sky_index,
        "clear_sky_ghi": solar["clear_sky_ghi"],
    }


def train_clear_sky_index_model(
    dataset: pd.DataFrame,
    *,
    test_fraction: float = 0.2,
    alpha: float = _RIDGE_ALPHA,
) -> dict[str, Any]:
    """Fit a ridge model from paired CFA/pvlib features and actual GHI labels.

    The held-out split is chronological and keeps each date or supplied sequence
    together. All imputation and scaling statistics are fitted on training rows.
    """
    if not isinstance(dataset, pd.DataFrame) or dataset.empty:
        raise ValueError("Upload a non-empty labeled observation CSV.")
    if TARGET_COLUMN not in dataset.columns:
        raise ValueError(f"Dataset must contain measured target column '{TARGET_COLUMN}'.")
    if "timestamp" not in dataset.columns:
        raise ValueError("Dataset must contain timezone-aware or local 'timestamp' values.")
    required_solar_columns = (
        "clear_sky_ghi", "clear_sky_dni", "clear_sky_dhi",
        "solar_zenith", "solar_azimuth", "solar_elevation",
    )
    missing_columns = [name for name in required_solar_columns if name not in dataset.columns]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required pvlib columns: " + ", ".join(missing_columns)
        )
    try:
        fraction = float(test_fraction)
        ridge_alpha = float(alpha)
    except (TypeError, ValueError) as exc:
        raise ValueError("Test fraction and ridge alpha must be numeric.") from exc
    if not 0 < fraction < 0.5:
        raise ValueError("Test fraction must be greater than 0 and less than 0.5.")
    if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError("Ridge alpha must be finite and greater than zero.")

    records = dataset.to_dict(orient="records")
    timestamps = pd.to_datetime(dataset["timestamp"], errors="coerce", utc=True)
    actual = pd.to_numeric(dataset[TARGET_COLUMN], errors="coerce").to_numpy(dtype=np.float64)
    solar_values = {
        key: pd.to_numeric(dataset[key], errors="coerce").to_numpy(dtype=np.float64)
        for key in required_solar_columns
    }
    clear_sky = solar_values["clear_sky_ghi"]
    elevation = solar_values["solar_elevation"]
    solar_valid = np.ones(len(dataset), dtype=bool)
    for index, record in enumerate(records):
        try:
            validate_solar_inputs(record)
        except ValueError:
            solar_valid[index] = False
    eligible = (
        timestamps.notna().to_numpy()
        & np.isfinite(actual)
        & (actual >= 0)
        & solar_valid
    )
    eligible &= (
        np.isfinite(clear_sky)
        & (clear_sky > MIN_CLEAR_SKY_GHI_W_M2)
        & np.isfinite(elevation)
        & (elevation >= MIN_SOLAR_ELEVATION_DEGREES)
    )
    valid_indices = np.flatnonzero(eligible)
    if valid_indices.size < 3:
        raise ValueError(
            "At least three valid daytime labeled observations are required; "
            "nighttime and low-sun samples are excluded."
        )
    valid_records = [records[index] for index in valid_indices]
    valid_timestamps = timestamps.iloc[valid_indices].reset_index(drop=True)
    local_days = (
        dataset.iloc[valid_indices]["timestamp"]
        .astype(str)
        .str.slice(0, 10)
        .reset_index(drop=True)
    )
    valid_actual = actual[valid_indices]
    valid_clear = clear_sky[valid_indices]
    valid_kc = valid_actual / valid_clear
    if not np.isfinite(valid_kc).all() or np.any(valid_kc < 0):
        raise ValueError("Measured GHI must produce finite, non-negative clear-sky indices.")

    sequence_ids = (
        dataset.iloc[valid_indices]["sequence_id"].reset_index(drop=True)
        if "sequence_id" in dataset.columns else None
    )
    train_indices, test_indices = _chronological_group_split(
        valid_timestamps,
        sequence_ids,
        local_days,
        fraction,
    )
    matrix = np.vstack([prepare_model_features(record) for record in valid_records])
    model = _fit_ridge(matrix[train_indices], valid_kc[train_indices], ridge_alpha)
    test_predictions_kc = np.asarray(
        [_predict_clear_sky_index(valid_records[index], model) for index in test_indices],
        dtype=np.float64,
    )
    test_estimated_ghi = valid_clear[test_indices] * test_predictions_kc

    baseline_predictions: list[float] = []
    for index in test_indices:
        try:
            result = estimate_coverage_baseline(valid_records[index])
        except ValueError:
            baseline_predictions.append(np.nan)
        else:
            baseline_predictions.append(result["estimated_ghi"])
    return {
        "model": model,
        "test_indices": test_indices,
        "test_actual_ghi": valid_actual[test_indices],
        "test_estimated_ghi": test_estimated_ghi,
        "test_baseline_ghi": np.asarray(baseline_predictions, dtype=np.float64),
        "test_timestamps": valid_timestamps.iloc[test_indices].reset_index(drop=True),
        "training_sample_count": int(train_indices.size),
        "test_sample_count": int(test_indices.size),
        "excluded_sample_count": int(len(dataset) - len(valid_indices)),
        "training_last_timestamp": valid_timestamps.iloc[train_indices].max().isoformat(),
        "test_first_timestamp": valid_timestamps.iloc[test_indices].min().isoformat(),
        "model_feature_names": model.feature_names,
        "target_definition": "actual_ghi_w_m2 / clear_sky_ghi",
        "split_definition": (
            f"chronological {1.0 - fraction:.0%}/{fraction:.0%} split grouped by connected "
            "local observation days and sequence_id values"
        ),
    }
