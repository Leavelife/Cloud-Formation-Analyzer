"""Transparent cloud-coverage baseline and shared irradiance feature preparation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import cos, log1p, pi, sin
from typing import Any

import numpy as np


MIN_CLEAR_SKY_GHI_W_M2 = 20.0
MIN_SOLAR_ELEVATION_DEGREES = 3.0

SOLAR_FIELDS = (
    "clear_sky_ghi",
    "clear_sky_dni",
    "clear_sky_dhi",
    "solar_zenith",
    "solar_azimuth",
    "solar_elevation",
)

_GRID_FIELDS = tuple(
    f"cloud_grid_r{row}_c{column}_coverage_ratio"
    for row in range(1, 4)
    for column in range(1, 4)
)

MODEL_FEATURE_NAMES = (
    "cloud_coverage_ratio",
    "thin_cloud_candidate_ratio",
    "dark_cloud_candidate_ratio",
    "mean_cloud_brightness",
    "cloud_local_contrast_mean",
    "cloud_local_std_mean",
    "cloud_local_entropy_mean",
    "cloud_gradient_mean",
    "thin_candidate_local_contrast_mean",
    "thin_candidate_local_std_mean",
    "thin_candidate_local_entropy_mean",
    "thin_candidate_gradient_mean",
    "dark_candidate_local_std_mean",
    "dark_candidate_local_entropy_mean",
    "dark_candidate_gradient_mean",
    "ambiguous_region_ratio",
    "cloud_centroid_x_normalized",
    "cloud_centroid_y_normalized",
    *_GRID_FIELDS,
    "solar_zenith_sin",
    "solar_zenith_cos",
    "solar_azimuth_sin",
    "solar_azimuth_cos",
    "solar_elevation_normalized",
    "log_clear_sky_ghi",
    "log_clear_sky_dni",
    "log_clear_sky_dhi",
    "timestamp_hour_sin",
    "timestamp_hour_cos",
)


def _finite_number(record: Mapping[str, Any], key: str) -> float | None:
    value = record.get(key)
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def validate_solar_inputs(record: Mapping[str, Any]) -> dict[str, float]:
    """Validate solar fields required by the estimator; raise on absent/bad inputs."""
    solar: dict[str, float] = {}
    for key in SOLAR_FIELDS:
        value = _finite_number(record, key)
        if value is None:
            raise ValueError(f"Missing or invalid solar parameter: {key}.")
        solar[key] = value
    if solar["clear_sky_ghi"] < 0 or solar["clear_sky_dni"] < 0 or solar["clear_sky_dhi"] < 0:
        raise ValueError("Clear-sky irradiance parameters cannot be negative.")
    if not 0 <= solar["solar_zenith"] <= 180:
        raise ValueError("Solar zenith must be between 0 and 180 degrees.")
    if not 0 <= solar["solar_azimuth"] <= 360:
        raise ValueError("Solar azimuth must be between 0 and 360 degrees.")
    if not -90 <= solar["solar_elevation"] <= 90:
        raise ValueError("Solar elevation must be between -90 and 90 degrees.")
    return solar


def operating_status(solar: Mapping[str, float]) -> tuple[str, str | None]:
    """Return whether the observation is usable for daytime estimation."""
    if solar["solar_elevation"] <= 0:
        return "nighttime", "Sun is at or below the horizon; GHI estimation is unavailable."
    if solar["solar_elevation"] < MIN_SOLAR_ELEVATION_DEGREES:
        return (
            "low_solar_elevation",
            f"Solar elevation is below {MIN_SOLAR_ELEVATION_DEGREES:.1f}°; "
            "clear-sky reference sensitivity is too high for this estimate.",
        )
    if solar["clear_sky_ghi"] <= MIN_CLEAR_SKY_GHI_W_M2:
        return (
            "low_clear_sky_irradiance",
            f"Clear-sky GHI is at or below {MIN_CLEAR_SKY_GHI_W_M2:.1f} W/m².",
        )
    return "ready", None


def estimate_coverage_baseline(
    record: Mapping[str, Any],
    *,
    attenuation_strength: float = 1.0,
) -> dict[str, Any]:
    """Estimate GHI with the documented preliminary coverage-only baseline.

    GHI_estimated = GHI_clear * (1 - attenuation_strength * CCR).
    The default strength of 1 reproduces the requested reference formula. This
    coefficient is an explicit user assumption, not a fitted or validated value.
    """
    try:
        strength = float(attenuation_strength)
    except (TypeError, ValueError) as exc:
        raise ValueError("Attenuation strength must be numeric and between 0 and 1.") from exc
    if not np.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("Attenuation strength must be finite and between 0 and 1.")

    solar = validate_solar_inputs(record)
    status, reason = operating_status(solar)
    if status != "ready":
        return {
            "status": status,
            "reason": reason,
            "method": "coverage_baseline",
            "estimated_ghi": None,
            "cloud_correction_factor": None,
            "clear_sky_ghi": solar["clear_sky_ghi"],
        }

    coverage = _finite_number(record, "cloud_coverage_ratio")
    if coverage is None:
        raise ValueError("Cloud coverage ratio is unavailable; baseline estimation cannot run.")
    if not 0 <= coverage <= 1:
        raise ValueError("Cloud coverage ratio must be between 0 and 1.")
    correction = 1.0 - strength * coverage
    return {
        "status": "estimated",
        "reason": None,
        "method": "coverage_baseline",
        "estimated_ghi": solar["clear_sky_ghi"] * correction,
        "cloud_correction_factor": correction,
        "clear_sky_ghi": solar["clear_sky_ghi"],
        "attenuation_strength": strength,
    }


def _timestamp_hour(record: Mapping[str, Any]) -> float | None:
    value = record.get("timestamp")
    if not value:
        return None
    try:
        import pandas as pd

        timestamp = pd.Timestamp(value)
    except (TypeError, ValueError):
        return None
    if pd.isna(timestamp):
        return None
    return (
        timestamp.hour
        + timestamp.minute / 60.0
        + timestamp.second / 3600.0
        + timestamp.microsecond / 3_600_000_000.0
    )


def prepare_model_features(record: Mapping[str, Any]) -> np.ndarray:
    """Encode one integrated observation; unavailable cloud fields stay NaN.

    Missing-feature imputation is learned from training rows by the model module.
    """
    solar = validate_solar_inputs(record)
    hour = _timestamp_hour(record)
    width = _finite_number(record, "roi_width")
    height = _finite_number(record, "roi_height")
    centroid_x = _finite_number(record, "cloud_centroid_x")
    centroid_y = _finite_number(record, "cloud_centroid_y")
    zenith = solar["solar_zenith"] * pi / 180.0
    azimuth = solar["solar_azimuth"] * pi / 180.0
    values: dict[str, float] = {
        "cloud_coverage_ratio": np.nan,
        "thin_cloud_candidate_ratio": np.nan,
        "dark_cloud_candidate_ratio": np.nan,
        "mean_cloud_brightness": np.nan,
        "cloud_local_contrast_mean": np.nan,
        "cloud_local_std_mean": np.nan,
        "cloud_local_entropy_mean": np.nan,
        "cloud_gradient_mean": np.nan,
        "thin_candidate_local_contrast_mean": np.nan,
        "thin_candidate_local_std_mean": np.nan,
        "thin_candidate_local_entropy_mean": np.nan,
        "thin_candidate_gradient_mean": np.nan,
        "dark_candidate_local_std_mean": np.nan,
        "dark_candidate_local_entropy_mean": np.nan,
        "dark_candidate_gradient_mean": np.nan,
        "ambiguous_region_ratio": np.nan,
        "cloud_centroid_x_normalized": (
            centroid_x / max(width - 1, 1)
            if centroid_x is not None and width is not None and width > 0 else np.nan
        ),
        "cloud_centroid_y_normalized": (
            centroid_y / max(height - 1, 1)
            if centroid_y is not None and height is not None and height > 0 else np.nan
        ),
        "solar_zenith_sin": sin(zenith),
        "solar_zenith_cos": cos(zenith),
        "solar_azimuth_sin": sin(azimuth),
        "solar_azimuth_cos": cos(azimuth),
        "solar_elevation_normalized": solar["solar_elevation"] / 90.0,
        "log_clear_sky_ghi": log1p(solar["clear_sky_ghi"]),
        "log_clear_sky_dni": log1p(solar["clear_sky_dni"]),
        "log_clear_sky_dhi": log1p(solar["clear_sky_dhi"]),
        "timestamp_hour_sin": sin(2 * pi * hour / 24) if hour is not None else np.nan,
        "timestamp_hour_cos": cos(2 * pi * hour / 24) if hour is not None else np.nan,
    }
    for key in ("cloud_coverage_ratio", "thin_cloud_candidate_ratio",
                "dark_cloud_candidate_ratio", "mean_cloud_brightness",
                "cloud_local_contrast_mean", "cloud_local_std_mean",
                "cloud_local_entropy_mean", "cloud_gradient_mean",
                "thin_candidate_local_contrast_mean",
                "thin_candidate_local_std_mean",
                "thin_candidate_local_entropy_mean",
                "thin_candidate_gradient_mean",
                "dark_candidate_local_std_mean",
                "dark_candidate_local_entropy_mean",
                "dark_candidate_gradient_mean",
                "ambiguous_region_ratio", *_GRID_FIELDS):
        number = _finite_number(record, key)
        if number is not None:
            values[key] = number
    return np.asarray([values.get(name, np.nan) for name in MODEL_FEATURE_NAMES], dtype=np.float64)


def prepare_model_matrix(
    records: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    """Prepare a set of records into the stable model feature order."""
    if not records:
        return np.empty((0, len(MODEL_FEATURE_NAMES)), dtype=np.float64)
    return np.vstack([prepare_model_features(record) for record in records])
