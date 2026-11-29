"""Cloud feature extraction and same-instant solar record integration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from io import StringIO
from typing import Any

import cv2
import numpy as np
import pandas as pd


_CLOUD_FEATURE_COLUMNS = [
    "cloud_coverage_ratio",
    "cloud_coverage_percentage",
    "sky_coverage_percentage",
    "cloud_pixel_count",
    "sky_pixel_count",
    "total_valid_pixels",
    "cloud_mean_grayscale",
    "mean_cloud_brightness",
    "thin_cloud_candidate_ratio",
    "thin_cloud_candidate_pixel_count",
    "thin_cloud_candidate_region_count",
    "thin_cloud_candidate_region_area_pixels",
    "thin_cloud_largest_region_area_pixels",
    "dark_cloud_candidate_ratio",
    "dark_cloud_candidate_pixel_count",
    "dark_cloud_candidate_region_count",
    "dark_cloud_candidate_region_area_pixels",
    "dark_cloud_largest_region_area_pixels",
    "cloud_centroid_x",
    "cloud_centroid_y",
    "cloud_left_coverage_ratio",
    "cloud_right_coverage_ratio",
    "cloud_top_coverage_ratio",
    "cloud_bottom_coverage_ratio",
    "cloud_region_count",
    "cloud_region_area_pixels",
    "cloud_largest_region_area_pixels",
    "cloud_local_contrast_mean",
    "cloud_local_std_mean",
    "cloud_local_entropy_mean",
    "cloud_gradient_mean",
    "cloud_gradient_p90",
    "cloud_edge_pixel_count",
    "thin_candidate_local_std_mean",
    "thin_candidate_local_entropy_mean",
    "thin_candidate_gradient_mean",
    "thin_candidate_local_contrast_mean",
    "dark_candidate_local_std_mean",
    "dark_candidate_local_entropy_mean",
    "dark_candidate_gradient_mean",
    "ambiguous_available",
    "ambiguous_pixel_count",
    "ambiguous_region_ratio",
    "ambiguous_region_percentage",
]

_GRID_COLUMNS = [
    f"cloud_grid_r{row}_c{column}_coverage_ratio"
    for row in range(1, 4)
    for column in range(1, 4)
]

INTEGRATED_FEATURE_COLUMNS = [
    "image_name",
    "timestamp",
    "latitude",
    "longitude",
    "altitude_m",
    "timezone",
    "roi_width",
    "roi_height",
    *_CLOUD_FEATURE_COLUMNS,
    *_GRID_COLUMNS,
    "solar_zenith",
    "solar_azimuth",
    "solar_elevation",
    "clear_sky_ghi",
    "clear_sky_dni",
    "clear_sky_dhi",
]


def _mean(values: np.ndarray, selection: np.ndarray) -> float | None:
    samples = np.asarray(values, dtype=np.float32)[selection]
    samples = samples[np.isfinite(samples)]
    return float(np.mean(samples)) if samples.size else None


def _component_areas(mask: np.ndarray) -> list[int]:
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(mask, dtype=np.uint8), connectivity=8
    )
    return [int(area) for area in stats[1:count, cv2.CC_STAT_AREA]]


def extract_cloud_features(
    image_rgb: np.ndarray,
    processed: Mapping[str, Any],
) -> dict[str, Any]:
    """Measure visual cloud-mask and candidate-mask descriptors within the valid ROI.

    Candidate maps remain heuristic image descriptors. They do not measure cloud
    thickness, transmittance, or optical depth.
    """
    image = np.asarray(image_rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("Expected an RGB uint8 image.")

    mask = np.asarray(processed.get("mask"))
    valid_mask = np.asarray(processed.get("valid_mask"), dtype=bool)
    if mask.ndim != 2 or valid_mask.ndim != 2 or mask.shape != valid_mask.shape:
        raise ValueError("Selected cloud mask and valid ROI mask must have matching 2D shapes.")
    if image.shape[:2] != mask.shape:
        raise ValueError("Selected sky image and cloud mask dimensions must match.")

    valid_count = int(np.count_nonzero(valid_mask))
    cloud = (mask > 0) & valid_mask
    sky = valid_mask & ~cloud
    cloud_count = int(np.count_nonzero(cloud))
    sky_count = int(np.count_nonzero(sky))
    cloud_ratio = cloud_count / valid_count if valid_count else None

    grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    features = processed.get("features", {})
    illumination = features.get("illumination", {})
    brightness = np.asarray(illumination.get("brightness", np.empty((0, 0))))
    if brightness.shape != mask.shape:
        brightness = np.empty((0, 0), dtype=np.float32)

    texture = features.get("texture", {})
    texture_maps: dict[str, np.ndarray] = {}
    for name in ("local_contrast", "local_std", "local_entropy", "gradient"):
        values = np.asarray(texture.get(name, np.empty((0, 0))))
        if values.shape == mask.shape:
            texture_maps[name] = values

    candidate_masks: dict[str, np.ndarray | None] = {}
    for name in ("thin", "dark"):
        values = np.asarray(features.get(f"{name}_candidates", np.empty((0, 0))))
        candidate_masks[name] = (
            (values > 0) & valid_mask if values.shape == mask.shape else None
        )

    result: dict[str, Any] = {
        "roi_width": int(mask.shape[1]),
        "roi_height": int(mask.shape[0]),
        "cloud_coverage_ratio": cloud_ratio,
        "cloud_coverage_percentage": cloud_ratio * 100.0 if cloud_ratio is not None else None,
        "sky_coverage_percentage": (sky_count / valid_count * 100.0) if valid_count else None,
        "cloud_pixel_count": cloud_count,
        "sky_pixel_count": sky_count,
        "total_valid_pixels": valid_count,
        "cloud_mean_grayscale": _mean(grayscale, cloud),
        "mean_cloud_brightness": _mean(brightness, cloud) if brightness.size else None,
    }

    for name, prefix in (("thin", "thin_cloud"), ("dark", "dark_cloud")):
        candidate = candidate_masks[name]
        areas = _component_areas(candidate) if candidate is not None else []
        pixel_count = int(np.count_nonzero(candidate)) if candidate is not None else None
        result.update(
            {
                f"{prefix}_candidate_ratio": (
                    pixel_count / valid_count
                    if pixel_count is not None and valid_count else None
                ),
                f"{prefix}_candidate_pixel_count": pixel_count,
                f"{prefix}_candidate_region_count": len(areas) if candidate is not None else None,
                f"{prefix}_candidate_region_area_pixels": pixel_count,
                f"{prefix}_largest_region_area_pixels": max(areas) if areas else (
                    0 if candidate is not None else None
                ),
            }
        )

    rows = np.arange(mask.shape[0], dtype=np.float64)[:, None]
    columns = np.arange(mask.shape[1], dtype=np.float64)[None, :]
    if cloud_count:
        result["cloud_centroid_x"] = float(np.mean(np.broadcast_to(columns, mask.shape)[cloud]))
        result["cloud_centroid_y"] = float(np.mean(np.broadcast_to(rows, mask.shape)[cloud]))
    else:
        result["cloud_centroid_x"] = None
        result["cloud_centroid_y"] = None

    height, width = mask.shape
    horizontal_halves = (slice(None), slice(0, width // 2), slice(width // 2, width))
    vertical_halves = (slice(0, height // 2), slice(height // 2, height))
    for key, region in (
        ("cloud_left_coverage_ratio", (horizontal_halves[0], horizontal_halves[1])),
        ("cloud_right_coverage_ratio", (horizontal_halves[0], horizontal_halves[2])),
        ("cloud_top_coverage_ratio", (vertical_halves[0], slice(None))),
        ("cloud_bottom_coverage_ratio", (vertical_halves[1], slice(None))),
    ):
        region_valid = valid_mask[region]
        denominator = int(np.count_nonzero(region_valid))
        numerator = int(np.count_nonzero(cloud[region]))
        result[key] = numerator / denominator if denominator else None

    row_splits = np.array_split(np.arange(height), 3)
    column_splits = np.array_split(np.arange(width), 3)
    for row_index, row_ids in enumerate(row_splits, start=1):
        for column_index, column_ids in enumerate(column_splits, start=1):
            region = np.ix_(row_ids, column_ids)
            region_valid = valid_mask[region]
            denominator = int(np.count_nonzero(region_valid))
            result[f"cloud_grid_r{row_index}_c{column_index}_coverage_ratio"] = (
                int(np.count_nonzero(cloud[region])) / denominator if denominator else None
            )

    cloud_areas = _component_areas(cloud)
    result.update(
        {
            "cloud_region_count": len(cloud_areas),
            "cloud_region_area_pixels": cloud_count,
            "cloud_largest_region_area_pixels": max(cloud_areas) if cloud_areas else 0,
        }
    )
    for map_name, field_name in (
        ("local_contrast", "cloud_local_contrast_mean"),
        ("local_std", "cloud_local_std_mean"),
        ("local_entropy", "cloud_local_entropy_mean"),
        ("gradient", "cloud_gradient_mean"),
    ):
        result[field_name] = _mean(texture_maps[map_name], cloud) if map_name in texture_maps else None
    result["cloud_gradient_p90"] = (
        float(np.percentile(texture_maps["gradient"][cloud], 90))
        if "gradient" in texture_maps and np.any(cloud) else None
    )
    valid_gradient = texture_maps.get("gradient")
    gradient_threshold = (
        float(np.percentile(valid_gradient[valid_mask], 75))
        if valid_gradient is not None and valid_count else None
    )
    result["cloud_edge_pixel_count"] = (
        int(np.count_nonzero((valid_gradient >= gradient_threshold) & cloud))
        if valid_gradient is not None and gradient_threshold is not None else None
    )
    for candidate_name in ("thin", "dark"):
        candidate = candidate_masks[candidate_name]
        candidate_textures = ["local_std", "local_entropy", "gradient"]
        if candidate_name == "thin":
            candidate_textures.append("local_contrast")
        for texture_name in candidate_textures:
            field_name = f"{candidate_name}_candidate_{texture_name}_mean"
            result[field_name] = (
                _mean(texture_maps[texture_name], candidate)
                if candidate is not None and texture_name in texture_maps else None
            )

    selected_method = processed.get("methods", {}).get(
        processed.get("selected_method"), {}
    )
    ambiguity = selected_method.get("ambiguous")
    score = selected_method.get("score")
    ambiguity_available = (
        score is not None
        and np.asarray(score).shape == mask.shape
        and isinstance(ambiguity, np.ndarray)
        and ambiguity.shape == mask.shape
    )
    if ambiguity_available:
        ambiguous_count = int(np.count_nonzero((ambiguity > 0) & valid_mask))
        ambiguity_ratio = ambiguous_count / valid_count if valid_count else None
    else:
        ambiguous_count = None
        ambiguity_ratio = None
    result.update(
        {
            "ambiguous_available": bool(ambiguity_available),
            "ambiguous_pixel_count": ambiguous_count,
            "ambiguous_region_ratio": ambiguity_ratio,
            "ambiguous_region_percentage": (
                ambiguity_ratio * 100.0 if ambiguity_ratio is not None else None
            ),
        }
    )
    return result


def build_integrated_feature_record(
    cloud_features: Mapping[str, Any],
    solar_results: pd.DataFrame,
    *,
    observation_timestamp: datetime | pd.Timestamp,
    image_name: str,
    latitude: float,
    longitude: float,
    altitude_m: float,
    timezone: str,
) -> dict[str, Any]:
    """Join one image's cloud features to solar values at the identical timestamp."""
    if not isinstance(solar_results.index, pd.DatetimeIndex) or solar_results.index.tz is None:
        raise ValueError("Solar results must use a timezone-aware DatetimeIndex.")
    if len(solar_results) != 1:
        raise ValueError("Exactly one solar observation is required for one image record.")
    timestamp = solar_results.index[0]
    try:
        expected_timestamp = pd.Timestamp(observation_timestamp)
        if expected_timestamp.tzinfo is None:
            expected_timestamp = expected_timestamp.tz_localize(
                timezone, ambiguous="raise", nonexistent="raise"
            )
        else:
            expected_timestamp = expected_timestamp.tz_convert(timezone)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid observation timestamp for integration: {exc}") from exc
    if timestamp != expected_timestamp:
        raise ValueError(
            "Image and solar timestamps do not match; the exact image observation "
            "timestamp is required for integration."
        )
    required = (
        "solar_zenith", "solar_azimuth", "solar_elevation", "ghi", "dni", "dhi"
    )
    if any(column not in solar_results.columns for column in required):
        raise ValueError("Solar results are missing required position or clear-sky columns.")
    row = solar_results.iloc[0]
    record = {
        "image_name": image_name,
        "timestamp": timestamp.isoformat(),
        "latitude": float(latitude),
        "longitude": float(longitude),
        "altitude_m": float(altitude_m),
        "timezone": str(timestamp.tz),
        "roi_width": int(cloud_features.get("roi_width", 0)),
        "roi_height": int(cloud_features.get("roi_height", 0)),
        **{key: cloud_features.get(key) for key in _CLOUD_FEATURE_COLUMNS},
        **{key: cloud_features.get(key) for key in _GRID_COLUMNS},
        "solar_zenith": float(row["solar_zenith"]),
        "solar_azimuth": float(row["solar_azimuth"]),
        "solar_elevation": float(row["solar_elevation"]),
        "clear_sky_ghi": float(row["ghi"]),
        "clear_sky_dni": float(row["dni"]),
        "clear_sky_dhi": float(row["dhi"]),
    }
    return record


def integrated_records_to_csv(records: Sequence[Mapping[str, Any]]) -> bytes:
    """Serialize one or more numeric observation records with timestamps intact."""
    if not records:
        raise ValueError("At least one integrated observation record is required.")
    frame = pd.DataFrame.from_records(records, columns=INTEGRATED_FEATURE_COLUMNS)
    output = StringIO()
    frame.to_csv(output, index=False, lineterminator="\n")
    return output.getvalue().encode("utf-8")
