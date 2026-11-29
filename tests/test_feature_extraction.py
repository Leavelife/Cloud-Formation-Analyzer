from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from core.acquisition import extract_image_capture_timestamp
from core.feature_extraction import (
    build_integrated_feature_record,
    extract_cloud_features,
    integrated_records_to_csv,
)
from core.pipeline import process_image
from core.solar_calculation import calculate_solar_parameters_at
from pages.feature_analysis import _manual_timestamp


def _processed_result(
    image: np.ndarray,
    mask: np.ndarray,
    valid: np.ndarray,
    *,
    thin: np.ndarray | None = None,
    dark: np.ndarray | None = None,
    ambiguous: np.ndarray | None = None,
) -> dict:
    height, width = mask.shape
    gray = image[:, :, 0].astype(np.float32) / 255.0
    return {
        "mask": mask,
        "valid_mask": valid,
        "selected_method": "test method",
        "methods": {
            "test method": {
                "score": np.zeros(mask.shape, dtype=np.float32) if ambiguous is not None else None,
                "ambiguous": ambiguous if ambiguous is not None else np.zeros(mask.shape, dtype=np.uint8),
            }
        },
        "features": {
            "illumination": {"brightness": gray},
            "texture": {
                "local_contrast": gray - 0.5,
                "local_std": gray / 2,
                "local_entropy": gray,
                "gradient": gray * 2,
            },
            "thin_candidates": thin if thin is not None else np.zeros(mask.shape, dtype=np.uint8),
            "dark_candidates": dark if dark is not None else np.zeros(mask.shape, dtype=np.uint8),
        },
    }


def test_cloud_features_exclude_invalid_roi_pixels_and_summarize_candidates():
    image = np.full((6, 9, 3), 200, dtype=np.uint8)
    mask = np.zeros((6, 9), dtype=np.uint8)
    mask[0, 0] = 255
    mask[1, 1] = 255
    valid = np.ones(mask.shape, dtype=bool)
    valid[0, 0] = False
    thin = np.zeros(mask.shape, dtype=np.uint8)
    thin[1, 1] = 255
    thin[1, 2] = 255
    thin[0, 0] = 255
    dark = np.zeros(mask.shape, dtype=np.uint8)
    dark[4, 4] = 255
    ambiguous = np.zeros(mask.shape, dtype=np.uint8)
    ambiguous[3, 3] = 255

    features = extract_cloud_features(
        image,
        _processed_result(image, mask, valid, thin=thin, dark=dark, ambiguous=ambiguous),
    )

    assert features["cloud_pixel_count"] == 1
    assert features["sky_pixel_count"] == 52
    assert features["total_valid_pixels"] == 53
    assert features["cloud_coverage_ratio"] == pytest.approx(1 / 53)
    assert features["cloud_coverage_percentage"] == pytest.approx(100 / 53)
    assert features["sky_coverage_percentage"] == pytest.approx(5200 / 53)
    assert features["cloud_mean_grayscale"] == pytest.approx(200)
    assert features["mean_cloud_brightness"] == pytest.approx(200 / 255)
    assert features["thin_cloud_candidate_pixel_count"] == 2
    assert features["thin_cloud_candidate_ratio"] == pytest.approx(2 / 53)
    assert features["thin_cloud_candidate_region_area_pixels"] == 2
    assert features["dark_cloud_candidate_region_count"] == 1
    assert features["dark_cloud_candidate_region_area_pixels"] == 1
    assert features["cloud_centroid_x"] == pytest.approx(1)
    assert features["cloud_centroid_y"] == pytest.approx(1)
    assert features["ambiguous_available"]
    assert features["ambiguous_pixel_count"] == 1
    assert features["ambiguous_region_ratio"] == pytest.approx(1 / 53)
    assert features["cloud_grid_r1_c1_coverage_ratio"] == pytest.approx(1 / 5)


@pytest.mark.parametrize(("height", "width"), [(3, 5), (7, 4)])
def test_cloud_features_support_different_roi_shapes_and_clear_sky_masks(height, width):
    image = np.full((height, width, 3), 210, dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)
    valid = np.ones((height, width), dtype=bool)
    features = extract_cloud_features(image, _processed_result(image, mask, valid))

    assert features["cloud_coverage_ratio"] == 0
    assert features["cloud_coverage_percentage"] == 0
    assert features["sky_coverage_percentage"] == 100
    assert features["cloud_mean_grayscale"] is None
    assert features["cloud_centroid_x"] is None
    assert features["thin_cloud_candidate_ratio"] == 0
    assert features["dark_cloud_candidate_ratio"] == 0
    assert len([key for key in features if key.startswith("cloud_grid_")]) == 9


@pytest.mark.parametrize("brightness", [245, 180, 85])
def test_mean_grayscale_and_brightness_reflect_segmented_white_or_gray_cloud(brightness):
    image = np.full((3, 5, 3), 30, dtype=np.uint8)
    image[1, 2] = brightness
    mask = np.zeros((3, 5), dtype=np.uint8)
    mask[1, 2] = 255
    valid = np.ones(mask.shape, dtype=bool)

    features = extract_cloud_features(image, _processed_result(image, mask, valid))

    assert features["cloud_mean_grayscale"] == pytest.approx(brightness, abs=1)
    assert features["mean_cloud_brightness"] == pytest.approx(brightness / 255)


def test_empty_valid_region_returns_unavailable_ratios_not_division_errors():
    image = np.full((3, 5, 3), 80, dtype=np.uint8)
    mask = np.zeros((3, 5), dtype=np.uint8)
    valid = np.zeros(mask.shape, dtype=bool)

    features = extract_cloud_features(image, _processed_result(image, mask, valid))

    assert features["total_valid_pixels"] == 0
    assert features["cloud_coverage_ratio"] is None
    assert features["cloud_coverage_percentage"] is None
    assert features["sky_coverage_percentage"] is None
    assert features["thin_cloud_candidate_ratio"] is None
    assert features["cloud_grid_r1_c1_coverage_ratio"] is None
    assert features["cloud_left_coverage_ratio"] is None
    assert features["ambiguous_region_ratio"] is None


def test_cloud_feature_extraction_rejects_misaligned_image_and_masks():
    image = np.zeros((3, 5, 3), dtype=np.uint8)
    mask = np.zeros((3, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="dimensions must match"):
        extract_cloud_features(image, _processed_result(image, mask, np.ones(mask.shape, bool)))

    mask = np.zeros((3, 5), dtype=np.uint8)
    result = _processed_result(image, mask, np.ones(mask.shape, bool))
    with pytest.raises(ValueError, match="matching 2D shapes"):
        extract_cloud_features(image, {**result, "valid_mask": np.ones((3, 4), bool)})


def test_extraction_consumes_existing_pipeline_roi_and_masks_without_realignment():
    image = np.full((12, 14, 3), (40, 100, 180), dtype=np.uint8)
    image[:, 7:] = (240, 240, 240)
    processed = process_image(
        image,
        {
            "method": "HSV",
            "morph": "None",
            "kernel": 3,
            "h_min": 0,
            "h_max": 180,
            "s_min": 0,
            "s_max": 85,
            "v_min": 150,
            "v_max": 255,
            "lab_l_min": 170,
            "lab_chroma_max": 28,
            "superpixel_count": 20,
        },
        sky_roi=(2, 1, 13, 11),
        polygon_points=[(2, 1), (12, 1), (12, 10), (2, 10)],
    )

    extracted = extract_cloud_features(processed["source"], processed)

    assert extracted["roi_width"] == 11
    assert extracted["roi_height"] == 10
    assert extracted["total_valid_pixels"] == np.count_nonzero(processed["valid_mask"])
    assert extracted["cloud_pixel_count"] == processed["cloud_pixels"]


def test_exact_solar_timestamp_matches_image_instant_and_converts_timezone():
    observed = datetime(2024, 6, 21, 12, 34, 17)
    result = calculate_solar_parameters_at(
        -7.9666, 112.6326, 500, "Asia/Jakarta", observed
    )

    assert len(result) == 1
    assert result.index[0].strftime("%Y-%m-%d %H:%M:%S%z") == "2024-06-21 12:34:17+0700"
    assert result.iloc[0]["solar_elevation"] > 0
    assert result.iloc[0]["ghi"] > 0

    converted = calculate_solar_parameters_at(
        -7.9666, 112.6326, 500, "Asia/Jakarta",
        pd.Timestamp("2024-06-21 05:34:17+00:00"),
    )
    assert converted.index[0] == result.index[0]


def test_record_rejects_timestamp_mismatch_and_csv_preserves_numeric_values():
    solar_results = calculate_solar_parameters_at(
        -7.9666, 112.6326, 500, "Asia/Jakarta",
        datetime(2024, 6, 21, 12, 0),
    )
    cloud_features = {
        "cloud_coverage_ratio": 0.25,
        "cloud_coverage_percentage": 25.0,
        "sky_coverage_percentage": 75.0,
        "cloud_pixel_count": 1,
        "sky_pixel_count": 3,
        "total_valid_pixels": 4,
        "ambiguous_region_ratio": None,
    }
    record_arguments = {
        "cloud_features": cloud_features,
        "solar_results": solar_results,
        "image_name": "sky.jpg",
        "latitude": -7.9666,
        "longitude": 112.6326,
        "altitude_m": 500,
        "timezone": "Asia/Jakarta",
    }
    with pytest.raises(ValueError, match="timestamps do not match"):
        build_integrated_feature_record(
            **record_arguments,
            observation_timestamp=datetime(2024, 6, 21, 13, 0),
        )

    record = build_integrated_feature_record(
        **record_arguments,
        observation_timestamp=datetime(2024, 6, 21, 12, 0),
    )
    second_record = {**record, "image_name": "second.jpg"}
    exported = pd.read_csv(
        BytesIO(integrated_records_to_csv([record, second_record]))
    )

    assert len(exported) == 2
    assert exported.loc[0, "timestamp"].endswith("+07:00")
    assert exported.loc[0, "cloud_coverage_ratio"] == pytest.approx(0.25)
    assert exported["ambiguous_region_ratio"].isna().all()
    assert pd.api.types.is_numeric_dtype(exported["cloud_coverage_ratio"])
    assert pd.api.types.is_numeric_dtype(exported["clear_sky_ghi"])


def test_exif_capture_timestamp_is_used_without_falling_back_to_current_time():
    image = Image.new("RGB", (2, 2))
    assert extract_image_capture_timestamp(image) is None
    exif = image.getexif()
    exif[306] = "2024:06:21 12:34:17"
    image.info["exif"] = exif.tobytes()
    encoded = BytesIO()
    image.save(encoded, format="JPEG", exif=exif)
    encoded.seek(0)

    with Image.open(encoded) as loaded:
        captured = extract_image_capture_timestamp(loaded)

    assert captured == datetime(2024, 6, 21, 12, 34, 17)


def test_manual_timestamp_requires_date_and_time_and_parses_local_values():
    with pytest.raises(ValueError, match="Enter both"):
        _manual_timestamp("", "")
    assert _manual_timestamp("2024-06-21", "12:34:17") == datetime(2024, 6, 21, 12, 34, 17)
