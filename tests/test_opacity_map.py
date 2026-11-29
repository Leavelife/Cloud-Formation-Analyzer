"""Tests for the single-image cloud type and opacity map."""

import cv2
import numpy as np
import pytest

from core.context import normalize_supporting_context
from core.opacity import CLEAR, THICK, THIN, classify_cloud_opacity
from core.pipeline import process_image


def _blue_scene() -> np.ndarray:
    return np.full((48, 64, 3), [80, 145, 210], dtype=np.uint8)


def test_clear_blue_sky_is_almost_entirely_clear():
    result = classify_cloud_opacity(_blue_scene())
    breakdown = result["breakdown"]
    assert breakdown["cloud_cover_percent"] < 5.0
    assert breakdown["clear_percent"] > 95.0
    assert result["diagnostics"]["supporting_context_used"] is False
    assert result["diagnostics"]["clear_sky_reference"] == "blue_reference"
    assert "1–2" in result["diagnostics"]["chapters"][0]["chapter"]


def test_white_and_translucent_regions_receive_distinct_classes():
    image = _blue_scene()
    image[12:38, 15:48] = [230, 232, 235]
    blend = (0.55 * np.array([80, 145, 210]) + 0.45 * np.array([230, 232, 235])).astype(np.uint8)
    image[4:10, 8:56] = blend
    result = classify_cloud_opacity(image)
    labels = result["labels"]
    assert np.mean(labels[16:34, 20:43] == THICK) > 0.8
    assert np.mean(labels[5:9, 12:52] == THIN) > 0.8
    assert np.mean(labels[40:47, 1:8] == CLEAR) > 0.9
    breakdown = result["breakdown"]
    assert breakdown["clear_percent"] + breakdown["thin_percent"] + breakdown["thick_percent"] == pytest.approx(100.0)
    assert breakdown["cloud_cover_percent"] == pytest.approx(
        breakdown["thin_percent"] + breakdown["thick_percent"]
    )


def test_dark_opaque_region_is_thick_and_speckle_is_removed():
    image = _blue_scene()
    image[40, 4] = [255, 255, 255]
    result = classify_cloud_opacity(image)
    assert int(np.count_nonzero(result["labels"] == THICK)) == 0
    assert int(np.count_nonzero(result["labels"] == THIN)) == 0

    cloudy = _blue_scene()
    cloudy[12:38, 15:48] = [65, 70, 76]
    cloudy_result = classify_cloud_opacity(cloudy)
    assert np.mean(cloudy_result["labels"][16:34, 20:43] == THICK) > 0.8


def test_dark_cloud_base_connected_to_cloud_body_is_recovered_as_opaque():
    height, width = 120, 160
    y, x = np.indices((height, width))
    image = np.full((height, width, 3), [80, 145, 210], dtype=np.uint8)
    cloud_body = ((x - 76) / 42) ** 2 + ((y - 48) / 24) ** 2 < 1
    dark_base = (
        (((x - 105) / 43) ** 2 + ((y - 82) / 25) ** 2 < 1)
        & (x > 72)
    )
    image[cloud_body] = [228, 231, 234]
    image[dark_base] = [72, 76, 80]

    result = classify_cloud_opacity(image)
    assert np.mean(result["labels"][dark_base] == THICK) > 0.8
    assert result["breakdown"]["cloud_cover_percent"] > 20.0
    assert np.count_nonzero(result["labels"][dark_base] == CLEAR) == 0
    assert result["diagnostics"]["dark_recovered_pixels"] > 0
    thick_components = cv2.connectedComponents(
        (result["labels"] == THICK).astype(np.uint8), connectivity=8
    )[0] - 1
    assert thick_components == 1


def test_textured_dark_cloud_bank_is_recovered_in_grey_overcast():
    height, width = 100, 140
    y, x = np.indices((height, width))
    cloud = (x > 65) & (y > 35)
    texture = 8 * np.sin(x / 5) + 6 * np.cos(y / 7) + 4 * np.sin((x + y) / 3)
    image = np.empty((height, width, 3), dtype=np.uint8)
    for channel, offset in enumerate((0, 3, 6)):
        values = np.full((height, width), 140 + offset, dtype=np.float32)
        values[cloud] = np.clip(88 + texture[cloud] + offset, 0, 255)
        image[:, :, channel] = values.astype(np.uint8)

    result = classify_cloud_opacity(image)

    assert result["diagnostics"]["clear_sky_reference"] == "scene_median"
    assert np.mean(result["labels"][cloud] == THICK) > 0.8
    assert result["breakdown"]["cloud_cover_percent"] > 35.0


def test_textured_dark_region_is_cloud_even_without_a_color_ratio_match():
    height, width = 100, 140
    y, x = np.indices((height, width))
    dark_region = (x > 75) & (y > 45)
    texture = 10 * np.sin(x / 3) + 8 * np.cos(y / 4) + 5 * np.sin((x + y) / 2)
    image = np.full((height, width, 3), [80, 145, 210], dtype=np.uint8)
    for channel, offset in enumerate((0, 2, 4)):
        values = image[:, :, channel].astype(np.float32)
        values[dark_region] = np.clip(75 + texture[dark_region] + offset, 0, 255)
        image[:, :, channel] = values.astype(np.uint8)

    result = classify_cloud_opacity(image)

    assert np.mean(result["labels"][dark_region] == THICK) > 0.8
    assert np.count_nonzero(result["stages"]["local_variance"][dark_region]) > 0
    assert np.count_nonzero(result["stages"]["gradient_magnitude"][dark_region]) > 0


@pytest.mark.parametrize("gray", ([135, 145, 155], [165, 170, 175]))
def test_uniform_overcast_gray_is_not_classified_as_clear(gray):
    image = np.full((48, 64, 3), gray, dtype=np.uint8)

    result = classify_cloud_opacity(image)

    assert result["breakdown"]["clear_percent"] == 0.0
    assert result["breakdown"]["cloud_cover_percent"] == 100.0


def test_frequency_lowpass_and_histogram_match_the_image_lattice():
    result = classify_cloud_opacity(_blue_scene())
    lowpass = result["stages"]["frequency_lowpass"]
    assert lowpass.shape == (48, 64)
    assert np.isfinite(lowpass).all()
    assert sum(result["stages"]["luminance_histogram"]) == 48 * 64


def test_invalid_pixels_are_excluded_from_the_opacity_breakdown():
    image = _blue_scene()
    image[:, 32:] = [240, 240, 240]
    valid = np.zeros(image.shape[:2], dtype=bool)
    valid[:, :32] = True
    result = classify_cloud_opacity(image, valid)
    assert np.all(result["labels"][:, 32:] == CLEAR)
    assert np.all(result["color_map"][:, 32:] == [32, 38, 47])
    assert np.array_equal(result["valid_mask"], valid)
    assert result["breakdown"]["valid_pixels"] == int(valid.sum())
    assert result["breakdown"]["thick_pixels"] == 0


def test_supporting_context_does_not_change_the_classification_map():
    image = _blue_scene()
    image[12:38, 15:48] = [230, 232, 235]
    params = {"method": "HSV", "morph": "None", "kernel": 1, "superpixel_count": 16}
    low = process_image(
        image,
        params,
        supporting_context={
            "clear_sky_ghi": 180,
            "clear_sky_dni": 240,
            "clear_sky_dhi": 40,
            "solar_zenith": 35,
            "solar_azimuth": 160,
            "solar_elevation": 55,
            "observation_timestamp": "2026-11-29T12:00:00",
        },
    )
    high = process_image(image, params, supporting_context={"clear_sky_ghi": 980, "solar_zenith": 10})
    alternate = process_image(
        image,
        {
            **params,
            "method": "Hybrid",
            "sunlight_mode": "User region",
            "sunlight_penalty": 1.0,
        },
        sunlight_region=(0, 0, 20, 20),
        supporting_context={"solar_elevation": -5},
    )
    assert np.array_equal(low["classification"]["labels"], high["classification"]["labels"])
    assert np.array_equal(low["classification"]["labels"], alternate["classification"]["labels"])
    assert low["supporting_context"]["used_for_classification"] is False
    assert low["supporting_context"]["values"]["clear_sky_ghi"] == 180.0
    assert low["supporting_context"]["values"]["observation_timestamp"] == "2026-11-29T12:00:00"
    assert high["supporting_context"]["values"]["clear_sky_dni"] is None
    assert low["supporting_context"]["role"] == "supporting_metadata"
    assert "do not change pixel classes" in low["supporting_context"]["note"]


def test_supporting_context_rejects_non_numeric_irradiance():
    with pytest.raises(ValueError, match="clear_sky_ghi"):
        normalize_supporting_context({"clear_sky_ghi": "bright"})
