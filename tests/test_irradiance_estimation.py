import numpy as np
import pandas as pd
import pytest

from core.irradiance_estimation import (
    MODEL_FEATURE_NAMES,
    estimate_coverage_baseline,
    prepare_model_features,
    validate_solar_inputs,
)
from core.irradiance_model import (
    TARGET_COLUMN,
    RidgeClearSkyIndexModel,
    _chronological_group_split,
    predict_ghi,
    train_clear_sky_index_model,
)
from core.model_evaluation import evaluate_ghi_predictions


def _record(**overrides):
    record = {
        "timestamp": "2024-06-21T12:00:00+07:00",
        "cloud_coverage_ratio": 0.4,
        "thin_cloud_candidate_ratio": 0.2,
        "dark_cloud_candidate_ratio": 0.1,
        "mean_cloud_brightness": 0.65,
        "ambiguous_region_ratio": None,
        "cloud_centroid_x": 5,
        "cloud_centroid_y": 4,
        "roi_width": 11,
        "roi_height": 9,
        "solar_zenith": 30,
        "solar_azimuth": 180,
        "solar_elevation": 60,
        "clear_sky_ghi": 800,
        "clear_sky_dni": 750,
        "clear_sky_dhi": 100,
    }
    record.update(overrides)
    return record


@pytest.mark.parametrize(
    ("coverage", "expected_factor"),
    [(0.0, 1.0), (0.25, 0.75), (0.5, 0.5), (1.0, 0.0)],
)
def test_coverage_baseline_formula_and_configurable_assumption(coverage, expected_factor):
    result = estimate_coverage_baseline(_record(cloud_coverage_ratio=coverage))

    assert result["status"] == "estimated"
    assert result["cloud_correction_factor"] == pytest.approx(expected_factor)
    assert result["estimated_ghi"] == pytest.approx(800 * expected_factor)
    assert result["method"] == "coverage_baseline"

    partial_strength = estimate_coverage_baseline(
        _record(cloud_coverage_ratio=coverage), attenuation_strength=0.5
    )
    assert partial_strength["cloud_correction_factor"] == pytest.approx(
        1 - 0.5 * coverage
    )


def test_baseline_does_not_infer_cloud_attenuation_from_other_features():
    clear = estimate_coverage_baseline(
        _record(
            cloud_coverage_ratio=0.3,
            thin_cloud_candidate_ratio=0,
            dark_cloud_candidate_ratio=0,
            mean_cloud_brightness=0.9,
        )
    )
    mixed = estimate_coverage_baseline(
        _record(
            cloud_coverage_ratio=0.3,
            thin_cloud_candidate_ratio=0.8,
            dark_cloud_candidate_ratio=0.6,
            mean_cloud_brightness=0.2,
        )
    )

    assert clear["estimated_ghi"] == mixed["estimated_ghi"]
    assert clear["cloud_correction_factor"] == mixed["cloud_correction_factor"]


@pytest.mark.parametrize(
    ("solar_overrides", "expected_status"),
    [
        ({"solar_elevation": 0, "clear_sky_ghi": 0}, "nighttime"),
        ({"solar_elevation": 2.9, "clear_sky_ghi": 12}, "low_solar_elevation"),
        ({"solar_elevation": 3, "clear_sky_ghi": 20}, "low_clear_sky_irradiance"),
    ],
)
def test_night_and_low_sun_are_reported_without_irradiance_estimates(
    solar_overrides, expected_status
):
    result = estimate_coverage_baseline(_record(**solar_overrides))

    assert result["status"] == expected_status
    assert result["estimated_ghi"] is None
    assert result["cloud_correction_factor"] is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"solar_zenith": None},
        {"solar_azimuth": float("nan")},
        {"solar_elevation": 91},
        {"clear_sky_ghi": -1},
        {"clear_sky_dni": None},
    ],
)
def test_invalid_or_missing_solar_parameters_are_explicit(overrides):
    with pytest.raises(ValueError, match="solar parameter|Solar|irradiance"):
        validate_solar_inputs(_record(**overrides))


@pytest.mark.parametrize(
    "coverage",
    [None, float("nan"), -0.1, 1.1],
)
def test_baseline_rejects_missing_or_invalid_cloud_coverage(coverage):
    with pytest.raises(ValueError, match="Cloud coverage"):
        estimate_coverage_baseline(_record(cloud_coverage_ratio=coverage))


def test_model_feature_preparation_keeps_missing_cloud_features_as_nan():
    record = _record(
        cloud_coverage_ratio=None,
        thin_cloud_candidate_ratio=None,
        dark_cloud_candidate_ratio=None,
        mean_cloud_brightness=None,
        ambiguous_region_ratio=None,
        cloud_grid_r1_c1_coverage_ratio=None,
    )

    values = prepare_model_features(record)

    assert values.shape == (len(MODEL_FEATURE_NAMES),)
    assert np.isnan(values[MODEL_FEATURE_NAMES.index("cloud_coverage_ratio")])
    assert np.isnan(values[MODEL_FEATURE_NAMES.index("thin_cloud_candidate_ratio")])
    assert np.isnan(values[MODEL_FEATURE_NAMES.index("cloud_grid_r1_c1_coverage_ratio")])
    assert np.isfinite(values[MODEL_FEATURE_NAMES.index("solar_zenith_sin")])

    richer = prepare_model_features(
        _record(
            cloud_local_std_mean=0.15,
            thin_candidate_gradient_mean=0.08,
            dark_candidate_local_entropy_mean=2.1,
            cloud_grid_r1_c1_coverage_ratio=0.5,
        )
    )
    assert richer[MODEL_FEATURE_NAMES.index("cloud_local_std_mean")] == pytest.approx(0.15)
    assert richer[MODEL_FEATURE_NAMES.index("thin_candidate_gradient_mean")] == pytest.approx(0.08)
    assert richer[MODEL_FEATURE_NAMES.index("dark_candidate_local_entropy_mean")] == pytest.approx(2.1)
    assert richer[MODEL_FEATURE_NAMES.index("cloud_grid_r1_c1_coverage_ratio")] == pytest.approx(0.5)


def test_trained_model_can_predict_correction_above_one_for_edge_enhancement_cases():
    model = RidgeClearSkyIndexModel(
        feature_names=(),
        medians=np.array([]),
        means=np.array([]),
        scales=np.array([]),
        coefficients=np.array([1.2]),
        alpha=1.0,
    )

    estimate = predict_ghi(_record(cloud_coverage_ratio=0.1), model)

    assert estimate["status"] == "estimated"
    assert estimate["cloud_correction_factor"] == pytest.approx(1.2)
    assert estimate["estimated_ghi"] == pytest.approx(960)


def test_chronological_split_keeps_local_days_and_sequences_together():
    timestamps = pd.to_datetime(
        [
            "2024-01-01T10:00:00Z",
            "2024-01-01T11:00:00Z",
            "2024-01-02T10:00:00Z",
            "2024-01-03T10:00:00Z",
            "2024-01-04T10:00:00Z",
        ],
        utc=True,
    )
    local_days = pd.Series(["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"])
    sequences = pd.Series(["seq-a", "seq-b", "seq-b", "seq-c", "seq-d"])

    train_indices, test_indices = _chronological_group_split(
        pd.Series(timestamps),
        sequences,
        local_days,
        0.25,
    )

    assert set(train_indices).isdisjoint(test_indices)
    assert set(test_indices) == {4}
    assert {0, 1, 2}.issubset(set(train_indices))


@pytest.mark.parametrize(
    "actual, estimated, expected",
    [
        ([100, 200], [110, 180], {"mae": 15, "rmse": np.sqrt(250)}),
        ([0, 10], [0, 15], {"mae": 2.5, "mape_percentage": None}),
    ],
)
def test_ghi_evaluation_metrics_and_near_zero_mape_handling(actual, estimated, expected):
    metrics = evaluate_ghi_predictions(np.array(actual), np.array(estimated))

    for key, value in expected.items():
        assert metrics[key] == pytest.approx(value) if value is not None else metrics[key] is None
    assert metrics["mape_sample_count"] == (2 if min(actual) >= 20 else 0)


def test_regression_training_requires_measured_reference_labels_and_solar_columns():
    with pytest.raises(ValueError, match=TARGET_COLUMN):
        train_clear_sky_index_model(pd.DataFrame([_record()]))
    with pytest.raises(ValueError, match="required pvlib columns"):
        train_clear_sky_index_model(
            pd.DataFrame([{"timestamp": _record()["timestamp"], TARGET_COLUMN: 400}])
        )
    with pytest.raises(ValueError, match="Ridge alpha"):
        labeled_row = _record()
        labeled_row[TARGET_COLUMN] = 500
        train_clear_sky_index_model(
            pd.DataFrame([labeled_row]),
            alpha=0,
        )

