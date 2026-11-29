from __future__ import annotations

from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st

from core.irradiance_estimation import estimate_coverage_baseline
from core.irradiance_model import predict_ghi, train_clear_sky_index_model
from core.model_evaluation import evaluate_ghi_predictions


_DISPLAY_CLOUD_FEATURES = (
    "cloud_coverage_ratio",
    "cloud_coverage_percentage",
    "thin_cloud_candidate_ratio",
    "dark_cloud_candidate_ratio",
    "mean_cloud_brightness",
    "cloud_local_contrast_mean",
    "cloud_local_std_mean",
    "cloud_local_entropy_mean",
    "cloud_gradient_mean",
    "thin_candidate_local_contrast_mean",
    "thin_candidate_local_std_mean",
    "thin_candidate_gradient_mean",
    "dark_candidate_local_std_mean",
    "dark_candidate_local_entropy_mean",
    "dark_candidate_gradient_mean",
    "cloud_centroid_x",
    "cloud_centroid_y",
    "ambiguous_region_ratio",
) + tuple(
    f"cloud_grid_r{row}_c{column}_coverage_ratio"
    for row in range(1, 4)
    for column in range(1, 4)
)


def _show_evaluation(report: dict) -> None:
    actual = report["test_actual_ghi"]
    estimated = report["test_estimated_ghi"]
    baseline = report["test_baseline_ghi"]
    timestamps = report["test_timestamps"]
    model_metrics = evaluate_ghi_predictions(actual, estimated)
    baseline_valid = np.isfinite(baseline)
    baseline_metrics = (
        evaluate_ghi_predictions(actual[baseline_valid], baseline[baseline_valid])
        if np.any(baseline_valid) else None
    )

    st.markdown("### Held-out evaluation")
    metric_columns = st.columns(4)
    for column, key, label in zip(
        metric_columns,
        ("mae", "rmse", "mape_percentage", "r_squared"),
        ("MAE (W/m²)", "RMSE (W/m²)", "MAPE (%)", "R²"),
    ):
        value = model_metrics[key]
        column.metric(label, "Unavailable" if value is None else f"{value:.3f}")
    st.caption(
        f"Metrics use {model_metrics['sample_count']} held-out daytime samples. "
        f"MAPE excludes actual values below 20 W/m² "
        f"({model_metrics['mape_sample_count']} samples remain). "
        "R² is unavailable for a single or constant-target test set."
    )

    comparison = pd.DataFrame(
        {
            "timestamp": timestamps.astype(str),
            "Actual GHI (W/m²)": actual,
            "Trained estimate (W/m²)": estimated,
        }
    ).set_index("timestamp")
    st.markdown("#### Held-out actual vs estimated")
    st.line_chart(comparison, use_container_width=True)
    scatter = pd.DataFrame(
        {"Actual GHI (W/m²)": actual, "Estimated GHI (W/m²)": estimated}
    )
    st.scatter_chart(
        scatter,
        x="Actual GHI (W/m²)",
        y="Estimated GHI (W/m²)",
        use_container_width=True,
    )
    residuals = model_metrics["residuals"]
    counts, edges = np.histogram(residuals, bins=min(10, max(1, len(residuals))))
    residual_distribution = pd.DataFrame(
        {
            "Residual bin (estimate − actual, W/m²)": [
                f"{edges[index]:.1f} to {edges[index + 1]:.1f}"
                for index in range(len(counts))
            ],
            "Samples": counts,
        }
    )
    st.markdown("#### Residual distribution")
    st.bar_chart(
        residual_distribution,
        x="Residual bin (estimate − actual, W/m²)",
        y="Samples",
    )

    if baseline_metrics is not None:
        st.markdown("#### Baseline comparison")
        baseline_columns = st.columns(4)
        for column, key, label in zip(
            baseline_columns,
            ("mae", "rmse", "mape_percentage", "r_squared"),
            ("Baseline MAE", "Baseline RMSE", "Baseline MAPE", "Baseline R²"),
        ):
            value = baseline_metrics[key]
            suffix = " W/m²" if key in ("mae", "rmse") else ""
            column.metric(label, "Unavailable" if value is None else f"{value:.3f}{suffix}")
        if int(np.count_nonzero(baseline_valid)) != len(actual):
            st.caption(
                f"Baseline comparison uses {int(np.count_nonzero(baseline_valid))} test "
                "rows with cloud coverage available; trained-model metrics use all eligible rows."
            )
    else:
        st.info("Coverage baseline comparison is unavailable because test cloud coverage is missing.")


def render_irradiance_estimation() -> None:
    st.markdown(
        '<div class="eyebrow">CLOUD + SOLAR · IRRADIANCE ESTIMATION</div>'
        '<h1>Solar Irradiance Estimation</h1>'
        '<p>Estimate global horizontal irradiance from CFA cloud descriptors and pvlib '
        'solar parameters. Estimates are not direct irradiance measurements.</p>',
        unsafe_allow_html=True,
    )
    processed = st.session_state.get("processed")
    image = st.session_state.get("image_rgb")
    record = st.session_state.get("integrated_feature_record")
    if processed is None or image is None or record is None:
        st.warning(
            "Run CFA processing and create an observation record in Cloud-Solar Feature "
            "Analysis before estimating irradiance."
        )
        if st.button("Open Cloud-Solar Feature Analysis"):
            st.session_state.active_page = "Cloud-Solar Feature Analysis"
            st.rerun()
        return

    with st.expander("Train a model from paired CFA features and measured GHI"):
        st.caption(
            "Upload observation records exported by CFA and add a numeric "
            "`actual_ghi_w_m2` column. Records need timestamps and pvlib solar columns. "
            "Training uses measured GHI only as the label, excludes night/low-sun rows, "
            "and holds out later days or supplied sequences."
        )
        labeled_file = st.file_uploader(
            "Labeled observation CSV",
            type=["csv"],
            key="irradiance_training_csv",
        )
        if st.button("Train and evaluate ridge model", type="secondary"):
            st.session_state.pop("irradiance_training_report", None)
            st.session_state.pop("irradiance_training_error", None)
            if labeled_file is None:
                st.session_state["irradiance_training_error"] = (
                    "Upload a labeled CSV containing actual_ghi_w_m2 first."
                )
            else:
                try:
                    labeled = pd.read_csv(BytesIO(labeled_file.getvalue()))
                    report = train_clear_sky_index_model(labeled)
                except (ValueError, KeyError, pd.errors.ParserError, np.linalg.LinAlgError) as exc:
                    st.session_state["irradiance_training_error"] = str(exc)
                else:
                    st.session_state["irradiance_training_report"] = report

        training_error = st.session_state.get("irradiance_training_error")
        if training_error:
            st.error(f"Model training unavailable: {training_error}")
        report = st.session_state.get("irradiance_training_report")
        if report:
            st.success(
                f"Trained ridge clear-sky-index model on {report['training_sample_count']} "
                f"samples; evaluated on {report['test_sample_count']} later samples."
            )
            st.caption(
                f"Split: {report['split_definition']}. Last training timestamp: "
                f"{report['training_last_timestamp']}; first test timestamp: "
                f"{report['test_first_timestamp']}. Excluded invalid/night/low-sun rows: "
                f"{report['excluded_sample_count']}."
            )

    st.markdown("### Observation")
    image_columns = st.columns(2)
    with image_columns[0]:
        st.image(
            processed["source"],
            caption=f"{record.get('image_name', 'Selected sky image')} · selected ROI",
            use_container_width=True,
        )
    with image_columns[1]:
        st.image(
            processed["overlay"],
            caption=f"CFA segmentation · {processed['selected_method']}",
            use_container_width=True,
        )

    st.markdown("### Input features")
    feature_columns = st.columns(2)
    with feature_columns[0]:
        st.markdown("#### CFA cloud descriptors")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Feature": key, "Value": record.get(key)}
                    for key in _DISPLAY_CLOUD_FEATURES
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
    with feature_columns[1]:
        st.markdown("#### pvlib solar parameters")
        st.dataframe(
            pd.DataFrame(
                [
                    {"Parameter": "Observation timestamp", "Value": str(record.get("timestamp"))},
                    {"Parameter": "Solar zenith (°)", "Value": str(record.get("solar_zenith"))},
                    {"Parameter": "Solar azimuth (°)", "Value": str(record.get("solar_azimuth"))},
                    {"Parameter": "Solar elevation (°)", "Value": str(record.get("solar_elevation"))},
                    {"Parameter": "Clear-sky GHI (W/m²)", "Value": str(record.get("clear_sky_ghi"))},
                    {"Parameter": "Clear-sky DNI (W/m²)", "Value": str(record.get("clear_sky_dni"))},
                    {"Parameter": "Clear-sky DHI (W/m²)", "Value": str(record.get("clear_sky_dhi"))},
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    available_modes = ["Coverage baseline"]
    training_report = st.session_state.get("irradiance_training_report")
    if training_report:
        available_modes.append("Trained regression model")
        st.caption(
            f"Model status: trained ridge regression · "
            f"{training_report['training_sample_count']} training samples · "
            f"{training_report['test_sample_count']} held-out samples."
        )
    else:
        st.caption("Model status: no labeled dataset supplied; using the preliminary baseline.")
    mode = st.radio("Estimation method", available_modes, horizontal=True)
    if mode == "Coverage baseline":
        attenuation_strength = st.slider(
            "Baseline attenuation strength",
            min_value=0.0,
            max_value=1.0,
            value=1.0,
            step=0.05,
            help="A sensitivity assumption, not a fitted coefficient. 1.0 gives GHI_clear × (1 − CCR).",
        )
        st.caption(
            "Preliminary heuristic only: GHI_estimated = GHI_clear × "
            "(1 − attenuation_strength × cloud_coverage_ratio). It assumes uniform "
            "attenuation and cannot represent cloud-edge enhancement."
        )
        try:
            estimate = estimate_coverage_baseline(
                record, attenuation_strength=attenuation_strength
            )
        except ValueError as exc:
            st.error(f"Baseline estimate unavailable: {exc}")
            estimate = None
    else:
        report = st.session_state["irradiance_training_report"]
        st.caption(
            "Ridge regression estimates clear-sky index from solar and CFA features. "
            "Unavailable cloud values are median-imputed using training rows only. "
            "The prediction is not capped at 1, so cloud-edge enhancement remains possible."
        )
        try:
            estimate = predict_ghi(record, report["model"])
        except ValueError as exc:
            st.error(f"Trained-model estimate unavailable: {exc}")
            estimate = None

    if estimate is None:
        return
    st.markdown("### Estimated GHI")
    st.caption(
        f"Observation: {record['timestamp']} · Location: {record['latitude']:.4f}°, "
        f"{record['longitude']:.4f}° · Clear-sky GHI is a modeled pvlib reference."
    )
    if estimate["status"] != "estimated":
        st.warning(f"Estimation unavailable: {estimate['reason']}")
        report = st.session_state.get("irradiance_training_report")
        if report:
            _show_evaluation(report)
        return
    result_columns = st.columns(3)
    result_columns[0].metric(
        "Estimated GHI", f"{estimate['estimated_ghi']:.2f} W/m²"
    )
    result_columns[1].metric(
        "Cloud correction factor", f"{estimate['cloud_correction_factor']:.4f}"
    )
    result_columns[2].metric(
        "Clear-sky GHI", f"{estimate['clear_sky_ghi']:.2f} W/m²"
    )
    st.bar_chart(
        pd.DataFrame(
            {
                "GHI (W/m²)": [
                    estimate["clear_sky_ghi"],
                    estimate["estimated_ghi"],
                ]
            },
            index=["Clear-sky reference", "Estimated"],
        ),
        use_container_width=True,
    )

    report = st.session_state.get("irradiance_training_report")
    if report:
        _show_evaluation(report)
    else:
        st.info(
            "This is a preliminary heuristic estimate, not a measurement. No trained "
            "model or paired reference dataset is available, so quantitative accuracy "
            "has not been validated."
        )

    st.markdown("### Assumptions and limitations")
    st.caption(
        "Cloud coverage is not optical thickness; thin-cloud candidate ratio is not "
        "transmittance; dark-cloud candidate ratio is not optical depth. The coverage "
        "baseline treats all cloud pixels uniformly and omits cloud-edge enhancement. "
        "A trained model is only as representative as its paired, synchronized image "
        "and sensor dataset. No irradiance sensor is required for inference."
    )
