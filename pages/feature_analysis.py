from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from core.feature_extraction import (
    build_integrated_feature_record,
    extract_cloud_features,
    integrated_records_to_csv,
)
from core.solar_calculation import DEFAULT_LOCATION, calculate_solar_parameters_at


def _format_metric(value, suffix: str = "", decimals: int = 3) -> str:
    if value is None or pd.isna(value):
        return "Unavailable"
    return f"{float(value):.{decimals}f}{suffix}"


def _manual_timestamp(date_text: str, time_text: str) -> datetime:
    if not date_text.strip() or not time_text.strip():
        raise ValueError("Enter both the observation date and local time.")
    try:
        return datetime.strptime(
            f"{date_text.strip()} {time_text.strip()}",
            "%Y-%m-%d %H:%M:%S" if time_text.count(":") == 2 else "%Y-%m-%d %H:%M",
        )
    except ValueError as exc:
        raise ValueError("Use YYYY-MM-DD for the date and HH:MM or HH:MM:SS for the time.") from exc


def render_feature_analysis() -> None:
    st.markdown(
        '<div class="eyebrow">CLOUD + SOLAR · OBSERVATION RECORD</div>'
        '<h1>Cloud-Solar Feature Analysis</h1>'
        '<p>Measure visual descriptors from the selected CFA segmentation and pair them '
        'with pvlib solar geometry and a clear-sky reference at the same observation instant.</p>',
        unsafe_allow_html=True,
    )
    processed = st.session_state.get("processed")
    image = st.session_state.get("image_rgb")
    if processed is None or image is None:
        st.warning("Upload an image and run CFA processing before extracting features.")
        if st.button("Open Image Input"):
            st.session_state.active_page = "Image Input"
            st.rerun()
        return

    capture_timestamp = st.session_state.get("image_capture_timestamp")
    with st.form("cloud_solar_feature_form"):
        st.markdown("### Solar location")
        location_columns = st.columns(4)
        latitude = location_columns[0].number_input(
            "Latitude (°)", -90.0, 90.0, float(DEFAULT_LOCATION["latitude"]), format="%.4f"
        )
        longitude = location_columns[1].number_input(
            "Longitude (°)", -180.0, 180.0, float(DEFAULT_LOCATION["longitude"]), format="%.4f"
        )
        altitude = location_columns[2].number_input(
            "Altitude (m)", value=float(DEFAULT_LOCATION["altitude"]), format="%.1f"
        )
        timezone = location_columns[3].text_input(
            "Timezone (IANA)",
            value=DEFAULT_LOCATION["timezone"],
            help="A naive image/manual timestamp is interpreted as local wall time in this timezone.",
        )

        st.markdown("### Image observation time")
        if capture_timestamp is not None:
            timestamp_source = st.radio(
                "Timestamp source",
                ("Use EXIF capture timestamp", "Enter observation date and time"),
                horizontal=True,
            )
        else:
            timestamp_source = "Enter observation date and time"
            st.info(
                "No usable EXIF capture time is available. Enter the image's observation "
                "date and local time; the current time will not be assumed."
            )
        manual_columns = st.columns(2)
        manual_date = manual_columns[0].text_input(
            "Observation date",
            placeholder="YYYY-MM-DD",
            disabled=timestamp_source == "Use EXIF capture timestamp",
        )
        manual_time = manual_columns[1].text_input(
            "Local observation time",
            placeholder="HH:MM or HH:MM:SS",
            disabled=timestamp_source == "Use EXIF capture timestamp",
        )
        submitted = st.form_submit_button(
            "Extract and integrate features",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        st.session_state.pop("integrated_feature_record", None)
        try:
            observation_timestamp = (
                capture_timestamp
                if timestamp_source == "Use EXIF capture timestamp"
                else _manual_timestamp(manual_date, manual_time)
            )
            solar_results = calculate_solar_parameters_at(
                latitude=latitude,
                longitude=longitude,
                altitude=altitude,
                timezone=timezone,
                observation_timestamp=observation_timestamp,
            )
            cloud_features = extract_cloud_features(processed["source"], processed)
            record = build_integrated_feature_record(
                cloud_features,
                solar_results,
                observation_timestamp=observation_timestamp,
                image_name=str(st.session_state.get("file_name") or "uploaded image"),
                latitude=latitude,
                longitude=longitude,
                altitude_m=altitude,
                timezone=str(solar_results.index.tz),
            )
        except ValueError as exc:
            st.error(f"Could not create the observation record: {exc}")
        else:
            st.session_state["integrated_feature_record"] = record

    record = st.session_state.get("integrated_feature_record")
    if record is None:
        return

    st.caption(
        f"Observation timestamp: {record['timestamp']} · image and solar values use this "
        "same instant and location timezone."
    )
    st.info(
        "Cloud ratios and candidate masks are image-derived descriptors, not cloud "
        "optical thickness, transmittance, or optical depth. Clear-sky GHI/DNI/DHI are "
        "pvlib modeled references, not measured or cloud-adjusted irradiance."
    )

    st.markdown("### Selected sky image and CFA segmentation")
    image_columns = st.columns(2)
    with image_columns[0]:
        st.image(
            processed["source"],
            caption="Selected rectangular sky ROI; polygon-excluded pixels are shown for context",
            use_container_width=True,
        )
    with image_columns[1]:
        st.image(
            processed["overlay"],
            caption=f"Selected segmentation · {processed['selected_method']}",
            use_container_width=True,
        )

    st.markdown("### Cloud coverage")
    coverage_columns = st.columns(4)
    coverage_columns[0].metric(
        "Cloud coverage", _format_metric(record["cloud_coverage_percentage"], "%", 2)
    )
    coverage_columns[1].metric(
        "Sky coverage", _format_metric(record["sky_coverage_percentage"], "%", 2)
    )
    coverage_columns[2].metric("Cloud pixels", f"{record['cloud_pixel_count']:,}")
    coverage_columns[3].metric("Valid pixels", f"{record['total_valid_pixels']:,}")
    st.caption(
        "Cloud coverage ratio = cloud pixels inside the valid ROI / total valid ROI pixels. "
        "Sky pixels are valid pixels not selected by the cloud mask."
    )

    st.markdown("### Thin- and dark-cloud visual descriptors")
    descriptor_columns = st.columns(2)
    with descriptor_columns[0]:
        st.markdown("#### Thin-cloud candidates")
        thin_ratio = record["thin_cloud_candidate_ratio"]
        st.metric(
            "Candidate pixel ratio",
            "Unavailable" if thin_ratio is None else f"{thin_ratio * 100:.2f}%",
        )
        st.write(
            f"Pixels: {record['thin_cloud_candidate_pixel_count']} · "
            f"Regions: {record['thin_cloud_candidate_region_count']} · "
            f"Candidate area: {record['thin_cloud_candidate_region_area_pixels']} px"
        )
        st.write(
            f"Mean cloud local contrast: {_format_metric(record['cloud_local_contrast_mean'])} · "
            f"Mean cloud local standard deviation: {_format_metric(record['cloud_local_std_mean'])}"
        )
        st.write(
            f"Thin-candidate local contrast: "
            f"{_format_metric(record['thin_candidate_local_contrast_mean'])} · "
            f"local std: {_format_metric(record['thin_candidate_local_std_mean'])} · "
            f"entropy: {_format_metric(record['thin_candidate_local_entropy_mean'])} · "
            f"gradient: {_format_metric(record['thin_candidate_gradient_mean'])} · "
            f"Gradient p90 in segmented cloud: {_format_metric(record['cloud_gradient_p90'])}"
        )
    with descriptor_columns[1]:
        st.markdown("#### Dark-cloud candidates")
        dark_ratio = record["dark_cloud_candidate_ratio"]
        st.metric(
            "Candidate pixel ratio",
            "Unavailable" if dark_ratio is None else f"{dark_ratio * 100:.2f}%",
        )
        st.write(
            f"Pixels: {record['dark_cloud_candidate_pixel_count']} · "
            f"Regions: {record['dark_cloud_candidate_region_count']} · "
            f"Candidate area: {record['dark_cloud_candidate_region_area_pixels']} px"
        )
        st.write(
            f"Mean segmented-cloud grayscale (0–255): "
            f"{_format_metric(record['cloud_mean_grayscale'], decimals=2)} · "
            f"Mean normalized cloud brightness (0–1): "
            f"{_format_metric(record['mean_cloud_brightness'], decimals=3)}"
        )
        st.write(
            f"Mean cloud local standard deviation: {_format_metric(record['cloud_local_std_mean'])} · "
            f"Mean gradient magnitude: {_format_metric(record['cloud_gradient_mean'])}"
        )
        st.write(
            f"Dark-candidate local std: {_format_metric(record['dark_candidate_local_std_mean'])} · "
            f"entropy: {_format_metric(record['dark_candidate_local_entropy_mean'])} · "
            f"gradient: {_format_metric(record['dark_candidate_gradient_mean'])}"
        )
    st.caption(
        "Thin and dark values describe heuristic candidate masks from the existing CFA "
        "pipeline. They do not measure physical thickness, transmittance, optical depth, "
        "or cloud genera. Dark candidates use the pipeline's structure/texture-supported "
        "candidate mask and are not selected solely for low brightness."
    )

    st.markdown("### Cloud spatial distribution")
    st.write(
        f"Cloud centroid (ROI pixel coordinates, origin at top-left): "
        f"({_format_metric(record['cloud_centroid_x'], decimals=2)}, "
        f"{_format_metric(record['cloud_centroid_y'], decimals=2)}) · "
        f"connected regions: {record['cloud_region_count']}"
    )
    st.write(
        f"Horizontal coverage ratio · left: "
        f"{_format_metric(record['cloud_left_coverage_ratio'])} · right: "
        f"{_format_metric(record['cloud_right_coverage_ratio'])} · "
        f"vertical · top: {_format_metric(record['cloud_top_coverage_ratio'])} · bottom: "
        f"{_format_metric(record['cloud_bottom_coverage_ratio'])}"
    )
    grid = [
        [
            record[f"cloud_grid_r{row}_c{column}_coverage_ratio"]
            for column in range(1, 4)
        ]
        for row in range(1, 4)
    ]
    st.dataframe(
        pd.DataFrame(
            grid,
            index=["Top", "Middle", "Bottom"],
            columns=["Left", "Center", "Right"],
        ),
        use_container_width=True,
    )
    st.caption("Each grid cell is cloud pixels / valid pixels in that cell; empty cells are unavailable.")

    st.markdown("### Ambiguous region analysis")
    if not record["ambiguous_available"]:
        st.info("The selected segmentation method does not provide an ambiguity map.")
    else:
        st.write(
            f"Ambiguous pixels: {record['ambiguous_pixel_count']:,} · "
            f"Valid-ROI percentage: "
            f"{_format_metric(record['ambiguous_region_percentage'], '%', 2)}"
        )
        st.image(
            processed["methods"][processed["selected_method"]]["ambiguous"],
            caption="Selected method's ambiguity map",
            clamp=True,
            use_container_width=True,
        )
        st.caption("Ambiguity is the selected method's heuristic score band, not ground-truth uncertainty.")

    st.markdown("### Solar position and clear-sky irradiance")
    solar_columns = st.columns(6)
    for column, key, label, suffix in zip(
        solar_columns,
        (
            "solar_zenith", "solar_azimuth", "solar_elevation",
            "clear_sky_ghi", "clear_sky_dni", "clear_sky_dhi",
        ),
        ("Zenith", "Azimuth", "Elevation", "Clear-sky GHI", "Clear-sky DNI", "Clear-sky DHI"),
        ("°", "°", "°", " W/m²", " W/m²", " W/m²"),
    ):
        column.metric(label, _format_metric(record[key], suffix, 2))
    st.caption(
        f"Location: {record['latitude']:.4f}°, {record['longitude']:.4f}°, "
        f"{record['altitude_m']:.1f} m · timezone {record['timezone']}. "
        "Clear-sky values are modeled references; actual GHI and PV output are not calculated."
    )

    st.markdown("### Integrated feature dataset")
    dataset = pd.DataFrame([record])
    st.dataframe(dataset, use_container_width=True, hide_index=True)
    st.download_button(
        "Download integrated record as CSV",
        data=integrated_records_to_csv([record]),
        file_name="cloud_solar_feature_record.csv",
        mime="text/csv",
    )
