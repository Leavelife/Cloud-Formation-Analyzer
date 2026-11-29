from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st
from components.i18n import t

from core.feature_extraction import (
    build_integrated_feature_record,
    extract_cloud_features,
    integrated_records_to_csv,
)
from core.solar_calculation import DEFAULT_LOCATION, calculate_solar_parameters_at


def _format_metric(value, suffix: str = "", decimals: int = 3) -> str:
    if value is None or pd.isna(value):
        return t("Unavailable")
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
        f'<div class="eyebrow">{t("CLOUD + SOLAR · OBSERVATION RECORD")}</div>'
        f'<h1>{t("Cloud-Solar Feature Analysis")}</h1>'
        f'<p>{t("Measure visual descriptors from the selected CFA segmentation and pair them with pvlib solar geometry and a clear-sky reference at the same observation instant.")}</p>',
        unsafe_allow_html=True,
    )
    processed = st.session_state.get("processed")
    image = st.session_state.get("image_rgb")
    if processed is None or image is None:
        st.warning(t("Upload an image and run CFA processing before extracting features."))
        if st.button(t("Open Image Input")):
            st.session_state.active_page = "Image Input"
            st.rerun()
        return

    capture_timestamp = st.session_state.get("image_capture_timestamp")
    with st.form("cloud_solar_feature_form"):
        st.markdown(f"### {t('Solar location')}")
        location_columns = st.columns(4)
        latitude = location_columns[0].number_input(
            t("Latitude (°)"), -90.0, 90.0, float(DEFAULT_LOCATION["latitude"]), format="%.4f"
        )
        longitude = location_columns[1].number_input(
            t("Longitude (°)"), -180.0, 180.0, float(DEFAULT_LOCATION["longitude"]), format="%.4f"
        )
        altitude = location_columns[2].number_input(
            t("Altitude (m)"), value=float(DEFAULT_LOCATION["altitude"]), format="%.1f"
        )
        timezone = location_columns[3].text_input(
            t("Timezone (IANA)"),
            value=DEFAULT_LOCATION["timezone"],
            help=t("A naive image/manual timestamp is interpreted as local wall time in this timezone."),
        )

        st.markdown(f"### {t('Image observation time')}")
        if capture_timestamp is not None:
            timestamp_source = st.radio(
                t("Timestamp source"),
                (t("Use EXIF capture timestamp"), t("Enter observation date and time")),
                horizontal=True,
            )
        else:
            timestamp_source = t("Enter observation date and time")
            st.info(
                t("No usable EXIF capture time is available. Enter the image's observation date and local time; the current time will not be assumed.")
            )
        manual_columns = st.columns(2)
        manual_date = manual_columns[0].text_input(
            t("Observation date"),
            placeholder="YYYY-MM-DD",
            disabled=timestamp_source == t("Use EXIF capture timestamp"),
        )
        manual_time = manual_columns[1].text_input(
            t("Local observation time"),
            placeholder="HH:MM or HH:MM:SS",
            disabled=timestamp_source == t("Use EXIF capture timestamp"),
        )
        submitted = st.form_submit_button(
            t("Extract and integrate features"),
            type="primary",
            use_container_width=True,
        )

    if submitted:
        st.session_state.pop("integrated_feature_record", None)
        try:
            observation_timestamp = (
                capture_timestamp
                if timestamp_source == t("Use EXIF capture timestamp")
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
            st.error(t("Could not create the observation record: {error}", error=exc))
        else:
            st.session_state["integrated_feature_record"] = record

    record = st.session_state.get("integrated_feature_record")
    if record is None:
        return

    st.caption(t(
        "Observation timestamp: {timestamp} · image and solar values use this same instant and location timezone.",
        timestamp=record["timestamp"],
    ))
    st.info(
        t("Cloud ratios and candidate masks are image-derived descriptors, not cloud optical thickness, transmittance, or optical depth. Clear-sky GHI/DNI/DHI are pvlib modeled references, not measured or cloud-adjusted irradiance.")
    )

    st.markdown(f"### {t('Selected sky image and CFA segmentation')}")
    image_columns = st.columns(2)
    with image_columns[0]:
        st.image(
            processed["source"],
            caption=t("Selected rectangular sky ROI; polygon-excluded pixels are shown for context"),
            use_container_width=True,
        )
    with image_columns[1]:
        st.image(
            processed["overlay"],
            caption=t("Selected segmentation · {method}", method=t(processed["selected_method"])),
            use_container_width=True,
        )

    st.markdown(f"### {t('Cloud coverage')}")
    coverage_columns = st.columns(4)
    coverage_columns[0].metric(
        t("Cloud coverage"), _format_metric(record["cloud_coverage_percentage"], "%", 2)
    )
    coverage_columns[1].metric(
        t("Sky coverage"), _format_metric(record["sky_coverage_percentage"], "%", 2)
    )
    coverage_columns[2].metric(t("Cloud pixels"), f"{record['cloud_pixel_count']:,}")
    coverage_columns[3].metric(t("Valid pixels"), f"{record['total_valid_pixels']:,}")
    st.caption(
        t("Cloud coverage ratio = cloud pixels inside the valid ROI / total valid ROI pixels. Sky pixels are valid pixels not selected by the cloud mask.")
    )

    st.markdown(f"### {t('Thin- and dark-cloud visual descriptors')}")
    descriptor_columns = st.columns(2)
    with descriptor_columns[0]:
        st.markdown(f"#### {t('Thin-cloud candidates')}")
        thin_ratio = record["thin_cloud_candidate_ratio"]
        st.metric(
            t("Candidate pixel ratio"),
            "Unavailable" if thin_ratio is None else f"{thin_ratio * 100:.2f}%",
        )
        st.write(t(
            "Pixels: {pixels} · Regions: {regions} · Candidate area: {area} px",
            pixels=record["thin_cloud_candidate_pixel_count"],
            regions=record["thin_cloud_candidate_region_count"],
            area=record["thin_cloud_candidate_region_area_pixels"],
        ))
        st.write(t(
            "Mean cloud local contrast: {contrast} · Mean cloud local standard deviation: {std}",
            contrast=_format_metric(record["cloud_local_contrast_mean"]),
            std=_format_metric(record["cloud_local_std_mean"]),
        ))
        st.write(t(
            "Thin-candidate local contrast: {contrast} · local std: {std} · entropy: {entropy} · gradient: {gradient} · Gradient p90 in segmented cloud: {p90}",
            contrast=_format_metric(record["thin_candidate_local_contrast_mean"]),
            std=_format_metric(record["thin_candidate_local_std_mean"]),
            entropy=_format_metric(record["thin_candidate_local_entropy_mean"]),
            gradient=_format_metric(record["thin_candidate_gradient_mean"]),
            p90=_format_metric(record["cloud_gradient_p90"]),
        ))
    with descriptor_columns[1]:
        st.markdown(f"#### {t('Dark-cloud candidates')}")
        dark_ratio = record["dark_cloud_candidate_ratio"]
        st.metric(
            t("Candidate pixel ratio"),
            "Unavailable" if dark_ratio is None else f"{dark_ratio * 100:.2f}%",
        )
        st.write(t(
            "Pixels: {pixels} · Regions: {regions} · Candidate area: {area} px",
            pixels=record["dark_cloud_candidate_pixel_count"],
            regions=record["dark_cloud_candidate_region_count"],
            area=record["dark_cloud_candidate_region_area_pixels"],
        ))
        st.write(t(
            "Mean segmented-cloud grayscale (0–255): {gray} · Mean normalized cloud brightness (0–1): {brightness}",
            gray=_format_metric(record["cloud_mean_grayscale"], decimals=2),
            brightness=_format_metric(record["mean_cloud_brightness"], decimals=3),
        ))
        st.write(t(
            "Mean cloud local standard deviation: {std} · Mean gradient magnitude: {gradient}",
            std=_format_metric(record["cloud_local_std_mean"]),
            gradient=_format_metric(record["cloud_gradient_mean"]),
        ))
        st.write(t(
            "Dark-candidate local std: {std} · entropy: {entropy} · gradient: {gradient}",
            std=_format_metric(record["dark_candidate_local_std_mean"]),
            entropy=_format_metric(record["dark_candidate_local_entropy_mean"]),
            gradient=_format_metric(record["dark_candidate_gradient_mean"]),
        ))
    st.caption(
        t("Thin and dark values describe heuristic candidate masks from the existing CFA pipeline. They do not measure physical thickness, transmittance, optical depth, or cloud genera. Dark candidates use the pipeline's structure/texture-supported candidate mask and are not selected solely for low brightness.")
    )

    st.markdown(f"### {t('Cloud spatial distribution')}")
    st.write(t(
        "Cloud centroid (ROI pixel coordinates, origin at top-left): ({x}, {y}) · connected regions: {regions}",
        x=_format_metric(record["cloud_centroid_x"], decimals=2),
        y=_format_metric(record["cloud_centroid_y"], decimals=2),
        regions=record["cloud_region_count"],
    ))
    st.write(t(
        "Horizontal coverage ratio · left: {left} · right: {right} · vertical · top: {top} · bottom: {bottom}",
        left=_format_metric(record["cloud_left_coverage_ratio"]),
        right=_format_metric(record["cloud_right_coverage_ratio"]),
        top=_format_metric(record["cloud_top_coverage_ratio"]),
        bottom=_format_metric(record["cloud_bottom_coverage_ratio"]),
    ))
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
            index=[t("Top"), t("Middle"), t("Bottom")],
            columns=[t("Left"), t("Center"), t("Right")],
        ),
        use_container_width=True,
    )
    st.caption(t("Each grid cell is cloud pixels / valid pixels in that cell; empty cells are unavailable."))

    st.markdown(f"### {t('Ambiguous region analysis')}")
    if not record["ambiguous_available"]:
        st.info(t("The selected segmentation method does not provide an ambiguity map."))
    else:
        st.write(t(
            "Ambiguous pixels: {pixels:,} · Valid-ROI percentage: {percentage}",
            pixels=record["ambiguous_pixel_count"],
            percentage=_format_metric(record["ambiguous_region_percentage"], "%", 2),
        ))
        st.image(
            processed["methods"][processed["selected_method"]]["ambiguous"],
            caption=t("Selected method's ambiguity map"),
            clamp=True,
            use_container_width=True,
        )
        st.caption(t("Ambiguity is the selected method's heuristic score band, not ground-truth uncertainty."))

    st.markdown(f"### {t('Solar position and clear-sky irradiance')}")
    solar_columns = st.columns(6)
    for column, key, label, suffix in zip(
        solar_columns,
        (
            "solar_zenith", "solar_azimuth", "solar_elevation",
            "clear_sky_ghi", "clear_sky_dni", "clear_sky_dhi",
        ),
        tuple(t(label) for label in ("Zenith", "Azimuth", "Elevation", "Clear-sky GHI", "Clear-sky DNI", "Clear-sky DHI")),
        ("°", "°", "°", " W/m²", " W/m²", " W/m²"),
    ):
        column.metric(label, _format_metric(record[key], suffix, 2))
    st.caption(t(
        "Location: {latitude:.4f}°, {longitude:.4f}°, {altitude:.1f} m · timezone {timezone}. Clear-sky values are modeled references; actual GHI and PV output are not calculated.",
        latitude=record["latitude"],
        longitude=record["longitude"],
        altitude=record["altitude_m"],
        timezone=record["timezone"],
    ))

    st.markdown(f"### {t('Integrated feature dataset')}")
    dataset = pd.DataFrame([record])
    st.dataframe(dataset, use_container_width=True, hide_index=True)
    st.download_button(
        t("Download integrated record as CSV"),
        data=integrated_records_to_csv([record]),
        file_name="cloud_solar_feature_record.csv",
        mime="text/csv",
    )
