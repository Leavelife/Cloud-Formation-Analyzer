from datetime import date, time

import numpy as np
import streamlit as st
from components.i18n import t

from core.solar_calculation import (
    DEFAULT_LOCATION,
    SOLAR_RESULT_LABELS,
    SUPPORTED_INTERVALS,
    calculate_solar_parameters,
    solar_results_to_csv,
)


def _format_timestamp(timestamp) -> str:
    return timestamp.strftime("%Y-%m-%d %H:%M %Z")


def render_solar_analysis() -> None:
    st.markdown(
        f'<div class="eyebrow">{t("SOLAR IRRADIANCE ANALYSIS · PARAMETER CALCULATION")}</div>'
        f'<h1>{t("Solar position & clear-sky reference")}</h1>'
        f'<p>{t("Calculate solar geometry and a modeled clear-sky irradiance baseline for a selected location and observation period.")}</p>',
        unsafe_allow_html=True,
    )

    with st.form("solar_calculation_form"):
        st.markdown(f"### {t('Location')}")
        location_columns = st.columns(4)
        latitude = location_columns[0].number_input(
            t("Latitude (°)"),
            min_value=-90.0,
            max_value=90.0,
            value=DEFAULT_LOCATION["latitude"],
            step=0.1,
            format="%.4f",
        )
        longitude = location_columns[1].number_input(
            t("Longitude (°)"),
            min_value=-180.0,
            max_value=180.0,
            value=DEFAULT_LOCATION["longitude"],
            step=0.1,
            format="%.4f",
        )
        altitude = location_columns[2].number_input(
            t("Altitude (m)"),
            value=DEFAULT_LOCATION["altitude"],
            step=10.0,
            format="%.1f",
        )
        timezone = location_columns[3].text_input(
            t("Timezone (IANA)"),
            value=DEFAULT_LOCATION["timezone"],
            help=t("Use an IANA timezone such as Asia/Jakarta or Europe/London."),
        )

        st.markdown(f"### {t('Observation period')}")
        period_columns = st.columns(4)
        observation_date = period_columns[0].date_input(
            t("Observation date"),
            value=date.today(),
        )
        start_time = period_columns[1].time_input(
            t("Start time"),
            value=time(6, 0),
        )
        end_time = period_columns[2].time_input(
            t("End time"),
            value=time(18, 0),
        )
        interval_label = period_columns[3].selectbox(
            t("Calculation interval"),
            options=list(SUPPORTED_INTERVALS.values()),
            index=1,
            format_func=t,
        )
        interval = next(
            key for key, label in SUPPORTED_INTERVALS.items()
            if label == interval_label
        )
        submitted = st.form_submit_button(
            t("Calculate solar parameters"),
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            results = calculate_solar_parameters(
                latitude=latitude,
                longitude=longitude,
                altitude=altitude,
                timezone=timezone,
                observation_date=observation_date,
                start_time=start_time,
                end_time=end_time,
                interval=interval,
            )
        except ValueError as exc:
            st.session_state.pop("solar_results", None)
            st.session_state.pop("solar_configuration", None)
            st.error(t("Could not calculate solar parameters: {error}", error=exc))
        else:
            st.session_state["solar_results"] = results
            st.session_state["solar_configuration"] = {
                "latitude": latitude,
                "longitude": longitude,
                "altitude": altitude,
                "timezone": str(results.index.tz),
                "observation_date": observation_date,
                "start_time": start_time,
                "end_time": end_time,
                "interval": interval,
            }
            st.session_state.pop("solar_selected_timestamp", None)

    results = st.session_state.get("solar_results")
    if results is None:
        st.info(t("Set the location and observation period, then calculate the results."))
        return
    configuration = st.session_state["solar_configuration"]

    st.info(
        t("GHI, DNI, and DHI below are pvlib Ineichen clear-sky modeled reference values. They are not irradiance measurements, are not adjusted using cloud coverage, and do not represent solar-panel output.")
    )
    st.caption(
        t(
            "Location: {latitude:.4f}°, {longitude:.4f}° · Altitude: {altitude:.1f} m · Timezone: {timezone} · {count} samples from {start} to {end}.",
            latitude=configuration["latitude"],
            longitude=configuration["longitude"],
            altitude=configuration["altitude"],
            timezone=configuration["timezone"],
            count=len(results),
            start=_format_timestamp(results.index[0]),
            end=_format_timestamp(results.index[-1]),
        )
    )

    st.markdown(f"### {t('Clear-sky irradiance')}")
    metric_columns = st.columns(3)
    for column, key, label in zip(
        metric_columns,
        ("ghi", "dni", "dhi"),
        (t("Maximum Clear-Sky GHI"), t("Maximum Clear-Sky DNI"), t("Maximum Clear-Sky DHI")),
    ):
        column.metric(label, f"{results[key].max():.2f} W/m²")
    irradiance_chart = results[["ghi", "dni", "dhi"]].rename(
        columns={
            "ghi": "GHI (W/m²)",
            "dni": "DNI (W/m²)",
            "dhi": "DHI (W/m²)",
        }
    )
    st.line_chart(irradiance_chart, use_container_width=True)
    st.caption(t("GHI is global horizontal irradiance, DNI is direct normal irradiance, and DHI is diffuse horizontal irradiance."))

    st.markdown(f"### {t('Solar position')}")
    selected_timestamp = st.select_slider(
        t("Selected observation time"),
        options=list(results.index),
        value=results.index[len(results) // 2],
        format_func=_format_timestamp,
        key="solar_selected_timestamp",
    )
    selected_position = results.loc[selected_timestamp]
    st.caption(t("Solar position at {timestamp}.", timestamp=_format_timestamp(selected_timestamp)))
    position_columns = st.columns(4)
    for column, key, label in zip(
        position_columns,
        ("solar_zenith", "apparent_zenith", "solar_elevation", "solar_azimuth"),
        tuple(t(label) for label in ("Solar Zenith", "Apparent Zenith", "Solar Elevation", "Solar Azimuth")),
    ):
        column.metric(label, f"{selected_position[key]:.2f}°")

    st.markdown(f"#### {t('Zenith and elevation')}")
    st.caption(t("Both angles are in degrees: zenith is measured down from vertical; geometric elevation is measured up from the horizon."))
    position_chart = results[["solar_zenith", "solar_elevation"]].rename(
        columns={
            "solar_zenith": "Solar Zenith (°)",
            "solar_elevation": "Solar Elevation (°)",
        }
    )
    st.line_chart(position_chart, use_container_width=True)

    st.markdown(f"#### {t('Solar azimuth')}")
    st.caption(t("Azimuth is degrees clockwise from north. Gaps mark a wrap across 0°/360°."))
    azimuth_chart = results[["solar_azimuth"]].rename(
        columns={"solar_azimuth": "Solar Azimuth (°)"}
    )
    azimuth_wraps = azimuth_chart["Solar Azimuth (°)"].diff().abs() > 180.0
    azimuth_chart.loc[azimuth_wraps, "Solar Azimuth (°)"] = np.nan
    st.line_chart(azimuth_chart, use_container_width=True)

    st.markdown(f"### {t('Calculation results')}")
    display_results = (
        results.rename(columns={
            key: t(label) for key, label in SOLAR_RESULT_LABELS.items()
        })
        .round(2)
        .reset_index()
    )
    st.dataframe(display_results, use_container_width=True, hide_index=True)
    st.download_button(
        t("Download results as CSV"),
        data=solar_results_to_csv(results),
        file_name="solar_parameter_results.csv",
        mime="text/csv",
    )
