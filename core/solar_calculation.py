"""Reusable solar-position and clear-sky reference calculations."""

from __future__ import annotations

from datetime import date, datetime, time
from io import StringIO
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import pvlib


DEFAULT_LOCATION = {
    "latitude": -7.9666,
    "longitude": 112.6326,
    "altitude": 500.0,
    "timezone": "Asia/Jakarta",
}

SUPPORTED_INTERVALS = {
    "5min": "5 minutes",
    "15min": "15 minutes",
    "30min": "30 minutes",
    "1h": "1 hour",
}

SOLAR_RESULT_LABELS = {
    "apparent_zenith": "Apparent Zenith (°)",
    "solar_zenith": "Solar Zenith (°)",
    "solar_azimuth": "Solar Azimuth (°)",
    "solar_elevation": "Solar Elevation (°)",
    "ghi": "GHI (W/m²)",
    "dni": "DNI (W/m²)",
    "dhi": "DHI (W/m²)",
}


def generate_observation_times(
    observation_date: date,
    start_time: time,
    end_time: time,
    timezone: str,
    interval: str = "15min",
) -> pd.DatetimeIndex:
    """Build an inclusive, timezone-aware index contained within one local day."""
    if not isinstance(observation_date, date) or isinstance(observation_date, datetime):
        raise ValueError("Observation date must be a date.")
    if not isinstance(start_time, time) or not isinstance(end_time, time):
        raise ValueError("Start time and end time must be valid time values.")
    if start_time.tzinfo is not None or end_time.tzinfo is not None:
        raise ValueError("Start and end times must be local wall times without a timezone.")
    if start_time >= end_time:
        raise ValueError("Start time must be earlier than end time.")
    if interval not in SUPPORTED_INTERVALS:
        raise ValueError("Interval must be 5min, 15min, 30min, or 1h.")
    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("Timezone must be a valid IANA timezone name.")
    try:
        zone = ZoneInfo(timezone.strip())
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError(f"Unknown timezone: {timezone!r}.") from exc

    start_naive = pd.Timestamp(datetime.combine(observation_date, start_time))
    end_naive = pd.Timestamp(datetime.combine(observation_date, end_time))
    try:
        start = start_naive.tz_localize(zone, ambiguous="raise", nonexistent="raise")
        end = end_naive.tz_localize(zone, ambiguous="raise", nonexistent="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "The selected local time is ambiguous or does not exist in this timezone."
        ) from exc

    times = pd.date_range(start=start, end=end, freq=interval, inclusive="both")
    if times.empty:
        raise ValueError("The selected period does not contain any calculation times.")
    return times


def calculate_solar_parameters(
    latitude: float,
    longitude: float,
    altitude: float,
    timezone: str,
    observation_date: date,
    start_time: time,
    end_time: time,
    interval: str = "15min",
) -> pd.DataFrame:
    """Calculate solar position and modeled Ineichen clear-sky irradiance.

    The returned DataFrame has a timezone-aware DatetimeIndex. Irradiance values
    are clear-sky references, not measurements or cloud-adjusted estimates.
    """
    try:
        latitude_value = float(latitude)
        longitude_value = float(longitude)
        altitude_value = float(altitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude, longitude, and altitude must be numeric.") from exc
    if not np.isfinite(latitude_value) or not -90.0 <= latitude_value <= 90.0:
        raise ValueError("Latitude must be finite and between -90 and 90 degrees.")
    if not np.isfinite(longitude_value) or not -180.0 <= longitude_value <= 180.0:
        raise ValueError("Longitude must be finite and between -180 and 180 degrees.")
    if not np.isfinite(altitude_value):
        raise ValueError("Altitude must be finite.")

    times = generate_observation_times(
        observation_date,
        start_time,
        end_time,
        timezone,
        interval,
    )
    location = pvlib.location.Location(
        latitude=latitude_value,
        longitude=longitude_value,
        tz=times.tz,
        altitude=altitude_value,
    )
    solar_position = location.get_solarposition(times)
    clear_sky = location.get_clearsky(times, model="ineichen")

    below_horizon = solar_position["apparent_zenith"] >= 90.0
    clear_sky.loc[below_horizon, ["ghi", "dni", "dhi"]] = 0.0

    result = pd.DataFrame(
        {
            "apparent_zenith": solar_position["apparent_zenith"],
            "solar_zenith": solar_position["zenith"],
            "solar_azimuth": solar_position["azimuth"],
            "solar_elevation": solar_position["elevation"],
            "ghi": clear_sky["ghi"],
            "dni": clear_sky["dni"],
            "dhi": clear_sky["dhi"],
        },
        index=times,
    )
    result.index.name = "Timestamp"
    return result


def calculate_solar_parameters_at(
    latitude: float,
    longitude: float,
    altitude: float,
    timezone: str,
    observation_timestamp: datetime | pd.Timestamp,
) -> pd.DataFrame:
    """Calculate solar position and clear-sky reference at one exact instant.

    A naive timestamp is interpreted as local wall time in ``timezone``; an
    aware timestamp is converted to that timezone without changing its instant.
    """
    try:
        latitude_value = float(latitude)
        longitude_value = float(longitude)
        altitude_value = float(altitude)
    except (TypeError, ValueError) as exc:
        raise ValueError("Latitude, longitude, and altitude must be numeric.") from exc
    if not np.isfinite(latitude_value) or not -90.0 <= latitude_value <= 90.0:
        raise ValueError("Latitude must be finite and between -90 and 90 degrees.")
    if not np.isfinite(longitude_value) or not -180.0 <= longitude_value <= 180.0:
        raise ValueError("Longitude must be finite and between -180 and 180 degrees.")
    if not np.isfinite(altitude_value):
        raise ValueError("Altitude must be finite.")
    if not isinstance(timezone, str) or not timezone.strip():
        raise ValueError("Timezone must be a valid IANA timezone name.")
    try:
        zone = ZoneInfo(timezone.strip())
    except (ZoneInfoNotFoundError, TypeError) as exc:
        raise ValueError(f"Unknown timezone: {timezone!r}.") from exc
    try:
        timestamp = pd.Timestamp(observation_timestamp)
        if pd.isna(timestamp):
            raise ValueError("Observation timestamp is required.")
        if timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(
                zone, ambiguous="raise", nonexistent="raise"
            )
        else:
            timestamp = timestamp.tz_convert(zone)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid observation timestamp: {exc}") from exc

    times = pd.DatetimeIndex([timestamp], name="Timestamp")
    location = pvlib.location.Location(
        latitude=latitude_value,
        longitude=longitude_value,
        tz=times.tz,
        altitude=altitude_value,
    )
    solar_position = location.get_solarposition(times)
    clear_sky = location.get_clearsky(times, model="ineichen")
    if solar_position["apparent_zenith"].iloc[0] >= 90.0:
        clear_sky.loc[:, ["ghi", "dni", "dhi"]] = 0.0
    result = pd.DataFrame(
        {
            "apparent_zenith": solar_position["apparent_zenith"],
            "solar_zenith": solar_position["zenith"],
            "solar_azimuth": solar_position["azimuth"],
            "solar_elevation": solar_position["elevation"],
            "ghi": clear_sky["ghi"],
            "dni": clear_sky["dni"],
            "dhi": clear_sky["dhi"],
        },
        index=times,
    )
    result.index.name = "Timestamp"
    return result


def solar_results_to_csv(results: pd.DataFrame) -> bytes:
    """Serialize solar results with timezone-aware timestamps and readable headers."""
    if not isinstance(results.index, pd.DatetimeIndex) or results.index.tz is None:
        raise ValueError("Solar results must use a timezone-aware DatetimeIndex.")
    display_results = results.rename(columns=SOLAR_RESULT_LABELS)
    output = StringIO()
    display_results.to_csv(
        output,
        index_label="Timestamp",
        float_format="%.2f",
        lineterminator="\n",
    )
    return output.getvalue().encode("utf-8")
