from datetime import date, time
from io import BytesIO

import pandas as pd
import pytest

from core.solar_calculation import (
    calculate_solar_parameters,
    generate_observation_times,
    solar_results_to_csv,
)


def test_solar_calculation_returns_timezone_aware_day_and_night_values():
    results = calculate_solar_parameters(
        latitude=-7.9666,
        longitude=112.6326,
        altitude=500,
        timezone="Asia/Jakarta",
        observation_date=date(2024, 6, 21),
        start_time=time(0, 0),
        end_time=time(23, 0),
        interval="1h",
    )

    assert str(results.index.tz) == "Asia/Jakarta"
    assert len(results) == 24
    assert results.loc["2024-06-21 00:00+07:00", "solar_elevation"] < 0
    assert results.loc["2024-06-21 00:00+07:00", ["ghi", "dni", "dhi"]].eq(0).all()
    noon = results.loc["2024-06-21 12:00+07:00"]
    assert noon["solar_elevation"] > 0
    assert noon["ghi"] > 0
    assert noon["dni"] > 0
    assert noon["dhi"] > 0


def test_observation_times_use_requested_interval_and_do_not_exceed_end():
    times = generate_observation_times(
        date(2024, 1, 1),
        time(7, 0),
        time(8, 10),
        "Asia/Jakarta",
        interval="30min",
    )

    assert len(times) == 3
    assert times[-1].strftime("%H:%M") == "08:00"
    assert str(times.tz) == "Asia/Jakarta"


@pytest.mark.parametrize(
    ("interval", "sample_count"),
    [("5min", 13), ("15min", 5), ("30min", 3), ("1h", 2)],
)
def test_observation_times_support_each_configured_interval(interval, sample_count):
    times = generate_observation_times(
        date(2024, 1, 1),
        time(7, 0),
        time(8, 0),
        "Asia/Jakarta",
        interval=interval,
    )

    assert len(times) == sample_count
    assert times[-1].strftime("%H:%M") == "08:00"


def test_observation_times_reject_invalid_date_values():
    with pytest.raises(ValueError, match="Observation date"):
        generate_observation_times(
            "2024-01-01",
            time(7, 0),
            time(8, 0),
            "Asia/Jakarta",
        )


@pytest.mark.parametrize(
    ("start_time", "end_time"),
    [(time(9, 0), time(9, 0)), (time(10, 0), time(9, 0))],
)
def test_observation_times_reject_non_increasing_period(start_time, end_time):
    with pytest.raises(ValueError, match="earlier"):
        generate_observation_times(
            date(2024, 1, 1),
            start_time,
            end_time,
            "Asia/Jakarta",
        )


@pytest.mark.parametrize(
    ("observation_date", "start_time", "end_time"),
    [
        (date(2024, 3, 10), time(2, 15), time(3, 30)),
        (date(2024, 11, 3), time(1, 15), time(2, 30)),
    ],
)
def test_observation_times_reject_nonexistent_or_ambiguous_local_times(
    observation_date,
    start_time,
    end_time,
):
    with pytest.raises(ValueError, match="ambiguous or does not exist"):
        generate_observation_times(
            observation_date,
            start_time,
            end_time,
            "America/New_York",
        )


def test_solar_calculation_rejects_invalid_timezone_coordinates_and_interval():
    base = {
        "latitude": -7.9666,
        "longitude": 112.6326,
        "altitude": 500,
        "timezone": "Not/A_Timezone",
        "observation_date": date(2024, 6, 21),
        "start_time": time(6, 0),
        "end_time": time(7, 0),
    }
    with pytest.raises(ValueError, match="Unknown timezone"):
        calculate_solar_parameters(**base)

    base["timezone"] = "Asia/Jakarta"
    base["latitude"] = 91
    with pytest.raises(ValueError, match="Latitude"):
        calculate_solar_parameters(**base)

    base["latitude"] = -7.9666
    with pytest.raises(ValueError, match="Interval"):
        calculate_solar_parameters(**base, interval="10min")


def test_solar_csv_export_keeps_local_timestamps_and_two_decimal_values():
    results = calculate_solar_parameters(
        latitude=-7.9666,
        longitude=112.6326,
        altitude=500,
        timezone="Asia/Jakarta",
        observation_date=date(2024, 6, 21),
        start_time=time(12, 0),
        end_time=time(13, 0),
        interval="1h",
    )

    exported = pd.read_csv(BytesIO(solar_results_to_csv(results)))

    assert exported.columns.tolist() == [
        "Timestamp",
        "Apparent Zenith (°)",
        "Solar Zenith (°)",
        "Solar Azimuth (°)",
        "Solar Elevation (°)",
        "GHI (W/m²)",
        "DNI (W/m²)",
        "DHI (W/m²)",
    ]
    assert exported.loc[0, "Timestamp"].endswith("+07:00")
    assert exported.loc[0, "GHI (W/m²)"] == round(results.iloc[0]["ghi"], 2)
