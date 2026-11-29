"""Optional solar and clear-sky metadata.

These fields are stored beside a classification result. They are not features
and are never read by the opacity classifier.
"""

from __future__ import annotations

CONTEXT_FIELDS = (
    "clear_sky_ghi",
    "clear_sky_dni",
    "clear_sky_dhi",
    "solar_zenith",
    "solar_azimuth",
    "solar_elevation",
    "observation_timestamp",
)

NUMERIC_FIELDS = CONTEXT_FIELDS[:-1]


def normalize_supporting_context(context: dict | None) -> dict:
    """Validate optional metadata and mark it as unused by classification."""
    source = {} if context is None else context
    if not isinstance(source, dict):
        raise ValueError("Supporting context must be a dictionary.")

    values: dict[str, float | str | None] = {}
    for key in NUMERIC_FIELDS:
        raw = source.get(key, None)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            values[key] = None
            continue
        try:
            values[key] = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Supporting context field '{key}' must be a number.") from exc
        if not np_isfinite(values[key]):
            raise ValueError(f"Supporting context field '{key}' must be finite.")

    timestamp = source.get("observation_timestamp", None)
    if timestamp is None or (isinstance(timestamp, str) and timestamp.strip() == ""):
        values["observation_timestamp"] = None
    else:
        values["observation_timestamp"] = str(timestamp).strip()

    return {
        "values": values,
        "role": "supporting_metadata",
        "used_for_classification": False,
        "note": (
            "Clear-sky irradiance, solar angles, and the observation timestamp "
            "are displayed as context only. They do not change pixel classes and "
            "are not used to estimate solar-panel conversion efficiency."
        ),
    }


def np_isfinite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))
