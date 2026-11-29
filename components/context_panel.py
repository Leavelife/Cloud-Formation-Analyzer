"""Display optional solar and clear-sky metadata beside the opacity map."""

import streamlit as st

FIELDS = (
    ("clear_sky_ghi", "Clear-sky GHI", "W/m²"),
    ("clear_sky_dni", "Clear-sky DNI", "W/m²"),
    ("clear_sky_dhi", "Clear-sky DHI", "W/m²"),
    ("solar_zenith", "Solar zenith", "deg"),
    ("solar_azimuth", "Solar azimuth", "deg"),
    ("solar_elevation", "Solar elevation", "deg"),
    ("observation_timestamp", "Observation timestamp", ""),
)


def render_supporting_context(context: dict | None) -> None:
    """Show irradiance and solar angles as context, not as classification inputs."""
    st.markdown("#### Supporting solar and clear-sky context")
    if not isinstance(context, dict):
        st.caption("No supporting context was attached. Classification uses the image only.")
        return
    st.caption(context.get("note", "Shown as metadata only."))
    values = context.get("values", {})
    columns = st.columns(4)
    for index, (key, label, unit) in enumerate(FIELDS):
        raw = values.get(key)
        if raw is None:
            shown = "—"
        elif isinstance(raw, float):
            shown = f"{raw:g} {unit}".strip()
        else:
            shown = str(raw)
        columns[index % 4].metric(label, shown)
