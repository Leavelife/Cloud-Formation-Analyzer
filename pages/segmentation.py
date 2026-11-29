import cv2
import numpy as np
import streamlit as st
from PIL import Image
import io

from components.context_panel import render_supporting_context


def _feature_preview(feature: np.ndarray) -> np.ndarray:
    finite = np.isfinite(feature)
    if not np.any(finite):
        return np.zeros((*feature.shape[:2], 3), dtype=np.uint8)
    values = np.asarray(feature, dtype=np.float32)
    low, high = float(np.min(values[finite])), float(np.max(values[finite]))
    if high - low < 1e-8:
        normalized = np.zeros(values.shape, dtype=np.uint8)
    else:
        normalized = np.clip((values - low) * (255.0 / (high - low)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def _png_bytes(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _show_opacity_map(result: dict) -> None:
    classification = result.get("classification")
    if not isinstance(classification, dict):
        st.info("Run processing again to build the cloud type and opacity map.")
        return
    breakdown = classification["breakdown"]
    st.markdown("## Cloud type and opacity classification map")
    st.caption(
        "Primary result for this single image. Blue is clear sky, amber is thin/translucent cloud, "
        "light gray is thick/opaque cloud, and dark pixels are excluded from analysis. "
        "Counts use valid sky pixels only."
    )
    metrics = st.columns(4)
    metrics[0].metric("Cloud cover", f'{breakdown["cloud_cover_percent"]:.2f}%')
    metrics[1].metric("Clear sky", f'{breakdown["clear_percent"]:.2f}%')
    metrics[2].metric("Thin / translucent", f'{breakdown["thin_percent"]:.2f}%')
    metrics[3].metric("Thick / opaque", f'{breakdown["thick_percent"]:.2f}%')
    st.caption(
        f'Opaque share of detected cloud: {breakdown["opaque_share_of_cloud_percent"]:.2f}%. '
        f'{breakdown["clear_pixels"]:,} clear · {breakdown["thin_pixels"]:,} thin · '
        f'{breakdown["thick_pixels"]:,} thick of {breakdown["valid_pixels"]:,} valid pixels.'
    )
    columns = st.columns(3)
    with columns[0]:
        st.image(result["source"], caption="Input ROI", use_container_width=True)
    with columns[1]:
        st.image(classification["color_map"], caption="Classification map", use_container_width=True)
    with columns[2]:
        st.image(classification["overlay"], caption="Map overlay", use_container_width=True)
    download_cols = st.columns(2)
    with download_cols[0]:
        st.download_button(
            "Download classification map (PNG)",
            data=_png_bytes(classification["color_map"]),
            file_name="cloud_type_opacity_map.png",
            mime="image/png",
        )
    with download_cols[1]:
        st.download_button(
            "Download overlay (PNG)",
            data=_png_bytes(classification["overlay"]),
            file_name="cloud_type_opacity_overlay.png",
            mime="image/png",
        )
    render_supporting_context(result.get("supporting_context"))
    diagnostics = classification.get("diagnostics", {})
    with st.expander("How this map uses Chapters 1–4 and 9–10"):
        for stage in diagnostics.get("chapters", []):
            st.markdown(f'**Chapters {stage["chapter"]} · {stage["stage"]}**')
            st.write(stage["detail"])
        st.caption(
            f"Reference mode: {diagnostics.get('clear_sky_reference', 'n/a')} · "
            f"uniform scene: {diagnostics.get('uniform_scene')} · "
            f"cloud threshold: {diagnostics.get('threshold_cloud')} · "
            f"thick threshold: {diagnostics.get('threshold_thick')}."
        )
        stages = classification.get("stages", {})
        stage_cols = st.columns(3)
        previews = (
            ("contrast_stretched", "Contrast-stretched luminance"),
            ("frequency_lowpass", "DFT Gaussian low-pass"),
            ("cloud_evidence", "Cloud evidence before labeling"),
        )
        for column, (key, caption) in zip(stage_cols, previews):
            if key in stages:
                with column:
                    st.image(_feature_preview(np.asarray(stages[key])), caption=caption, use_container_width=True)
        if stages.get("luminance_histogram"):
            st.bar_chart({"Valid-sky pixels": stages["luminance_histogram"]})
            st.caption("Histogram of contrast-stretched luminance inside the valid sky.")


def render_segmentation():
    st.markdown(
        '<div class="eyebrow">STEP 03 / CLASSIFICATION MAP</div><h1>Cloud type and opacity</h1>'
        '<p>The map below is the primary output. Binary comparison methods remain underneath for inspection; '
        'they are not required to read cloud cover or the opacity breakdown.</p>',
        unsafe_allow_html=True,
    )
    result = st.session_state.processed
    if result is None:
        st.warning("Run processing on one sky image first.")
        if st.button("Open Processing"):
            st.session_state.active_page = "Processing"
            st.rerun()
        return

    _show_opacity_map(result)
    if not isinstance(result.get("classification"), dict):
        return

    required_methods = {
        "Structure-aware", "Thin-cloud enhancement",
        "Dark-cloud enhancement", "Adaptive fusion",
    }
    methods = result.get("methods", {})
    if not required_methods.issubset(methods):
        st.info("The primary map is available. Secondary binary comparisons are unavailable for this result.")
        return

    st.markdown("### Secondary binary comparison")
    st.caption(
        f"Selected method: {result['selected_method']} · "
        f"ROI: {result['roi'][2]-result['roi'][0]} × {result['roi'][3]-result['roi'][1]} px · "
        "time excludes image upload and Streamlit rendering."
    )
    st.markdown("### Thin and dark cloud comparison")
    overview = st.columns(3)
    overview_items = (
        ("source", st.session_state.image_rgb, "Original uploaded image"),
        ("hsv", result["methods"]["Structure-aware"]["refined"], "Existing structure-aware baseline"),
        ("thin", result["methods"]["Thin-cloud enhancement"]["refined"], "Thin-cloud enhancement"),
        ("dark", result["methods"]["Dark-cloud enhancement"]["refined"], "Dark-cloud enhancement"),
        ("fusion", result["methods"]["Adaptive fusion"]["refined"], "Final adaptive fusion"),
        ("ambiguous", result["methods"]["Adaptive fusion"]["ambiguous"], "Ambiguous fusion regions"),
    )
    for index, (key, image, caption) in enumerate(overview_items):
        with overview[index % 3]:
            st.image(
                image,
                caption=caption,
                clamp=key == "ambiguous",
                use_container_width=True,
            )

    names = [
        "HSV", "LAB", "Otsu", "ARGD", "NSV", "HYTA", "Superpixel",
        "Texture + SLIC", "Structure-aware", "Thin-cloud enhancement",
        "Dark-cloud enhancement", "Adaptive fusion", "Hybrid",
    ]
    tabs = st.tabs(names)
    for tab, name in zip(tabs, names):
        method = result["methods"][name]
        with tab:
            left, right = st.columns(2)
            with left:
                st.image(_feature_preview(method["feature"]), caption=f"{name} feature map", use_container_width=True)
                st.image(method["mask"], caption="Binary candidate mask", clamp=True, use_container_width=True)
            with right:
                st.image(method["refined"], caption="Morphologically refined mask", clamp=True, use_container_width=True)
                st.image(method["overlay"], caption="Overlay", use_container_width=True)
            st.caption(
                f"Threshold: {method['threshold']} · "
                f"Processing: {method['processing_ms']:.2f} ms"
            )
            if method["diagnostics"]:
                display_diagnostics = {
                    key: value
                    for key, value in method["diagnostics"].items()
                    if not isinstance(value, np.ndarray)
                }
                st.json(display_diagnostics, expanded=False)
            if name == "HYTA":
                st.line_chart(
                    {"pixel count": method["diagnostics"]["histogram"]},
                    height=180,
                )
                st.caption("Normalized blue/red feature histogram")
            if name == "Hybrid":
                st.image(method["ambiguous"], caption="Ambiguous-score band (not asserted as cloud)", clamp=True, use_container_width=True)
            if name in (
                "Texture + SLIC", "Structure-aware",
                "Thin-cloud enhancement", "Dark-cloud enhancement", "Adaptive fusion",
            ):
                st.image(method["ambiguous"], caption="Ambiguous regions (heuristic score band)", clamp=True, use_container_width=True)

    st.markdown("### Supporting feature diagnostics")
    features = result["features"]
    feature_tabs = st.tabs(["RGB / HSV", "ARGD weights", "Illumination", "Texture", "Superpixel boundaries"])
    with feature_tabs[0]:
        rgb_cols = st.columns(3)
        for index, channel in enumerate(("R", "G", "B")):
            with rgb_cols[index]:
                st.image(_feature_preview(features["rgb"][:, :, index]), caption=f"Normalized RGB {channel}", use_container_width=True)
        hsv_cols = st.columns(3)
        for index, channel in enumerate(("H", "S", "V")):
            with hsv_cols[index]:
                st.image(_feature_preview(features["hsv"][:, :, index].astype(np.float32)), caption=f"HSV {channel}", use_container_width=True)
    with feature_tabs[1]:
        st.image(_feature_preview(features["argd_weights"]), caption="Per-pixel k weight", use_container_width=True)
        st.caption("The base red weight applies globally; the alternate weight applies only to the explicitly user-marked sunlight rectangle.")
    with feature_tabs[2]:
        cols = st.columns(3)
        for col, key, label in zip(
            cols,
            ("brightness", "warmth", "warm_bright_candidates"),
            ("Brightness", "Warmth cue (R−B)", "Warm-bright candidates"),
        ):
            with col:
                image = features["illumination"][key]
                st.image(_feature_preview(image.astype(np.float32)), caption=label, use_container_width=True)
        st.caption("Warm-bright candidates are an image-derived cue, not a detected sun position.")
    with feature_tabs[3]:
        cols = st.columns(3)
        for col, key, label in zip(
            cols,
            ("local_std", "local_entropy", "gradient"),
            ("Local standard deviation", "Local entropy", "Gradient magnitude"),
        ):
            with col:
                st.image(_feature_preview(features["texture"][key]), caption=label, use_container_width=True)
    with feature_tabs[4]:
        st.image(features["structure_boundaries"], caption="Structure-aware superpixel boundaries", clamp=True, use_container_width=True)
        diagnostics = result["methods"]["Structure-aware"]["diagnostics"]
        st.caption(
            f"{diagnostics.get('implementation', 'Unknown implementation')} · "
            f"{diagnostics.get('region_count', 0)} coherent regions"
        )
        st.image(features["superpixel_boundaries"], caption="Local NSV method boundaries", clamp=True, use_container_width=True)

    st.caption("White pixels are cloud candidates; black pixels are non-cloud. The warm-sky penalty and hybrid weighting are tunable experiment choices, not validated universal rules.")
    if st.button("View analysis →", type="primary"):
        st.session_state.active_page = "Analysis"
        st.rerun()
