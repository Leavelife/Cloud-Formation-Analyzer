import io
import streamlit as st
import numpy as np
from PIL import Image, ImageDraw
import hashlib
from core.acquisition import extract_image_capture_timestamp, load_rgb_image
from components.i18n import t

def _draw_roi_preview(image_rgb, roi):
    preview = Image.fromarray(image_rgb.copy())
    draw = ImageDraw.Draw(preview)
    x1, y1, x2, y2 = roi
    draw.rectangle((x1, y1, x2, y2), outline=(57, 169, 232), width=max(3, image_rgb.shape[1] // 300))
    return preview

def render_image_input():
    st.markdown(
        f'<div class="eyebrow">{t("STEP 01 / ACQUISITION")}</div><h1>{t("Image input")}</h1>'
        f'<p>{t("Upload a sky photo, then choose the area to analyze. Objects outside the selected area are ignored.")}</p>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(t("Drop a sky image here"), type=["jpg", "jpeg", "png"])
    if uploaded:
        try:
            image_bytes = uploaded.getvalue()
            image_digest = hashlib.sha256(image_bytes).hexdigest()
            if st.session_state.get("image_digest") != image_digest:
                st.session_state.processed = None
                st.session_state.roi = None
                st.session_state.pop("integrated_feature_record", None)
                for key in ("roi_x1", "roi_x2", "roi_y1", "roi_y2", "polygon_points_text"):
                    st.session_state.pop(key, None)
            image = Image.open(io.BytesIO(image_bytes))
            capture_timestamp = extract_image_capture_timestamp(image)
            arr, image_format = load_rgb_image(io.BytesIO(image_bytes))
            st.session_state.image_rgb = arr
            st.session_state.file_name = uploaded.name
            st.session_state.image_format = image_format
            st.session_state.image_digest = image_digest
            st.session_state.image_capture_timestamp = capture_timestamp
        except Exception as e:
            st.error(t("Could not read image: {error}", error=e))

    if st.session_state.image_rgb is None:
        st.info(t("Upload an image to begin. For the best baseline result, use a photo that shows a clear sky area with minimal buildings, trees, or foreground objects."))
        return

    arr = st.session_state.image_rgb
    capture_timestamp = st.session_state.get("image_capture_timestamp")
    if capture_timestamp is None:
        st.caption(t("No usable EXIF capture timestamp was found. Enter the observation date and time in Cloud-Solar Feature Analysis."))
    else:
        st.caption(t("EXIF capture timestamp: {timestamp}", timestamp=capture_timestamp.isoformat()))
    h, w = arr.shape[:2]
    if st.session_state.roi is None:
        st.session_state.roi = (0, 0, w, h)
    x1, y1, x2, y2 = st.session_state.roi

    st.markdown(f"### {t('Select the sky analysis region')}")
    st.caption(t("Adjust the four boundaries. The blue rectangle marks the selected region; everything outside it is excluded."))
    preview_col, info_col = st.columns([1.5, 1], gap="large")
    with preview_col:
        st.image(_draw_roi_preview(arr, (x1, y1, x2, y2)), caption=t("Selected region preview"), use_container_width=True)
    with info_col:
        st.markdown(f'<div class="panel"><div class="panel-title">{t("Image properties")}</div>', unsafe_allow_html=True)
        st.metric(t("Image format"), st.session_state.get("image_format", "Unknown"))
        st.metric(t("Image dimensions"), f"{w} × {h} px")
        st.metric(t("Selected region"), f"{max(0,x2-x1)} × {max(0,y2-y1)} px")
        st.markdown(f'<div class="small-muted">{t("File")}: {st.session_state.file_name}</div></div>', unsafe_allow_html=True)

    st.markdown(f"#### {t('Region boundaries')}")
    c1, c2 = st.columns(2)
    with c1:
        nx1 = st.slider(t("Left (X1)"), 0, max(1, w-1), min(x1, w-1), key="roi_x1")
        ny1 = st.slider(t("Top (Y1)"), 0, max(1, h-1), min(y1, h-1), key="roi_y1")
    with c2:
        nx2 = st.slider(t("Right (X2)"), 1, w, max(1, min(x2, w)), key="roi_x2")
        ny2 = st.slider(t("Bottom (Y2)"), 1, h, max(1, min(y2, h)), key="roi_y2")

    valid = nx2 > nx1 and ny2 > ny1
    if valid:
        next_roi = (nx1, ny1, nx2, ny2)
        if st.session_state.roi != next_roi:
            st.session_state.processed = None
        st.session_state.roi = next_roi
        st.success(t("Analysis region is valid. Only this region will be processed."))
        cropped = arr[ny1:ny2, nx1:nx2]
        st.image(cropped, caption=t("Exact region sent to the processing pipeline"), use_container_width=True)
        with st.expander(t("Optional polygon exclusion / sky validity mask")):
            st.caption(t("Enter full-image coordinates to create a polygon inside the rectangle. Format: x1,y1; x2,y2; x3,y3"))
            polygon_text = st.text_input(
                t("Polygon points"),
                value=st.session_state.get("polygon_points_text", ""),
                key="polygon_points_text",
                placeholder=f"{nx1},{ny1}; {nx2},{ny1}; {nx2},{ny2}; {nx1},{ny2}",
            )
            previous = st.session_state.processed
            if previous is not None and previous.get("polygon_text") != polygon_text:
                st.session_state.processed = None
            st.caption(t("Use this to exclude buildings, trees, or other non-sky material. A polygon is an approximation and must be checked visually."))
    else:
        st.error(t("Invalid region: right must be greater than left, and bottom must be greater than top."))

    if st.button(t("Continue to processing →"), type="primary", disabled=not valid):
        st.session_state.processed = None
        st.session_state.active_page = "Processing"
        st.rerun()
