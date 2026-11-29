import streamlit as st

def render_overview():
    st.markdown(
        '<div class="hero"><div class="eyebrow">DIGITAL IMAGE PROCESSING · CHAPTERS 1–4 AND 9–10</div>'
        '<h1>Cloud type &amp; opacity map.</h1>'
        '<p>One sky photograph is enough. The pipeline labels each valid pixel as clear sky, '
        'thin/translucent cloud, or thick/opaque cloud, then reports cover and an opacity breakdown.</p></div>',
        unsafe_allow_html=True,
    )
    a, b = st.columns([1.55, 1])
    with a:
        st.markdown(
            '<div class="panel"><div class="eyebrow">PRIMARY OUTPUT</div>'
            '<div class="panel-title">A classification map from a single image</div>'
            '<p>Clear sky, thin cloud, and thick cloud are decided from the image lattice: '
            'contrast, spatial and frequency filtering, Otsu and adaptive segmentation, then morphology.</p>'
            '<p class="small-muted">Clear-sky GHI, DNI, DHI, and solar angles are optional context beside the map. '
            'They do not drive the classes and are not turned into panel-efficiency estimates.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Start from one image  →", type="primary"):
            st.session_state.active_page = "Image Input"
            st.rerun()
    with b:
        st.markdown(
            '<div class="panel"><div class="eyebrow">PROCESS OVERVIEW</div>'
            '<div class="panel-title">Single-image workflow</div>'
            '<ol><li>Upload one sky photograph</li>'
            '<li>Optionally record solar context</li>'
            '<li>Prepare intensity, spatial, and frequency features</li>'
            '<li>Segment and refine the opacity map</li>'
            '<li>Read cover, class shares, and the overlay</li></ol></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    st.markdown("### Course mapping")
    cols = st.columns(4)
    steps = [
        ("01", "Ch. 1–2", "Represent f(x, y), neighborhoods, and pixel arithmetic."),
        ("02", "Ch. 3–4", "Stretch contrast, smooth, sharpen, and low-pass in the DFT."),
        ("03", "Ch. 9", "Separate classes with Otsu and adaptive thresholds."),
        ("04", "Ch. 10", "Open, close, fill holes, and keep connected components."),
    ]
    for col, (n, title, desc) in zip(cols, steps):
        with col:
            st.markdown(
                f'<div class="metric workflow-card"><div class="eyebrow">{n}</div>'
                f'<div class="panel-title">{title}</div><div class="small-muted">{desc}</div></div>',
                unsafe_allow_html=True,
            )
