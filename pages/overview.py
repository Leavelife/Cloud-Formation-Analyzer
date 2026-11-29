import streamlit as st
from components.i18n import t

def render_overview():
    st.markdown(
        f'<div class="hero"><div class="eyebrow">{t("DIGITAL IMAGE PROCESSING · ANALYSIS WORKSPACE")}</div>'
        f'<h1>{t("Understand the sky.<br>Measure the clouds.")}</h1>'
        f'<p>{t("Turn a sky photograph into measurable visual information. Explore classical color, texture, superpixel, and regional cloud evidence through one transparent pipeline.")}</p></div>',
        unsafe_allow_html=True,
    )
    a,b = st.columns([1.55,1])
    with a:
        st.markdown(
            f'<div class="panel"><div class="eyebrow">{t("THE OBJECTIVE")}</div>'
            f'<div class="panel-title">{t("From pixels to cloud coverage")}</div>'
            f'<p>{t("Cloud Formation Analyzer combines baseline color methods with SLIC regional analysis, thin/dark-cloud evidence, adaptive fusion, and uncertainty visualization.")}</p>'
            f'<p class="small-muted">{t("Coverage is measured only across valid sky pixels in the selected ROI. This is an experimental image estimate, not a weather forecast or meteorological measurement.")}</p></div>',
            unsafe_allow_html=True,
        )
        if st.button(t("Start an analysis  →"), type="primary"):
            st.session_state.active_page = "Image Input"
            st.rerun()
    with b:
        st.markdown(
            f'<div class="panel"><div class="eyebrow">{t("PROCESS OVERVIEW")}</div>'
            f'<div class="panel-title">{t("A simple, inspectable workflow")}</div>'
            f'<ol><li>{t("Upload a sky photograph")}</li><li>{t("Define the valid sky ROI")}</li>'
            f'<li>{t("Configure and run segmentation")}</li><li>{t("Compare masks and feature evidence")}</li>'
            f'<li>{t("Analyze coverage or evaluate ground truth")}</li></ol></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    st.markdown(f"### {t('Analysis workflow')}")
    cols = st.columns(4)
    steps = [("01","Acquire","Load a JPG, JPEG, or PNG image."),("02","Segment","Compare baseline, regional, thin, and dark methods."),("03","Refine","Inspect morphology and ambiguous evidence."),("04","Measure","Calculate coverage or compare against ground truth.")]
    for col,(n,title,desc) in zip(cols,steps):
        with col:
            st.markdown(
                f'<div class="metric workflow-card"><div class="eyebrow">{n}</div>'
                f'<div class="panel-title">{t(title)}</div><div class="small-muted">{t(desc)}</div></div>',
                unsafe_allow_html=True,
            )
