import streamlit as st
from components.i18n import t

PAGES = [
    "Overview", "Image Input", "Processing", "Segmentation", "Analysis",
    "Solar Analysis", "Cloud-Solar Feature Analysis", "Solar Irradiance Estimation",
]

LANGUAGES = ("English", "Bahasa Indonesia")
LANGUAGE_CODES = {"English": "EN", "Bahasa Indonesia": "ID"}


def _on_tab_change():
    # Dipanggil saat pengguna mengklik tab. Klik pada tab yang sudah aktif
    # mengembalikan None pada segmented_control; abaikan saja.
    selected = st.session_state.get("main_nav")
    if selected in PAGES:
        st.session_state.active_page = selected


def render_navbar():
    if st.session_state.get("active_page") not in PAGES:
        st.session_state.active_page = PAGES[0]
    if st.session_state.get("language") not in LANGUAGES:
        st.session_state.language = LANGUAGES[0]

    # Sinkronkan tab dengan halaman aktif, supaya tombol "Continue ->" di
    # dalam halaman (yang mengubah active_page) ikut memindahkan tab.
    st.session_state.main_nav = st.session_state.active_page

    # Header penuh lebar: [brand] [tab di tengah] [dropdown bahasa di kanan].
    # Posisi/gaya diatur CSS lewat kelas .st-key-app_header (components/styles.py).
    with st.container(key="app_header"):
        st.markdown(
            '<div class="topbar">'
            '<div class="brand-mark">CF</div>'
            '<div class="brand-text">'
            '<div class="brand">CLOUD FORMATION<br>ANALYZER</div>'
            f'<div class="small-muted">{t("CLASSICAL COMPUTER VISION · SKY IMAGING")}</div>'
            '</div></div>',
            unsafe_allow_html=True,
        )
        if hasattr(st, "segmented_control"):
            # Deretan tombol (tanpa lingkaran radio); tab aktif disorot kotak berwarna.
            st.segmented_control(
                t("Navigate to a page"),
                PAGES,
                format_func=t,
                key="main_nav",
                on_change=_on_tab_change,
                label_visibility="collapsed",
            )
        else:  # Streamlit lama (< 1.40): kembali ke radio horizontal
            st.radio(
                t("Navigate to a page"),
                PAGES,
                format_func=t,
                horizontal=True,
                key="main_nav",
                on_change=_on_tab_change,
                label_visibility="collapsed",
            )
        st.selectbox(
            t("Language"),
            LANGUAGES,
            format_func=LANGUAGE_CODES.get,
            key="language",
            label_visibility="collapsed",
        )
