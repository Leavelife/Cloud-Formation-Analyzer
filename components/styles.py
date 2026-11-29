import streamlit as st
from urllib.parse import quote


def _sky_background() -> str:
    """Latar langit: matahari lembut + awan blur, dibuat sebagai SVG inline."""
    puffs = [(-90, 12, 95, 34), (-30, -6, 80, 46), (40, -14, 92, 52),
             (105, 6, 84, 36), (10, 20, 150, 30)]

    def cloud(cx, cy, scale, opacity):
        body = "".join(
            f"<ellipse cx='{cx + dx * scale:.0f}' cy='{cy + dy * scale:.0f}' "
            f"rx='{rx * scale:.0f}' ry='{ry * scale:.0f}'/>"
            for dx, dy, rx, ry in puffs
        )
        return f"<g fill='white' opacity='{opacity}' filter='url(#soft)'>{body}</g>"

    clouds = "".join(cloud(*c) for c in [
        (250, 130, 1.3, .90), (720, 70, 1.0, .75), (1100, 250, 1.5, .80),
        (420, 360, .9, .50), (120, 560, 1.2, .55), (1450, 620, 1.4, .60),
        (820, 790, 1.7, .55),
    ])
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1600 900' "
        "preserveAspectRatio='xMidYMid slice'>"
        "<defs><filter id='soft' x='-30%' y='-60%' width='160%' height='220%'>"
        "<feGaussianBlur stdDeviation='16'/></filter>"
        "<radialGradient id='sun'>"
        "<stop offset='0' stop-color='#FFF6D6' stop-opacity='.95'/>"
        "<stop offset='.45' stop-color='#FFF0BF' stop-opacity='.35'/>"
        "<stop offset='1' stop-color='#FFF0BF' stop-opacity='0'/></radialGradient></defs>"
        "<circle cx='1380' cy='110' r='320' fill='url(#sun)'/>"
        f"{clouds}</svg>"
    )
    return f'url("data:image/svg+xml,{quote(svg)}")'


def inject_styles():
    css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root {
        --ink:#18375A; --blue:#39A9E8; --blue-dark:#287FAB;
        --muted:#68788A; --paper:#F5F7FA; --line:#DDE7F0;
        --shadow:0 12px 34px rgba(25,59,99,.08);
        --shadow-soft:0 5px 18px rgba(25,59,99,.055);
    }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; scroll-behavior:smooth; }
    .stApp {
        background:
            __SKY__ center top / cover no-repeat fixed,
            linear-gradient(180deg, #BFE0F7 0%, #D9ECFA 30%, #EDF6FC 65%, #F7FAFD 100%) fixed;
        color:#172B42;
    }
    [data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stAppToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display:none !important; }
    .block-container { max-width:1380px; padding:6.4rem 2rem 4rem; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--ink); letter-spacing:-.035em; }
    h1 { font-size:clamp(38px,4.2vw,58px) !important; line-height:1.05 !important; font-weight:800 !important; margin-bottom:.55rem !important; }
    h2 { font-size:clamp(25px,2.2vw,34px) !important; }
    h3 { font-size:20px !important; }
    p, li { color:#536579; line-height:1.65; }
    .topbar { display:flex; align-items:center; gap:12px; animation:fadeDown .48s ease-out both; }
    .brand-mark {
        flex-shrink:0; width:42px; height:42px; border-radius:12px; display:flex; align-items:center; justify-content:center;
        background:linear-gradient(135deg,#39A9E8,#18375A); color:#fff;
        font-family:'Manrope'; font-weight:800; font-size:15px; letter-spacing:-.02em;
        box-shadow:0 8px 20px rgba(24,55,90,.22);
    }
    .brand { font-family:'Manrope'; font-weight:800; color:var(--ink); font-size:14px; letter-spacing:-.02em; line-height:1.15; white-space:nowrap; }
    .brand-text .small-muted { display:none; margin-top:2px; font-size:10.5px; letter-spacing:.06em; line-height:1.2; white-space:nowrap; }
    /* ---------- Header penuh lebar (menempel di atas) ---------- */
    .st-key-app_header {
        position:fixed !important; top:0; left:0; right:0; width:auto !important; z-index:1000;
        display:grid !important; grid-template-columns:minmax(0,1fr) auto minmax(0,1fr);
        grid-template-areas:"brand nav lang"; align-items:center; column-gap:18px; row-gap:6px;
        padding:10px 28px; box-sizing:border-box;
        background:linear-gradient(180deg, rgba(255,255,255,.94), rgba(255,255,255,.84));
        border-bottom:1px solid rgba(206,221,233,.95);
        box-shadow:0 8px 28px rgba(25,59,99,.08);
        backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px);
    }
    .st-key-app_header > div { min-width:0; width:auto !important; }
    .st-key-app_header > div:nth-child(1) { grid-area:brand; justify-self:start; }
    .st-key-app_header > div:nth-child(2) { grid-area:nav; justify-self:center; max-width:100%; }
    .st-key-app_header > div:nth-child(3) { grid-area:lang; justify-self:end; }
    /* ---------- Tab navigasi (segmented control) ---------- */
    .st-key-main_nav, .st-key-main_nav > div { width:auto !important; max-width:100%; }
    .st-key-main_nav [data-testid="stButtonGroup"], .st-key-main_nav [role="radiogroup"] {
        display:flex !important; flex-wrap:nowrap !important; justify-content:safe center; gap:4px !important;
        width:auto !important; max-width:100%; overflow-x:auto; scrollbar-width:none;
        background:transparent !important; border:0 !important; box-shadow:none !important; padding:3px !important;
    }
    .st-key-main_nav [data-testid="stButtonGroup"]::-webkit-scrollbar, .st-key-main_nav [role="radiogroup"]::-webkit-scrollbar { display:none; }
    .st-key-main_nav button {
        flex:0 0 auto; white-space:nowrap; min-height:0 !important; padding:10px 16px !important;
        border:0 !important; border-radius:8px !important; background:transparent !important;
        box-shadow:none !important; cursor:pointer; transition:background .18s ease, color .18s ease;
    }
    .st-key-main_nav button *, .st-key-main_nav button p {
        margin:0; font-size:15px !important; font-weight:700 !important; line-height:1.25; color:#3F566C !important;
        transition:color .18s ease;
    }
    .st-key-main_nav button:hover { background:rgba(30,115,190,.12) !important; }
    .st-key-main_nav button:hover * { color:var(--ink) !important; }
    .st-key-main_nav button[data-testid$="Active"], .st-key-main_nav button[kind$="Active"],
    .st-key-main_nav button[aria-checked="true"], .st-key-main_nav button[aria-pressed="true"] {
        background:#1E73BE !important; box-shadow:0 4px 12px rgba(30,115,190,.35) !important;
    }
    .st-key-main_nav button[data-testid$="Active"] *, .st-key-main_nav button[kind$="Active"] *,
    .st-key-main_nav button[aria-checked="true"] *, .st-key-main_nav button[aria-pressed="true"] * { color:#fff !important; }
    .st-key-main_nav button[data-testid$="Active"]:hover, .st-key-main_nav button[kind$="Active"]:hover { background:#1A66AA !important; }
    /* ---------- Dropdown bahasa (EN / ID) ---------- */
    .st-key-language { width:96px; }
    .st-key-language [data-baseweb="select"] > div {
        min-height:38px; border-radius:11px; background:rgba(255,255,255,.95);
        border:1px solid #CFDDE9; cursor:pointer; transition:border-color .2s ease, box-shadow .2s ease;
    }
    .st-key-language [data-baseweb="select"] > div:hover { border-color:var(--blue); box-shadow:0 4px 12px rgba(24,55,90,.10); }
    .st-key-language [data-baseweb="select"] div[value], .st-key-language [data-baseweb="select"] span { font-weight:800; color:var(--ink); }
    .st-key-language [data-baseweb="select"] input { caret-color:transparent; cursor:pointer; }
    .eyebrow { text-transform:uppercase; letter-spacing:.16em; color:#328FC6; font-size:11px; font-weight:800; margin-bottom:10px; }
    .hero { padding:44px 0 30px; animation:fadeUp .58s ease-out both; }
    .hero h1 { font-size:clamp(44px,5.6vw,72px) !important; line-height:.98 !important; max-width:850px; margin:0 0 20px; }
    .hero p { font-size:17px; line-height:1.75; max-width:680px; }
    .panel {
        background:rgba(255,255,255,.88); border:1px solid var(--line); border-radius:20px;
        padding:24px; backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px); box-shadow:var(--shadow-soft);
        transition:transform .28s cubic-bezier(.2,.8,.2,1), box-shadow .28s ease, border-color .28s ease;
    }
    .panel:hover { transform:translateY(-3px); box-shadow:var(--shadow); border-color:#CEDDE9; }
    .panel-title { font-family:'Manrope'; color:var(--ink); font-size:17px; font-weight:800; margin-bottom:7px; }
    .small-muted { color:var(--muted); font-size:13px; }
    .metric {
        background:rgba(255,255,255,.96); border:1px solid var(--line); border-radius:16px;
        padding:18px 20px; box-shadow:var(--shadow-soft);
        transition:transform .25s ease, box-shadow .25s ease;
    }
    .metric:hover { transform:translateY(-2px); box-shadow:var(--shadow); }
    .metric-label { color:var(--muted); font-size:12px; font-weight:700; text-transform:uppercase; letter-spacing:.08em; }
    .metric-value { color:var(--ink); font-family:'Manrope'; font-size:30px; font-weight:800; margin-top:6px; }
    div.stButton > button {
        border-radius:11px; border:1px solid #D5E1EC; font-weight:700;
        min-height:44px; background:#fff; color:var(--ink);
        transition:all .22s cubic-bezier(.2,.8,.2,1);
    }
    div.stButton > button:hover {
        border-color:#A9C8DC; transform:translateY(-1px);
        box-shadow:0 7px 18px rgba(24,55,90,.09);
    }
    div.stButton > button:active { transform:translateY(0) scale(.985); }
    div.stButton > button[kind="primary"] { background:var(--ink); border-color:var(--ink); color:#fff; }
    div.stButton > button[kind="primary"]:hover { background:#214b78; border-color:#214b78; }
    [data-testid="stFileUploader"] {
        background:rgba(255,255,255,.96); border:1.5px dashed #A9C3D7;
        border-radius:18px; padding:20px;
        transition:border-color .22s ease, background .22s ease, transform .22s ease;
    }
    [data-testid="stFileUploader"]:hover { border-color:var(--blue); background:#F9FCFF; transform:translateY(-1px); }
    [data-testid="stTabs"] button {
        font-weight:700; border-radius:9px 9px 0 0;
        transition:color .18s ease, background .18s ease;
    }
    [data-testid="stTabs"] [aria-selected="true"] { color:var(--ink); border-bottom-color:var(--blue); }
    [data-testid="stDataFrame"], [data-testid="stImage"] {
        border-radius:16px; overflow:hidden;
        box-shadow:var(--shadow-soft);
        animation:fadeUp .42s ease-out both;
    }
    [data-testid="stMetric"] {
        background:rgba(255,255,255,.96); border:1px solid var(--line);
        border-radius:16px; padding:17px 18px; box-shadow:var(--shadow-soft);
        transition:transform .22s ease, box-shadow .22s ease;
    }
    [data-testid="stMetric"]:hover { transform:translateY(-2px); box-shadow:var(--shadow); }
    [data-testid="stAlert"], [data-baseweb="notification"] {
        border-radius:14px; border:1px solid var(--line);
        animation:fadeUp .34s ease-out both;
    }
    [data-testid="stRadio"] [role="radiogroup"], [data-testid="stSelectbox"] > div { transition:all .18s ease; }
    [data-testid="stExpander"] {
        border:1px solid var(--line); border-radius:14px; background:#fff;
        overflow:hidden; box-shadow:var(--shadow-soft);
    }
    [data-testid="stExpander"] summary { transition:background .18s ease; }
    [data-testid="stExpander"] summary:hover { background:#F7FAFD; }
    hr { border:0; height:1px; background:linear-gradient(90deg, transparent, var(--line), transparent); margin:2rem 0; }
    .workflow-card { position:relative; overflow:hidden; }
    .workflow-card::after {
        content:""; position:absolute; width:70px; height:70px; right:-35px; bottom:-35px;
        border-radius:50%; background:rgba(57,169,232,.07);
        transition:transform .35s ease;
    }
    .workflow-card:hover::after { transform:scale(1.7); }
    footer { visibility:hidden; }
    @keyframes fadeUp { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
    @keyframes fadeDown { from { opacity:0; transform:translateY(-8px); } to { opacity:1; transform:translateY(0); } }
    @media (max-width: 1640px) {
        .st-key-app_header { grid-template-columns:minmax(0,1fr) auto; grid-template-areas:"brand lang" "nav nav"; padding:10px 20px 8px; }
        .st-key-app_header > div:nth-child(2) { justify-self:stretch; }
        .block-container { padding-top:9.6rem !important; }
    }
    @media (max-width: 900px) {
        .block-container { padding:9.4rem 1rem 3rem; }
        .st-key-app_header { padding:8px 12px 6px; }
        h1 { font-size:36px !important; }
        .hero { padding:30px 0 22px; }
        .hero h1 { font-size:43px !important; }
        .panel { padding:20px; }
    }
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation:none !important; transition:none !important; scroll-behavior:auto !important; }
    }
    footer {visibility:hidden;}
    </style>
    """.replace("__SKY__", _sky_background())
    st.markdown(css, unsafe_allow_html=True)
