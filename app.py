import streamlit as st
from translations import t

# 1. Page configuration and CSS styling (single source of truth)
qp_lang = st.query_params.get("lang", "ES").upper()
if qp_lang not in ("ES", "EN"):
    qp_lang = "ES"

if "lang" not in st.session_state:
    st.session_state["lang"] = qp_lang

current_lang = st.session_state["lang"]
tab_title = (
    "Endolla B2G · Gobernanza"
    if current_lang == "ES"
    else "Endolla B2G · Governance"
)

st.set_page_config(
    page_title=tab_title,
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
        [data-testid="collapsedControl"] { display: none; }
    </style>
""", unsafe_allow_html=True)

# 2. Global language selector in the sidebar
selected_lang = st.sidebar.radio(
    "lang_selector",
    options=["ES", "EN"],
    index=0 if current_lang == "ES" else 1,
    format_func=lambda x: x,
    horizontal=True,
    label_visibility="collapsed",
)

if selected_lang != current_lang:
    st.session_state["lang"] = selected_lang
    st.query_params["lang"] = selected_lang
    st.rerun()

# 3. Route setup using the translation function t()
b2g_page = st.Page(
    "pages/b2g_governance.py",
    title=t("nav_b2g_title"),
    default=True,
)

network_desc_page = st.Page(
    "pages/network_description.py",
    title=t("nav_desc_title"),
)

# 4. Navigation router (flat list to avoid redundant category headers)
navigation_router = st.navigation([b2g_page, network_desc_page])

# 5. Execution
navigation_router.run()
