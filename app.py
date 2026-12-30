import streamlit as st
from translations import t

# 1. Page configuration and CSS styling
st.set_page_config(
    page_title="Endolla Barcelona — Data & Governance",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
        [data-testid="collapsedControl"] { display: none; }
    </style>
""", unsafe_allow_html=True)

# 2. Global language selector in the sidebar
if "lang" not in st.session_state:
    st.session_state["lang"] = "ES"

selected_lang = st.sidebar.radio(
    "lang_selector",
    options=["ES", "EN"],
    format_func=lambda x: x,
    horizontal=True,
    label_visibility="collapsed"
)
st.session_state["lang"] = selected_lang

# 3. Route setup using the translation function t()
b2g_page = st.Page(
    "pages/b2g_governance.py",
    title=t("nav_b2g_title"),
    default=True
)

network_desc_page = st.Page(
    "pages/network_description.py",
    title=t("nav_desc_title")
)

# 4. Navigation router (single flat group to avoid redundant category headers)
navigation_router = st.navigation([b2g_page, network_desc_page])

# 5. Execution
navigation_router.run()
