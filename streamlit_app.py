"""AgroPulse — Smart Agronomy Studio (Crop & Yield Prediction)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="AgroPulse · Crop & Yield Studio",
    page_icon=":material/eco:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Theme-adaptive brand logo
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
logo_file = "logo_dark.svg" if st.context.theme.type == "dark" else "logo.svg"
logo_path = ASSETS_DIR / logo_file
if logo_path.exists():
    st.logo(str(logo_path), size="large")

page = st.navigation(
    [
        st.Page(
            "app_pages/crop_prediction.py",
            title="Crop prediction",
            icon=":material/eco:",
            default=True,
        ),
        st.Page(
            "app_pages/yield_prediction.py",
            title="Yield prediction",
            icon=":material/agriculture:",
        ),
    ],
    position="top",
)

page.run()
