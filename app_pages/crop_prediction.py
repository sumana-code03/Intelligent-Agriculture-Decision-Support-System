"""Crop prediction studio — recommends the best crop from soil & climate signals."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from utils.charts import (
    crop_climate_scatter_chart,
    crop_feature_importance_chart,
    crop_fit_range_chart,
    crop_probability_chart,
)
from utils.data import (
    CROP_FEATURES,
    CROP_PRESETS,
    CROP_PROFILES,
    get_crop_summary_stats,
    load_crop_data,
)
from utils.models import load_crop_bundle, predict_crop

# --- Initialize page-specific state ---
DEFAULT_CROP_INPUTS = CROP_PRESETS["Monsoon paddy"]
for feat, default_val in DEFAULT_CROP_INPUTS.items():
    st.session_state.setdefault(f"crop_{feat}", float(default_val))
st.session_state.setdefault("crop_history", [])
st.session_state.setdefault("crop_last_result", None)


def apply_crop_preset() -> None:
    chosen = st.session_state.get("crop_preset_pill")
    if chosen and chosen in CROP_PRESETS:
        for feat, val in CROP_PRESETS[chosen].items():
            st.session_state[f"crop_{feat}"] = float(val)


def load_random_crop_sample() -> None:
    df = load_crop_data()
    sample = df.sample(n=1).iloc[0]
    for feat in CROP_FEATURES:
        st.session_state[f"crop_{feat}"] = float(round(float(sample[feat]), 1))
    st.session_state["crop_preset_pill"] = None
    st.toast(f"Loaded field sample (actual crop: {sample['label'].title()})", icon=":material/shuffle:")


def record_crop_prediction(values: dict[str, float], result: dict) -> None:
    st.session_state["crop_history"].insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Crop": result["crop"].title(),
            "Confidence": round(result["confidence"], 1),
            "N": values["N"],
            "P": values["P"],
            "K": values["K"],
            "Temp (°C)": values["temperature"],
            "Humidity (%)": values["humidity"],
            "pH": values["ph"],
            "Rainfall (mm)": values["rainfall"],
        },
    )
    st.session_state["crop_history"] = st.session_state["crop_history"][:25]


# --- Header ---
crop_df = load_crop_data()
crop_stats = get_crop_summary_stats()
crop_bundle = load_crop_bundle()

header_left, header_right = st.columns([2.2, 1], vertical_alignment="bottom")
with header_left:
    st.title(":material/eco: Crop prediction")
    st.caption(
        "Enter your soil nutrients and local weather conditions to discover the most suitable crop "
        "across 22 agricultural varieties."
    )
with header_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge("22 crops", icon=":material/spa:", color="green")
        st.badge(f"{crop_bundle['accuracy'] * 100:.1f}% accuracy", icon=":material/verified:", color="blue")

# --- Quick scenario presets ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption("Quick presets:")
    st.pills(
        "Crop presets",
        options=list(CROP_PRESETS.keys()),
        selection_mode="single",
        key="crop_preset_pill",
        on_change=apply_crop_preset,
        label_visibility="collapsed",
    )
    st.button(
        "Random sample",
        icon=":material/shuffle:",
        on_click=load_random_crop_sample,
        width="content",
    )

st.space("small")

# --- Main studio layout ---
input_col, result_col = st.columns([1.05, 1.15], gap="large")

with input_col:
    with st.container(border=True):
        top_bar_l, top_bar_r = st.columns([1.4, 1], vertical_alignment="center")
        with top_bar_l:
            st.subheader("Soil & climate profile")
        with top_bar_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                live_mode = st.toggle("Live predict", value=True, key="crop_live_mode")

        st.markdown("**:material/science: Soil nutrients**")
        n_val = st.slider(
            "Nitrogen (N) · kg/ha",
            min_value=0.0,
            max_value=140.0,
            step=1.0,
            key="crop_N",
        )
        p_col, k_col = st.columns(2)
        with p_col:
            p_val = st.slider(
                "Phosphorus (P) · kg/ha",
                min_value=5.0,
                max_value=145.0,
                step=1.0,
                key="crop_P",
            )
        with k_col:
            k_val = st.slider(
                "Potassium (K) · kg/ha",
                min_value=5.0,
                max_value=205.0,
                step=1.0,
                key="crop_K",
            )
        ph_val = st.slider(
            "Soil pH",
            min_value=3.5,
            max_value=9.9,
            step=0.1,
            key="crop_ph",
            help="Acidic (<6.5), neutral (6.5–7.5), alkaline (>7.5).",
        )

        st.space("small")
        st.markdown("**:material/partly_cloudy_day: Climate & moisture**")
        t_col, h_col = st.columns(2)
        with t_col:
            temp_val = st.slider(
                "Temperature (°C)",
                min_value=8.0,
                max_value=44.0,
                step=0.1,
                key="crop_temperature",
            )
        with h_col:
            hum_val = st.slider(
                "Humidity (%)",
                min_value=14.0,
                max_value=100.0,
                step=0.5,
                key="crop_humidity",
            )
        rain_val = st.slider(
            "Rainfall (mm)",
            min_value=20.0,
            max_value=300.0,
            step=1.0,
            key="crop_rainfall",
        )

        current_values = {
            "N": float(n_val),
            "P": float(p_val),
            "K": float(k_val),
            "temperature": float(temp_val),
            "humidity": float(hum_val),
            "ph": float(ph_val),
            "rainfall": float(rain_val),
        }

        btn_col1, btn_col2 = st.columns([1.5, 1])
        with btn_col1:
            predict_clicked = st.button(
                "Predict best crop",
                type="primary",
                icon=":material/psychology:",
                width="stretch",
            )
        with btn_col2:
            save_clicked = st.button(
                "Save to log",
                icon=":material/bookmark_add:",
                width="stretch",
            )

# Run prediction
if live_mode or predict_clicked or st.session_state["crop_last_result"] is None:
    result = predict_crop(current_values)
    st.session_state["crop_last_result"] = result
else:
    result = st.session_state["crop_last_result"]

if save_clicked or (predict_clicked and not live_mode):
    record_crop_prediction(current_values, result)
    st.toast(f"Saved {result['crop'].title()} ({result['confidence']:.1f}%) to prediction log", icon=":material/check_circle:")

best_crop = result["crop"]
confidence = result["confidence"]
profile = CROP_PROFILES.get(
    best_crop,
    {
        "category": "Crop",
        "season": "Seasonal",
        "tip": "Maintain balanced nutrients and monitor soil moisture across growth stages.",
        "water": "Moderate",
    },
)
crop_row_stats = crop_stats.loc[best_crop]

# Compute how many of 7 features fall in the crop's P10-P90 sweet spot
in_sweet_count = sum(
    1
    for feat in CROP_FEATURES
    if float(crop_row_stats[f"{feat}_p10"]) <= current_values[feat] <= float(crop_row_stats[f"{feat}_p90"])
)

with result_col:
    with st.container(border=True):
        top_res_l, top_res_r = st.columns([1.6, 1], vertical_alignment="center")
        with top_res_l:
            st.caption("Recommended crop")
            st.header(f"{best_crop.title()}")
        with top_res_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                st.badge(profile["category"], color="green")
                st.badge(f"{profile['water']} water", color="blue")

        st.progress(
            min(1.0, max(0.0, confidence / 100.0)),
            text=f"Model confidence: **{confidence:.1f}%** · {in_sweet_count}/7 signals inside sweet spot",
        )

        with st.container(horizontal=True):
            st.metric(
                "Target NPK",
                f"{crop_row_stats['N_mean']:.0f}-{crop_row_stats['P_mean']:.0f}-{crop_row_stats['K_mean']:.0f}",
                help="Dataset average N-P-K for this crop.",
                border=True,
            )
            st.metric(
                "Ideal temp",
                f"{crop_row_stats['temperature_mean']:.1f} °C",
                delta=f"{current_values['temperature'] - crop_row_stats['temperature_mean']:+.1f} °C",
                delta_color="off",
                border=True,
            )
            st.metric(
                "Ideal rain",
                f"{crop_row_stats['rainfall_mean']:.0f} mm",
                delta=f"{current_values['rainfall'] - crop_row_stats['rainfall_mean']:+.0f} mm",
                delta_color="off",
                border=True,
            )

        st.info(
            f"**{profile['season']}** — {profile['tip']}",
            icon=":material/tips_and_updates:",
        )

    with st.container(border=True):
        st.subheader("Top 5 candidate crops")
        st.caption("Random Forest class probability distribution for your current profile.")
        st.altair_chart(crop_probability_chart(result["top5"]))

st.space("small")

# --- Deep-dive explorer tabs ---
tab_fit, tab_climate, tab_importance, tab_log = st.tabs(
    [
        ":material/tune: Parameter sweet spot",
        ":material/scatter_plot: Climate map",
        ":material/bar_chart: Feature importance",
        f":material/history: Prediction log ({len(st.session_state['crop_history'])})",
    ],
    on_change="rerun",
)

if tab_fit.open:
    with tab_fit:
        with st.container(border=True):
            st.subheader(f"How your field matches {best_crop.title()}")
            st.caption(
                "Shaded green bars mark the typical 10th–90th percentile range for this crop. "
                "Dots turn amber when a value sits outside that zone."
            )
            st.altair_chart(
                crop_fit_range_chart(current_values, crop_row_stats, crop_df, best_crop)
            )

if tab_climate.open:
    with tab_climate:
        with st.container(border=True):
            st.subheader("Temperature vs rainfall positioning")
            st.caption(
                "Orange diamond shows your field plotted against historical observations for the "
                "recommended crop and a sample of other crops."
            )
            st.altair_chart(
                crop_climate_scatter_chart(
                    crop_df,
                    current_values["temperature"],
                    current_values["rainfall"],
                    best_crop,
                )
            )

if tab_importance.open:
    with tab_importance:
        with st.container(border=True):
            st.subheader("What drives the crop classifier")
            st.caption(
                "Relative importance of each soil and weather feature in the trained Random Forest model."
            )
            st.altair_chart(crop_feature_importance_chart(crop_bundle["feature_importance"]))

if tab_log.open:
    with tab_log:
        with st.container(border=True):
            if not st.session_state["crop_history"]:
                st.caption("No saved predictions yet. Click **Save to log** to compare multiple field profiles.")
            else:
                hist_df = pd.DataFrame(st.session_state["crop_history"])
                st.dataframe(
                    hist_df,
                    column_config={
                        "Confidence": st.column_config.ProgressColumn(
                            "Confidence (%)", min_value=0, max_value=100, format="%.1f%%"
                        ),
                    },
                    hide_index=True,
                )
                with st.container(horizontal=True, horizontal_alignment="right"):
                    st.download_button(
                        "Export CSV",
                        data=hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="crop_predictions.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )
                    if st.button("Clear log", icon=":material/delete_outline:"):
                        st.session_state["crop_history"] = []
                        st.rerun()
