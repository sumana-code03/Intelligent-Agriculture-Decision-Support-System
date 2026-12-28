"""Yield prediction studio — forecasts harvest output across 3 regression models."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from utils.charts import (
    yield_actual_vs_pred_chart,
    yield_contributions_chart,
    yield_importance_comparison_chart,
    yield_model_comparison_chart,
    yield_sensitivity_chart,
)
from utils.data import (
    YIELD_FEATURE_LABELS,
    YIELD_FEATURES,
    YIELD_PRESETS,
    load_yield_data,
)
from utils.models import (
    build_sensitivity_curve,
    compute_yield_contributions,
    load_yield_bundle,
    predict_yield_all,
)

# --- Initialize page-specific state ---
DEFAULT_YIELD = YIELD_PRESETS["Balanced farm"]
st.session_state.setdefault("yield_Soil_Quality", float(DEFAULT_YIELD["Soil_Quality"]))
st.session_state.setdefault("yield_Seed_Variety", "Improved (1)" if DEFAULT_YIELD["Seed_Variety"] == 1 else "Standard (0)")
st.session_state.setdefault(
    "yield_Fertilizer_Amount_kg_per_hectare",
    float(DEFAULT_YIELD["Fertilizer_Amount_kg_per_hectare"]),
)
st.session_state.setdefault("yield_Sunny_Days", float(DEFAULT_YIELD["Sunny_Days"]))
st.session_state.setdefault("yield_Rainfall_mm", float(DEFAULT_YIELD["Rainfall_mm"]))
st.session_state.setdefault("yield_Irrigation_Schedule", int(DEFAULT_YIELD["Irrigation_Schedule"]))
st.session_state.setdefault("yield_area_ha", 10.0)
st.session_state.setdefault("yield_model_choice", "Linear Regression")
st.session_state.setdefault("yield_history", [])
st.session_state.setdefault("yield_last_preds", None)


def apply_yield_preset() -> None:
    chosen = st.session_state.get("yield_preset_pill")
    if chosen and chosen in YIELD_PRESETS:
        preset = YIELD_PRESETS[chosen]
        st.session_state["yield_Soil_Quality"] = float(preset["Soil_Quality"])
        st.session_state["yield_Seed_Variety"] = "Improved (1)" if preset["Seed_Variety"] == 1 else "Standard (0)"
        st.session_state["yield_Fertilizer_Amount_kg_per_hectare"] = float(
            preset["Fertilizer_Amount_kg_per_hectare"]
        )
        st.session_state["yield_Sunny_Days"] = float(preset["Sunny_Days"])
        st.session_state["yield_Rainfall_mm"] = float(preset["Rainfall_mm"])
        st.session_state["yield_Irrigation_Schedule"] = int(preset["Irrigation_Schedule"])


def load_random_yield_sample() -> None:
    df = load_yield_data()
    sample = df.sample(n=1).iloc[0]
    st.session_state["yield_Soil_Quality"] = float(round(float(sample["Soil_Quality"]), 1))
    st.session_state["yield_Seed_Variety"] = "Improved (1)" if int(sample["Seed_Variety"]) == 1 else "Standard (0)"
    st.session_state["yield_Fertilizer_Amount_kg_per_hectare"] = float(
        round(float(sample["Fertilizer_Amount_kg_per_hectare"]), 1)
    )
    st.session_state["yield_Sunny_Days"] = float(round(float(sample["Sunny_Days"]), 1))
    st.session_state["yield_Rainfall_mm"] = float(round(float(sample["Rainfall_mm"]), 1))
    st.session_state["yield_Irrigation_Schedule"] = int(sample["Irrigation_Schedule"])
    st.session_state["yield_preset_pill"] = None
    st.toast(
        f"Loaded field record (actual yield: {sample['Yield_kg_per_hectare']:.0f} kg/ha)",
        icon=":material/shuffle:",
    )


def save_yield_scenario(
    values: dict[str, float | int],
    preds: dict[str, float],
    selected_model: str,
    area_ha: float,
) -> None:
    chosen_yield = preds[selected_model]
    st.session_state["yield_history"].insert(
        0,
        {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "Model": selected_model,
            "Yield (kg/ha)": round(chosen_yield, 1),
            "Total (tonnes)": round(chosen_yield * area_ha / 1000.0, 2),
            "Seed": "Improved" if values["Seed_Variety"] == 1 else "Standard",
            "Soil": values["Soil_Quality"],
            "Fertilizer": values["Fertilizer_Amount_kg_per_hectare"],
            "Sunny days": values["Sunny_Days"],
            "Rainfall (mm)": values["Rainfall_mm"],
            "Irrigation": values["Irrigation_Schedule"],
        },
    )
    st.session_state["yield_history"] = st.session_state["yield_history"][:25]


# --- Header renders immediately ---
header_l, header_r = st.columns([2.2, 1], vertical_alignment="bottom")
with header_l:
    st.title(":material/agriculture: Yield prediction")
    st.caption(
        "Forecast expected crop yield (kg/ha) and total farm harvest using Linear Regression, XGBoost, "
        "and Random Forest models trained on 16,000 field records."
    )
with header_r:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge("16,000 records", icon=":material/dataset:", color="green")
        st.badge("Best R²: 0.9388", icon=":material/trending_up:", color="blue")

# --- Quick scenario presets ---
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption("Quick scenarios:")
    st.pills(
        "Yield scenarios",
        options=list(YIELD_PRESETS.keys()),
        selection_mode="single",
        key="yield_preset_pill",
        on_change=apply_yield_preset,
        label_visibility="collapsed",
    )
    st.button(
        "Random record",
        icon=":material/shuffle:",
        on_click=load_random_yield_sample,
        width="content",
    )

st.space("small")

# --- Reserve main columns so controls render instantly ---
input_col, result_col = st.columns([1.02, 1.18], gap="large")

with input_col:
    with st.container(border=True):
        top_l, top_r = st.columns([1.4, 1], vertical_alignment="center")
        with top_l:
            st.subheader("Field parameters")
        with top_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                live_mode = st.toggle("Live forecast", value=True, key="yield_live_mode")

        seed_choice = st.segmented_control(
            "Seed variety",
            options=["Standard (0)", "Improved (1)"],
            key="yield_Seed_Variety",
        )
        seed_int = 1 if (seed_choice or "Improved (1)").startswith("Improved") else 0

        soil_val = st.slider(
            "Soil quality index",
            min_value=50.0,
            max_value=100.0,
            step=0.5,
            key="yield_Soil_Quality",
        )
        fert_val = st.slider(
            "Fertilizer amount (kg/ha)",
            min_value=50.0,
            max_value=300.0,
            step=1.0,
            key="yield_Fertilizer_Amount_kg_per_hectare",
        )

        w1, w2 = st.columns(2)
        with w1:
            sunny_val = st.slider(
                "Sunny days",
                min_value=50.0,
                max_value=145.0,
                step=1.0,
                key="yield_Sunny_Days",
            )
        with w2:
            rain_val = st.slider(
                "Rainfall (mm)",
                min_value=110.0,
                max_value=875.0,
                step=5.0,
                key="yield_Rainfall_mm",
            )

        i_col, a_col = st.columns([1.3, 1])
        with i_col:
            irr_val = st.slider(
                "Irrigation schedule (events)",
                min_value=0,
                max_value=15,
                step=1,
                key="yield_Irrigation_Schedule",
            )
        with a_col:
            area_ha = st.number_input(
                "Farm area (ha)",
                min_value=0.5,
                max_value=1000.0,
                step=0.5,
                key="yield_area_ha",
            )

        selected_model = st.segmented_control(
            "Primary model",
            options=["Linear Regression", "XGBoost", "Random Forest"],
            key="yield_model_choice",
        ) or "Linear Regression"

        current_values: dict[str, float | int] = {
            "Soil_Quality": float(soil_val),
            "Seed_Variety": int(seed_int),
            "Fertilizer_Amount_kg_per_hectare": float(fert_val),
            "Sunny_Days": float(sunny_val),
            "Rainfall_mm": float(rain_val),
            "Irrigation_Schedule": int(irr_val),
        }

        btn1, btn2 = st.columns([1.5, 1])
        with btn1:
            predict_clicked = st.button(
                "Predict yield",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            )
        with btn2:
            save_clicked = st.button(
                "Save scenario",
                icon=":material/bookmark_add:",
                width="stretch",
            )

# Load bundle in reserved skeleton slot on cold start
result_slot = result_col.container()
with result_slot.skeleton(height=420):
    bundle = load_yield_bundle()

if live_mode or predict_clicked or st.session_state["yield_last_preds"] is None:
    preds = predict_yield_all(current_values)
    st.session_state["yield_last_preds"] = preds
else:
    preds = st.session_state["yield_last_preds"]

if save_clicked or (predict_clicked and not live_mode):
    save_yield_scenario(current_values, preds, selected_model, float(area_ha))
    st.toast(
        f"Saved {selected_model} forecast ({preds[selected_model]:.0f} kg/ha)",
        icon=":material/check_circle:",
    )

selected_yield = preds[selected_model]
mean_yield = bundle["dataset_mean_yield"]
yield_delta = selected_yield - mean_yield
percentile = float(
    np.searchsorted(bundle["dataset_yield_values"], selected_yield, side="right")
    / len(bundle["dataset_yield_values"])
    * 100.0
)
rmse_map = dict(zip(bundle["metrics_df"]["Model"], bundle["metrics_df"]["RMSE (kg/ha)"]))
selected_rmse = float(rmse_map[selected_model])
total_tonnes = max(0.0, selected_yield) * float(area_ha) / 1000.0

with result_slot:
    with st.container(border=True):
        h_l, h_r = st.columns([1.5, 1], vertical_alignment="center")
        with h_l:
            st.caption(f"Forecast using {selected_model}")
            st.header(f"{selected_yield:,.1f} kg/ha")
        with h_r:
            with st.container(horizontal=True, horizontal_alignment="right"):
                if selected_model == "Linear Regression":
                    st.badge("Best model", icon=":material/star:", color="green")
                pct_color = "green" if percentile >= 65 else ("orange" if percentile >= 35 else "red")
                st.badge(f"{percentile:.0f}th percentile", color=pct_color)

        with st.container(horizontal=True):
            st.metric(
                "Vs dataset avg",
                f"{mean_yield:,.0f} kg/ha",
                delta=f"{yield_delta:+,.1f} kg/ha",
                border=True,
            )
            st.metric(
                f"Est. harvest ({area_ha:g} ha)",
                f"{total_tonnes:,.2f} t",
                help="Projected total yield across the specified farm area.",
                border=True,
            )
            st.metric(
                "Typical error (±RMSE)",
                f"±{selected_rmse:.1f} kg/ha",
                help="Test-set RMSE measured on 3,200 held-out field records.",
                border=True,
            )

        st.progress(
            min(1.0, max(0.0, percentile / 100.0)),
            text=f"Higher than **{percentile:.0f}%** of historical field outcomes",
        )

    chart_l, chart_r = st.columns(2)
    with chart_l:
        with st.container(border=True, height="stretch"):
            st.markdown("**All 3 models compared**")
            st.caption("Dashed orange line = dataset average.")
            st.altair_chart(
                yield_model_comparison_chart(preds, selected_model, mean_yield)
            )
    with chart_r:
        with st.container(border=True, height="stretch"):
            st.markdown("**Driver breakdown (kg/ha)**")
            st.caption("Linear effect relative to an average field.")
            contrib_df = compute_yield_contributions(current_values)
            st.altair_chart(yield_contributions_chart(contrib_df))

st.space("small")

# --- Interactive Lab & Diagnostics tabs ---
tab_sens, tab_bench, tab_imp, tab_log = st.tabs(
    [
        ":material/show_chart: What-if sensitivity",
        ":material/leaderboard: Model benchmarks",
        ":material/bar_chart: Feature importance",
        f":material/history: Scenario log ({len(st.session_state['yield_history'])})",
    ],
    on_change="rerun",
)

if tab_sens.open:
    with tab_sens:
        with st.container(border=True):
            s_top_l, s_top_r = st.columns([1.4, 1], vertical_alignment="center")
            with s_top_l:
                st.subheader("What-if response curve")
                st.caption("Hold all other inputs fixed and compare Improved vs Standard seeds.")
            with s_top_r:
                sweep_feat = st.selectbox(
                    "Parameter to sweep",
                    options=[f for f in YIELD_FEATURES if f != "Seed_Variety"],
                    format_func=lambda f: YIELD_FEATURE_LABELS[f],
                    key="yield_sweep_feat",
                )
            curve_df = build_sensitivity_curve(current_values, sweep_feat, selected_model)
            st.altair_chart(
                yield_sensitivity_chart(
                    curve_df,
                    sweep_feat,
                    float(current_values[sweep_feat]),
                    selected_yield,
                    seed_int,
                )
            )

if tab_bench.open:
    with tab_bench:
        with st.container(border=True):
            st.subheader("Evaluation metrics (80/20 split + 5-fold CV)")
            st.caption(
                "Linear Regression leads because the underlying yield relationship is smooth and additive, "
                "avoiding tree overfitting to Gaussian noise."
            )
            st.dataframe(
                bundle["metrics_df"],
                column_config={
                    "Test R²": st.column_config.ProgressColumn(
                        "Test R²", min_value=0.85, max_value=1.0, format="%.4f"
                    ),
                    "Adj. R²": st.column_config.NumberColumn(format="%.4f"),
                    "CV R²": st.column_config.NumberColumn(format="%.4f"),
                    "Train R²": st.column_config.NumberColumn(format="%.4f"),
                    "R² Gap": st.column_config.NumberColumn(format="%+.4f"),
                    "RMSE (kg/ha)": st.column_config.NumberColumn(format="%.2f"),
                    "MAE (kg/ha)": st.column_config.NumberColumn(format="%.2f"),
                    "MAPE (%)": st.column_config.NumberColumn(format="%.2f%%"),
                    "Train time (s)": st.column_config.NumberColumn(format="%.3f"),
                },
                hide_index=True,
            )

            st.space("small")
            diag_model = st.segmented_control(
                "Actual vs predicted view",
                options=["Linear Regression", "XGBoost", "Random Forest"],
                default=selected_model,
                key="yield_diag_model",
            ) or selected_model
            st.altair_chart(yield_actual_vs_pred_chart(bundle["diag_df"], diag_model))

if tab_imp.open:
    with tab_imp:
        with st.container(border=True):
            st.subheader("Normalized feature importance across algorithms")
            st.caption(
                "Compares |standardized coefficients| (Linear Regression), gain (XGBoost), and impurity "
                "(Random Forest), each normalized to sum to 100%."
            )
            st.altair_chart(yield_importance_comparison_chart(bundle["importance_df"]))

if tab_log.open:
    with tab_log:
        with st.container(border=True):
            if not st.session_state["yield_history"]:
                st.caption("No scenarios saved yet. Click **Save scenario** to compare runs side by side.")
            else:
                hist_df = pd.DataFrame(st.session_state["yield_history"])
                st.dataframe(hist_df, hide_index=True)
                with st.container(horizontal=True, horizontal_alignment="right"):
                    st.download_button(
                        "Export CSV",
                        data=hist_df.to_csv(index=False).encode("utf-8"),
                        file_name="yield_scenarios.csv",
                        mime="text/csv",
                        icon=":material/download:",
                    )
                    if st.button("Clear log", icon=":material/delete_outline:", key="yield_clear_log"):
                        st.session_state["yield_history"] = []
                        st.rerun()
