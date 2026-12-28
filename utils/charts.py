"""Reusable, theme-adaptive Altair charts for AgroPulse."""

from __future__ import annotations

import altair as alt
import pandas as pd

from utils.data import CROP_FEATURES, CROP_FEATURE_LABELS, YIELD_FEATURE_LABELS


def _palette() -> dict[str, str]:
    """Return colors calibrated for the active light or dark theme."""
    is_dark = False
    try:
        is_dark = st_theme_is_dark()
    except Exception:
        is_dark = False

    if is_dark:
        return {
            "primary": "#4CC38A",
            "secondary": "#EA9357",
            "teal": "#5DB3C2",
            "gold": "#E6B85C",
            "red": "#E27666",
            "muted": "#6D8074",
            "track": "#293B31",
            "text": "#EBF2ED",
            "subtext": "#A6B5AC",
            "grid": "#24322A",
        }
    return {
        "primary": "#1B6B4A",
        "secondary": "#C86D2D",
        "teal": "#2E7D8C",
        "gold": "#C7922B",
        "red": "#B84A39",
        "muted": "#9AA39B",
        "track": "#DDD6C4",
        "text": "#1B241E",
        "subtext": "#5D665F",
        "grid": "#E4DECE",
    }


def st_theme_is_dark() -> bool:
    import streamlit as st

    return st.context.theme.type == "dark"


def _style_chart(chart: alt.Chart, pal: dict[str, str]) -> alt.Chart:
    return (
        chart.configure_view(strokeWidth=0)
        .configure_axis(
            labelColor=pal["subtext"],
            titleColor=pal["text"],
            gridColor=pal["grid"],
            domainColor=pal["grid"],
            tickColor=pal["grid"],
            labelFontSize=12,
            titleFontSize=12,
            titleFontWeight=500,
        )
        .configure_legend(
            labelColor=pal["text"],
            titleColor=pal["subtext"],
            orient="bottom",
            direction="horizontal",
        )
        .properties(background="transparent")
    )


def crop_probability_chart(top5_df: pd.DataFrame) -> alt.Chart:
    pal = _palette()
    df = top5_df.copy()
    df["Label"] = df["crop"].str.replace("_", " ").str.title()
    df["Rank"] = ["Top match" if i == 0 else "Runner-up" for i in range(len(df))]

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=24)
        .encode(
            x=alt.X(
                "probability:Q",
                title="Confidence (%)",
                scale=alt.Scale(domain=[0, max(100.0, float(df["probability"].max()) + 5)]),
            ),
            y=alt.Y("Label:N", sort="-x", title=None),
            color=alt.Color(
                "Rank:N",
                scale=alt.Scale(
                    domain=["Top match", "Runner-up"],
                    range=[pal["primary"], pal["muted"]],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Label:N", title="Crop"),
                alt.Tooltip("probability:Q", title="Confidence", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(align="left", dx=6, fontSize=12, fontWeight=600, color=pal["text"])
        .encode(
            x="probability:Q",
            y=alt.Y("Label:N", sort="-x"),
            text=alt.Text("probability:Q", format=".1f"),
        )
    )
    return _style_chart((bars + labels).properties(height=205), pal)


def crop_fit_range_chart(
    values: dict[str, float],
    crop_stats_row: pd.Series,
    full_df: pd.DataFrame,
    crop_name: str,
) -> alt.Chart:
    """Normalized range plot: shows where the user's input sits inside the crop's P10-P90 sweet spot."""
    pal = _palette()
    rows = []
    for feat in CROP_FEATURES:
        g_min = float(full_df[feat].min())
        g_max = float(full_df[feat].max())
        span = max(g_max - g_min, 1e-6)
        p10 = float(crop_stats_row[f"{feat}_p10"])
        p90 = float(crop_stats_row[f"{feat}_p90"])
        mean = float(crop_stats_row[f"{feat}_mean"])
        user_v = float(values[feat])

        in_range = p10 <= user_v <= p90
        rows.append(
            {
                "Parameter": CROP_FEATURE_LABELS[feat],
                "LowPct": (p10 - g_min) / span * 100.0,
                "HighPct": (p90 - g_min) / span * 100.0,
                "MeanPct": (mean - g_min) / span * 100.0,
                "UserPct": min(100.0, max(0.0, (user_v - g_min) / span * 100.0)),
                "Status": "In sweet spot" if in_range else "Outside P10–P90",
                "UserVal": f"{user_v:.1f}",
                "IdealRange": f"{p10:.1f} – {p90:.1f}",
                "CropAvg": f"{mean:.1f}",
            }
        )
    df = pd.DataFrame(rows)
    order = df["Parameter"].tolist()

    bg_track = (
        alt.Chart(df)
        .mark_bar(height=8, cornerRadius=4, color=pal["track"])
        .encode(
            x=alt.X("zero:Q", scale=alt.Scale(domain=[0, 100]), title="Relative position across dataset range (%)"),
            x2="hundred:Q",
            y=alt.Y("Parameter:N", sort=order, title=None),
        )
        .transform_calculate(zero="0", hundred="100")
    )
    sweet_band = (
        alt.Chart(df)
        .mark_bar(height=12, cornerRadius=6, color=pal["primary"], opacity=0.45)
        .encode(
            x="LowPct:Q",
            x2="HighPct:Q",
            y=alt.Y("Parameter:N", sort=order),
            tooltip=[
                alt.Tooltip("Parameter:N", title="Parameter"),
                alt.Tooltip("IdealRange:N", title=f"{crop_name.title()} P10–P90"),
                alt.Tooltip("CropAvg:N", title=f"{crop_name.title()} avg"),
            ],
        )
    )
    user_dot = (
        alt.Chart(df)
        .mark_point(size=160, filled=True, stroke="white", strokeWidth=1.5)
        .encode(
            x="UserPct:Q",
            y=alt.Y("Parameter:N", sort=order),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(
                    domain=["In sweet spot", "Outside P10–P90"],
                    range=[pal["primary"], pal["secondary"]],
                ),
                title="Your input",
            ),
            tooltip=[
                alt.Tooltip("Parameter:N", title="Parameter"),
                alt.Tooltip("UserVal:N", title="Your value"),
                alt.Tooltip("IdealRange:N", title=f"{crop_name.title()} P10–P90"),
                alt.Tooltip("Status:N", title="Fit"),
            ],
        )
    )
    return _style_chart((bg_track + sweet_band + user_dot).properties(height=280), pal)


def crop_feature_importance_chart(imp_df: pd.DataFrame) -> alt.Chart:
    pal = _palette()
    df = imp_df.copy()
    df["Label"] = df["feature"].map(CROP_FEATURE_LABELS)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, height=22, color=pal["teal"])
        .encode(
            x=alt.X("importance:Q", title="Random Forest importance (%)"),
            y=alt.Y("Label:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("Label:N", title="Feature"),
                alt.Tooltip("importance:Q", title="Importance (%)", format=".1f"),
            ],
        )
    )
    text = (
        alt.Chart(df)
        .mark_text(align="left", dx=5, fontSize=11, fontWeight=600, color=pal["text"])
        .encode(
            x="importance:Q",
            y=alt.Y("Label:N", sort="-x"),
            text=alt.Text("importance:Q", format=".1f"),
        )
    )
    return _style_chart((bars + text).properties(height=265), pal)


def crop_climate_scatter_chart(
    full_df: pd.DataFrame,
    user_temp: float,
    user_rain: float,
    predicted_crop: str,
) -> alt.Chart:
    pal = _palette()
    df = full_df.copy()
    df["Group"] = df["label"].apply(
        lambda c: f"{predicted_crop.title()} (recommended)" if c == predicted_crop else "Other crops"
    )
    others = df[df["Group"] == "Other crops"].sample(n=min(600, len(df)), random_state=42)
    matched = df[df["Group"] != "Other crops"]
    plot_df = pd.concat([others, matched], ignore_index=True)

    user_df = pd.DataFrame(
        [
            {
                "temperature": user_temp,
                "rainfall": user_rain,
                "Label": "Your field",
            }
        ]
    )

    bg_pts = (
        alt.Chart(plot_df)
        .mark_circle(size=42, opacity=0.58)
        .encode(
            x=alt.X("temperature:Q", title="Temperature (°C)"),
            y=alt.Y("rainfall:Q", title="Rainfall (mm)"),
            color=alt.Color(
                "Group:N",
                scale=alt.Scale(
                    domain=[f"{predicted_crop.title()} (recommended)", "Other crops"],
                    range=[pal["primary"], pal["muted"]],
                ),
                title="Crop group",
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Crop"),
                alt.Tooltip("temperature:Q", title="Temp (°C)", format=".1f"),
                alt.Tooltip("rainfall:Q", title="Rainfall (mm)", format=".1f"),
                alt.Tooltip("humidity:Q", title="Humidity (%)", format=".1f"),
            ],
        )
    )
    user_pt = (
        alt.Chart(user_df)
        .mark_point(
            shape="diamond",
            size=280,
            filled=True,
            color=pal["secondary"],
            stroke="white",
            strokeWidth=2,
        )
        .encode(
            x="temperature:Q",
            y="rainfall:Q",
            tooltip=[
                alt.Tooltip("Label:N", title="Point"),
                alt.Tooltip("temperature:Q", title="Temp (°C)", format=".1f"),
                alt.Tooltip("rainfall:Q", title="Rainfall (mm)", format=".1f"),
            ],
        )
    )
    return _style_chart((bg_pts + user_pt).properties(height=300), pal)


def yield_model_comparison_chart(
    preds: dict[str, float],
    selected_model: str,
    dataset_mean: float,
) -> alt.Chart:
    pal = _palette()
    df = pd.DataFrame(
        [
            {
                "Model": m,
                "Yield": v,
                "State": "Selected" if m == selected_model else "Comparison",
            }
            for m, v in preds.items()
        ]
    )
    max_y = max(float(df["Yield"].max()), dataset_mean) * 1.16

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=8, cornerRadiusTopRight=8, width=56)
        .encode(
            x=alt.X("Model:N", title=None, sort=["Linear Regression", "XGBoost", "Random Forest"]),
            y=alt.Y("Yield:Q", title="Predicted yield (kg/ha)", scale=alt.Scale(domain=[0, max_y])),
            color=alt.Color(
                "State:N",
                scale=alt.Scale(domain=["Selected", "Comparison"], range=[pal["primary"], pal["teal"]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Yield:Q", title="Predicted (kg/ha)", format=".1f"),
            ],
        )
    )
    labels = (
        alt.Chart(df)
        .mark_text(dy=-10, fontSize=12, fontWeight=600, color=pal["text"])
        .encode(
            x=alt.X("Model:N", sort=["Linear Regression", "XGBoost", "Random Forest"]),
            y="Yield:Q",
            text=alt.Text("Yield:Q", format=".0f"),
        )
    )
    mean_rule = (
        alt.Chart(pd.DataFrame({"y": [dataset_mean], "label": [f"Avg {dataset_mean:.0f} kg/ha"]}))
        .mark_rule(color=pal["secondary"], strokeDash=[5, 4], strokeWidth=2)
        .encode(y="y:Q")
    )
    return _style_chart((bars + labels + mean_rule).properties(height=230), pal)


def yield_contributions_chart(contrib_df: pd.DataFrame) -> alt.Chart:
    pal = _palette()
    df = contrib_df.copy()
    df["Label"] = df["Feature"].map(YIELD_FEATURE_LABELS)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadius=4, height=20)
        .encode(
            x=alt.X("Contribution:Q", title="Effect vs average field (kg/ha)"),
            y=alt.Y("Label:N", sort="-x", title=None),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=["Positive", "Negative"], range=[pal["primary"], pal["secondary"]]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Label:N", title="Factor"),
                alt.Tooltip("Contribution:Q", title="Effect (kg/ha)", format="+.1f"),
            ],
        )
    )
    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=pal["subtext"], strokeWidth=1.2).encode(x="x:Q")
    return _style_chart((bars + zero_line).properties(height=230), pal)


def yield_sensitivity_chart(
    curve_df: pd.DataFrame,
    sweep_feature: str,
    current_x: float,
    current_y: float,
    current_seed: int,
) -> alt.Chart:
    pal = _palette()
    x_title = YIELD_FEATURE_LABELS[sweep_feature]

    lines = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=2.6)
        .encode(
            x=alt.X("FeatureValue:Q", title=x_title),
            y=alt.Y("PredictedYield:Q", title="Predicted yield (kg/ha)"),
            color=alt.Color(
                "Seed:N",
                scale=alt.Scale(
                    domain=["Improved seed", "Standard seed"],
                    range=[pal["primary"], pal["teal"]],
                ),
                title="Seed variety",
            ),
            tooltip=[
                alt.Tooltip("Seed:N", title="Seed"),
                alt.Tooltip("FeatureValue:Q", title=x_title, format=".1f"),
                alt.Tooltip("PredictedYield:Q", title="Yield (kg/ha)", format=".1f"),
            ],
        )
    )
    pin_df = pd.DataFrame(
        [
            {
                "FeatureValue": current_x,
                "PredictedYield": current_y,
                "Info": "Current scenario",
                "SeedLabel": "Improved seed" if current_seed == 1 else "Standard seed",
            }
        ]
    )
    pin = (
        alt.Chart(pin_df)
        .mark_point(size=220, filled=True, color=pal["secondary"], stroke="white", strokeWidth=2)
        .encode(
            x="FeatureValue:Q",
            y="PredictedYield:Q",
            tooltip=[
                alt.Tooltip("Info:N", title="Point"),
                alt.Tooltip("SeedLabel:N", title="Seed"),
                alt.Tooltip("FeatureValue:Q", title=x_title, format=".1f"),
                alt.Tooltip("PredictedYield:Q", title="Yield (kg/ha)", format=".1f"),
            ],
        )
    )
    return _style_chart((lines + pin).properties(height=300), pal)


def yield_actual_vs_pred_chart(diag_df: pd.DataFrame, model_filter: str) -> alt.Chart:
    pal = _palette()
    sub = diag_df[diag_df["Model"] == model_filter]
    lo = float(min(sub["Actual"].min(), sub["Predicted"].min())) - 25
    hi = float(max(sub["Actual"].max(), sub["Predicted"].max())) + 25

    pts = (
        alt.Chart(sub)
        .mark_circle(size=32, opacity=0.45, color=pal["primary"])
        .encode(
            x=alt.X("Actual:Q", title="Actual yield (kg/ha)", scale=alt.Scale(domain=[lo, hi])),
            y=alt.Y("Predicted:Q", title="Predicted yield (kg/ha)", scale=alt.Scale(domain=[lo, hi])),
            tooltip=[
                alt.Tooltip("Actual:Q", title="Actual (kg/ha)", format=".1f"),
                alt.Tooltip("Predicted:Q", title="Predicted (kg/ha)", format=".1f"),
            ],
        )
    )
    ideal = (
        alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]}))
        .mark_line(color=pal["secondary"], strokeDash=[5, 4], strokeWidth=2)
        .encode(x="x:Q", y="y:Q")
    )
    return _style_chart((pts + ideal).properties(height=280), pal)


def yield_importance_comparison_chart(imp_df: pd.DataFrame) -> alt.Chart:
    pal = _palette()
    df = imp_df.copy()
    df["Label"] = df["Feature"].map(YIELD_FEATURE_LABELS)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Importance:Q", title="Normalized importance (%)"),
            y=alt.Y("Label:N", title=None, sort="-x"),
            yOffset="Model:N",
            color=alt.Color(
                "Model:N",
                scale=alt.Scale(
                    domain=["Linear Regression", "XGBoost", "Random Forest"],
                    range=[pal["primary"], pal["secondary"], pal["teal"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("Label:N", title="Feature"),
                alt.Tooltip("Model:N", title="Model"),
                alt.Tooltip("Importance:Q", title="Importance (%)", format=".1f"),
            ],
        )
    )
    return _style_chart(bars.properties(height=280), pal)
