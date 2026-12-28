"""Cached dataset loaders, domain metadata, and preset scenarios."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CROP_DIR = PROJECT_ROOT / "crop"
YIELD_DIR = PROJECT_ROOT / "yield"

CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
CROP_FEATURE_LABELS = {
    "N": "Nitrogen (N)",
    "P": "Phosphorus (P)",
    "K": "Potassium (K)",
    "temperature": "Temperature (°C)",
    "humidity": "Humidity (%)",
    "ph": "Soil pH",
    "rainfall": "Rainfall (mm)",
}

# Verified directly against crop/model.pkl predictions on Crop_recommendation.csv (2196/2200 match)
CROP_CLASS_MAP: dict[int, str] = {
    1: "rice",
    2: "maize",
    3: "chickpea",
    4: "kidneybeans",
    5: "pigeonpeas",
    6: "mothbeans",
    7: "mungbean",
    8: "blackgram",
    9: "lentil",
    10: "pomegranate",
    11: "banana",
    12: "mango",
    13: "grapes",
    14: "watermelon",
    15: "muskmelon",
    16: "apple",
    17: "orange",
    18: "papaya",
    19: "coconut",
    20: "cotton",
    21: "jute",
    22: "coffee",
}

CROP_PROFILES: dict[str, dict[str, str]] = {
    "rice": {
        "category": "Cereal",
        "season": "Kharif / Monsoon",
        "tip": "Thrives in warm, humid climates with abundant standing water and nitrogen-rich clayey loam.",
        "water": "High",
    },
    "maize": {
        "category": "Cereal",
        "season": "Kharif / Rabi",
        "tip": "Prefers well-drained fertile loam with moderate rainfall and steady nitrogen supply at tasseling.",
        "water": "Moderate",
    },
    "chickpea": {
        "category": "Pulse",
        "season": "Rabi / Cool dry",
        "tip": "Fixes atmospheric nitrogen naturally; avoid over-irrigation and waterlogged soils.",
        "water": "Low",
    },
    "kidneybeans": {
        "category": "Pulse",
        "season": "Cool highland",
        "tip": "Grows best in cool, moderately moist conditions with slightly acidic to neutral pH.",
        "water": "Moderate",
    },
    "pigeonpeas": {
        "category": "Pulse",
        "season": "Kharif",
        "tip": "Drought-tolerant deep-rooted legume suited to warm semi-arid fields and light soils.",
        "water": "Low–Moderate",
    },
    "mothbeans": {
        "category": "Pulse",
        "season": "Arid Kharif",
        "tip": "Exceptional heat and drought resilience; ideal for low-rainfall sandy loam regions.",
        "water": "Very low",
    },
    "mungbean": {
        "category": "Pulse",
        "season": "Summer / Kharif",
        "tip": "Short-duration pulse that matures quickly in warm humid air with light drainage.",
        "water": "Low–Moderate",
    },
    "blackgram": {
        "category": "Pulse",
        "season": "Kharif / Rabi",
        "tip": "Performs reliably in warm tropical zones with neutral pH and well-aerated loamy soil.",
        "water": "Moderate",
    },
    "lentil": {
        "category": "Pulse",
        "season": "Rabi / Cool dry",
        "tip": "Low water demand and minimal nitrogen requirement; favors cool dry ripening weather.",
        "water": "Low",
    },
    "pomegranate": {
        "category": "Fruit",
        "season": "Perennial",
        "tip": "Loves warm dry air, neutral soils, and controlled drip irrigation to prevent fruit cracking.",
        "water": "Low–Moderate",
    },
    "banana": {
        "category": "Fruit",
        "season": "Year-round tropical",
        "tip": "Heavy feeder needing generous potassium and nitrogen, high humidity, and consistent moisture.",
        "water": "High",
    },
    "mango": {
        "category": "Fruit",
        "season": "Perennial",
        "tip": "Prefers hot sunny summers, moderate seasonal rainfall, and deep well-drained alluvial soil.",
        "water": "Moderate",
    },
    "grapes": {
        "category": "Fruit",
        "season": "Perennial",
        "tip": "Requires high phosphorus and potassium with cool-to-warm dry fruiting periods.",
        "water": "Low–Moderate",
    },
    "watermelon": {
        "category": "Fruit",
        "season": "Warm summer",
        "tip": "Warm sunny days, sandy loam, and moderate watering yield sweeter melons.",
        "water": "Moderate",
    },
    "muskmelon": {
        "category": "Fruit",
        "season": "Warm summer",
        "tip": "High temperature, ample sunlight, and low rainfall prevent foliar fungal stress.",
        "water": "Low–Moderate",
    },
    "apple": {
        "category": "Fruit",
        "season": "Temperate perennial",
        "tip": "Needs cool temperatures, rich P & K balance, and well-drained slightly acidic loam.",
        "water": "Moderate",
    },
    "orange": {
        "category": "Fruit",
        "season": "Perennial",
        "tip": "Grows best in bright subtropical weather with high humidity and balanced micronutrients.",
        "water": "Moderate",
    },
    "papaya": {
        "category": "Fruit",
        "season": "Year-round tropical",
        "tip": "Fast-growing tropical crop requiring warm humid air, frost-free nights, and good drainage.",
        "water": "High",
    },
    "coconut": {
        "category": "Plantation",
        "season": "Year-round coastal",
        "tip": "Thrives in warm coastal humidity with high rainfall and well-drained sandy soils.",
        "water": "High",
    },
    "cotton": {
        "category": "Cash crop",
        "season": "Kharif",
        "tip": "Demands high nitrogen, warm temperatures, and long sunny stretches during boll opening.",
        "water": "Moderate",
    },
    "jute": {
        "category": "Cash crop",
        "season": "Kharif / Monsoon",
        "tip": "Fiber crop suited to hot, humid river deltas receiving steady monsoon rainfall.",
        "water": "High",
    },
    "coffee": {
        "category": "Plantation",
        "season": "Perennial highland",
        "tip": "Shade-loving plantation crop thriving in mild temperatures, rich nitrogen, and high rainfall.",
        "water": "High",
    },
}

CROP_PRESETS: dict[str, dict[str, float]] = {
    "Monsoon paddy": {
        "N": 86,
        "P": 48,
        "K": 40,
        "temperature": 23.6,
        "humidity": 82.3,
        "ph": 6.4,
        "rainfall": 236.0,
    },
    "Cool orchard": {
        "N": 22,
        "P": 134,
        "K": 200,
        "temperature": 22.6,
        "humidity": 92.0,
        "ph": 5.9,
        "rainfall": 112.0,
    },
    "Arid legume": {
        "N": 40,
        "P": 68,
        "K": 80,
        "temperature": 18.9,
        "humidity": 17.0,
        "ph": 7.3,
        "rainfall": 80.0,
    },
    "Coastal tropical": {
        "N": 22,
        "P": 17,
        "K": 31,
        "temperature": 27.4,
        "humidity": 94.8,
        "ph": 6.0,
        "rainfall": 175.0,
    },
    "Highland coffee": {
        "N": 102,
        "P": 29,
        "K": 30,
        "temperature": 25.5,
        "humidity": 58.9,
        "ph": 6.8,
        "rainfall": 158.0,
    },
}

YIELD_FEATURES = [
    "Soil_Quality",
    "Seed_Variety",
    "Fertilizer_Amount_kg_per_hectare",
    "Sunny_Days",
    "Rainfall_mm",
    "Irrigation_Schedule",
]
YIELD_TARGET = "Yield_kg_per_hectare"

YIELD_FEATURE_LABELS = {
    "Soil_Quality": "Soil quality",
    "Seed_Variety": "Seed variety",
    "Fertilizer_Amount_kg_per_hectare": "Fertilizer (kg/ha)",
    "Sunny_Days": "Sunny days",
    "Rainfall_mm": "Rainfall (mm)",
    "Irrigation_Schedule": "Irrigation events",
}

YIELD_PRESETS: dict[str, dict[str, float | int]] = {
    "High-input hybrid": {
        "Soil_Quality": 88.0,
        "Seed_Variety": 1,
        "Fertilizer_Amount_kg_per_hectare": 230.0,
        "Sunny_Days": 108.0,
        "Rainfall_mm": 430.0,
        "Irrigation_Schedule": 7,
    },
    "Balanced farm": {
        "Soil_Quality": 75.0,
        "Seed_Variety": 1,
        "Fertilizer_Amount_kg_per_hectare": 175.0,
        "Sunny_Days": 100.0,
        "Rainfall_mm": 500.0,
        "Irrigation_Schedule": 5,
    },
    "Low-input dry": {
        "Soil_Quality": 58.0,
        "Seed_Variety": 0,
        "Fertilizer_Amount_kg_per_hectare": 85.0,
        "Sunny_Days": 96.0,
        "Rainfall_mm": 560.0,
        "Irrigation_Schedule": 2,
    },
    "Heavy-rain stress": {
        "Soil_Quality": 72.0,
        "Seed_Variety": 1,
        "Fertilizer_Amount_kg_per_hectare": 150.0,
        "Sunny_Days": 82.0,
        "Rainfall_mm": 740.0,
        "Irrigation_Schedule": 3,
    },
}


@st.cache_data(ttl="1h", max_entries=4)
def load_crop_data() -> pd.DataFrame:
    """Load the crop recommendation dataset."""
    return pd.read_csv(CROP_DIR / "Crop_recommendation.csv")


@st.cache_data(ttl="1h", max_entries=4)
def load_yield_data() -> pd.DataFrame:
    """Load the agricultural yield dataset."""
    df = pd.read_csv(YIELD_DIR / "agricultural_yield_train.csv")
    df.columns = [col.strip() for col in df.columns]
    return df


@st.cache_data(ttl="1h", max_entries=4)
def get_crop_summary_stats() -> pd.DataFrame:
    """Return per-crop mean, p10, and p90 values for parameter matching."""
    df = load_crop_data()
    stats_rows = []
    for crop, group in df.groupby("label"):
        row: dict[str, object] = {"label": crop}
        for feat in CROP_FEATURES:
            row[f"{feat}_mean"] = float(group[feat].mean())
            row[f"{feat}_p10"] = float(group[feat].quantile(0.10))
            row[f"{feat}_p90"] = float(group[feat].quantile(0.90))
        stats_rows.append(row)
    return pd.DataFrame(stats_rows).set_index("label")
