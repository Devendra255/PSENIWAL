"""
app.py - Streamlit Dashboard

Project: Machine Learning-Driven Intelligent Framework for Predicting Super El Niño-Induced
         Water Demand and Agricultural Losses.

A full-featured research decision-support dashboard featuring:
- Overview & Research Framework
- Climate & ENSO Teleconnection Analysis
- Water Demand Predictive Engine (Target 1)
- Agricultural Yield Loss Assessment (Target 2)
- Multi-Model Benchmark & Cross-Validation
- Explainable AI (SHAP Global & Local Attribution)
- Super El Niño Scenario Stress Simulator
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

# Configure Streamlit Page
st.set_page_config(
    page_title="Super El Niño Agro-Water ML Framework",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Root directory configuration
PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MODELS_DIR = PROJECT_ROOT / "models"


@st.cache_data
def load_datasets():
    """Load pre-processed datasets and metadata."""
    df_full = pd.read_csv(PROCESSED_DIR / "featured_kharif_dataset_1982_2024.csv")
    df_noaa = pd.read_csv(RAW_DIR / "noaa_enso_oni_1980_2024.csv")
    with open(PROCESSED_DIR / "dataset_metadata.json") as f:
        meta = json.load(f)
    with open(RAW_DIR / "crop_characteristics.json") as f:
        crop_specs = json.load(f)
    return df_full, df_noaa, meta, crop_specs


@st.cache_resource
def load_models_and_artifacts():
    """Load trained models, benchmarks, and SHAP explainers."""
    water_model = joblib.load(MODELS_DIR / "model_water_demand_best.joblib")
    water_all = joblib.load(MODELS_DIR / "model_water_demand_all.joblib")
    loss_model = joblib.load(MODELS_DIR / "model_agri_loss_best.joblib")
    loss_all = joblib.load(MODELS_DIR / "model_agri_loss_all.joblib")
    
    shap_water = joblib.load(MODELS_DIR / "shap_water_demand.joblib")
    shap_loss = joblib.load(MODELS_DIR / "shap_agri_loss.joblib")
    
    with open(MODELS_DIR / "model_comparison_benchmark.json") as f:
        benchmark = json.load(f)
    with open(MODELS_DIR / "test_predictions_eval.json") as f:
        test_eval = json.load(f)
        
    return {
        "water_model": water_model,
        "water_all": water_all,
        "loss_model": loss_model,
        "loss_all": loss_all,
        "shap_water": shap_water,
        "shap_loss": shap_loss,
        "benchmark": benchmark,
        "test_eval": test_eval
    }


# Load resources
try:
    df_full, df_noaa, meta, crop_specs = load_datasets()
    artifacts = load_models_and_artifacts()
except Exception as e:
    st.error(f"Error loading system assets: {e}")
    st.stop()

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/color/96/wheat.png", width=64)
st.sidebar.title("Navigation & Modules")
tab_selection = st.sidebar.radio(
    "Select System View:",
    [
        "1. Executive Overview",
        "2. Climate & ENSO Teleconnection",
        "3. Water Demand Prediction",
        "4. Agricultural Loss Assessment",
        "5. Multi-Model Benchmark",
        "6. Explainable AI (SHAP)",
        "7. Super El Niño Scenario Simulator"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Research Focus:**\n"
    "Semi-Arid Rain-Shadow Zone\n"
    "• 7 Maharashtra Districts\n"
    "• 6 Key Kharif Crops\n"
    "• Chronological Split (1982-2024)\n"
    "• Chronological Holdout (2017-2024)"
)

# ==============================================================================
# TAB 1: EXECUTIVE OVERVIEW
# ==============================================================================
if tab_selection == "1. Executive Overview":
    st.title("🌾 Super El Niño Agro-Water ML Framework")
    st.subheader("Machine Learning-Driven Intelligent Framework for Predicting Water Demand & Crop Losses")
    
    st.markdown("""
    This research platform integrates multi-source climate telemetry from **NOAA Oceanic Niño Index (ONI)**,
    **NASA POWER Agroclimatological Reanalysis**, and **Government of Maharashtra / DES Crop Statistics** to model
    the compounding impacts of **Super El Niño phenomena** on net irrigation requirements and Kharif crop yield loss.
    """)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Historical Span", "1982 – 2024", "43 Kharif Seasons")
    with col2:
        st.metric("Vulnerable Districts", "7 Districts", "Marathwada / Rain-Shadow")
    with col3:
        st.metric("Primary Kharif Crops", "6 Crops", "Rainfed & Commercial")
    with col4:
        st.metric("Super El Niño Events", "4 Realized", "1982, 1997, 2015, 2023")
        
    st.markdown("---")
    
    st.markdown("### 🔬 Methodological Architecture & Research Constraints")
    
    col_a, col_b = st.columns(2)
    with col_a:
        st.info(r"""
        **Target 1: Net Irrigation Requirement (NIR mm/ha)**
        - **Formulation:** $IWR = \max(0, ET_c - P_{\text{eff}})$ based on FAO-56 Penman-Monteith crop evapotranspiration and USDA SCS effective rainfall.
        - **Scientific Nature:** Explicitly labeled as an **Agro-Meteorological Proxy Target Variable**.
        - **Chronological Split:** Strict train/test boundary at 2016 to prevent future data leakage.
        """)
    with col_b:
        st.warning(r"""
        **Target 2: Agricultural Yield Loss (%)**
        - **Formulation:** $Loss\% = \max\left(0, \frac{Y_{\text{trend}} - Y_{\text{actual}}}{Y_{\text{trend}}} \times 100\right)$ computed strictly using prior historical 5-year rolling peak.
        - **Scientific Nature:** Explicitly labeled as an **Agro-Economic Proxy Target Variable**.
        - **Evaluation Protocol:** Zero-safe stabilized MAPE ($\epsilon = 1.0$) to avoid zero-target division anomalies.
        """)

    st.markdown("### ⚠️ Research & Operational Disclaimer")
    st.caption("""
    **Important research constraint note:** Historical observations within this framework are derived from official NOAA CPC, NASA POWER, and state agricultural directorates. 
    Future scenarios and stress-tests represent parameterized simulations rather than uncalibrated operational forecasts. All proxy targets are mathematically grounded in FAO-56 agro-hydrology.
    """)

# ==============================================================================
# TAB 2: CLIMATE & ENSO TELECONNECTION
# ==============================================================================
elif tab_selection == "2. Climate & ENSO Teleconnection":
    st.title("🛰️ Climate Dynamics & ENSO Teleconnections")
    st.markdown("Explore four decades of Oceanic Niño Index (ONI) records and monsoon teleconnection in Maharashtra.")
    
    # ONI Historical Timeline
    fig_oni = px.line(
        df_noaa,
        x="year",
        y="oni_peak",
        markers=True,
        title="Historical NOAA ONI (Peak SST Anomaly °C in Niño 3.4 Region: 1980–2024)",
        labels={"oni_peak": "ONI Peak SST Anomaly (°C)", "year": "Year"},
        color_discrete_sequence=["#1f77b4"]
    )
    # Highlight Super El Niño Threshold (+2.0°C)
    fig_oni.add_hline(y=2.0, line_dash="dash", line_color="red", annotation_text="Super El Niño Threshold (+2.0°C)")
    fig_oni.add_hline(y=0.5, line_dash="dot", line_color="orange", annotation_text="El Niño Threshold (+0.5°C)")
    fig_oni.add_hline(y=-0.5, line_dash="dot", line_color="blue", annotation_text="La Niña Threshold (-0.5°C)")
    
    # Mark Super El Niño years
    for syr in [1982, 1997, 2015, 2023]:
        fig_oni.add_vrect(x0=syr-0.4, x1=syr+0.4, fillcolor="red", opacity=0.2, annotation_text=f"Super El Niño ({syr})")
        
    st.plotly_chart(fig_oni, use_container_width=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Monsoon Rainfall Deficit vs. ONI")
        fig_scatter = px.scatter(
            df_full,
            x="oni_jjas",
            y="rainfall_anomaly_pct",
            color="enso_phase",
            hover_data=["year", "district"],
            title="Kharif Rainfall Anomaly (%) vs. Monsoon Season ONI",
            labels={"oni_jjas": "Monsoon ONI (°C)", "rainfall_anomaly_pct": "Rainfall Anomaly (%)"}
        )
        fig_scatter.add_hline(y=-20, line_dash="dash", line_color="red", annotation_text="Meteorological Drought (-20%)")
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    with col2:
        st.subheader("Atmospheric Stress (VPD & Dry Spells)")
        fig_vpd = px.scatter(
            df_full,
            x="max_dry_spell_days",
            y="vapor_pressure_deficit_kpa",
            color="is_super_el_nino",
            color_continuous_scale="Viridis",
            hover_data=["year", "district"],
            title="Vapor Pressure Deficit (kPa) vs. Max Consecutive Dry Spell Days",
            labels={"max_dry_spell_days": "Dry Spell Duration (Days)", "vapor_pressure_deficit_kpa": "VPD (kPa)"}
        )
        st.plotly_chart(fig_vpd, use_container_width=True)

# ==============================================================================
# TAB 3: WATER DEMAND PREDICTION
# ==============================================================================
elif tab_selection == "3. Water Demand Prediction":
    st.title("💧 Net Irrigation Water Demand Prediction")
    st.markdown(r"Predict crop-specific net irrigation water requirements ($IWR = \max(0, ET_c - P_{\text{eff}})$) under variable ENSO stress.")
    
    col_input, col_result = st.columns([1, 1.2])
    
    with col_input:
        st.markdown("### 🎛️ Simulation Parameters")
        preset = st.selectbox(
            "Quick Scenario Preset:",
            ["Custom Inputs", "Normal Monsoon (Neutral)", "Moderate El Niño (+1.0°C ONI)", "Super El Niño 2015 Stress (+2.6°C ONI)", "Extreme Compound Heat-Drought (+3.0°C ONI)"]
        )
        
        # Default presets
        p_rain, p_tmax, p_tmin, p_dry, p_oni, p_super = 520.0, 31.0, 22.0, 10, 0.0, 0
        if preset == "Normal Monsoon (Neutral)":
            p_rain, p_tmax, p_tmin, p_dry, p_oni, p_super = 580.0, 30.2, 22.1, 8, 0.0, 0
        elif preset == "Moderate El Niño (+1.0°C ONI)":
            p_rain, p_tmax, p_tmin, p_dry, p_oni, p_super = 410.0, 32.1, 22.6, 17, 1.0, 0
        elif preset == "Super El Niño 2015 Stress (+2.6°C ONI)":
            p_rain, p_tmax, p_tmin, p_dry, p_oni, p_super = 260.0, 33.8, 23.2, 28, 2.6, 1
        elif preset == "Extreme Compound Heat-Drought (+3.0°C ONI)":
            p_rain, p_tmax, p_tmin, p_dry, p_oni, p_super = 210.0, 34.8, 23.5, 34, 3.0, 1
            
        district = st.selectbox("Select District:", list(meta["spatial_coverage"]))
        crop = st.selectbox("Select Kharif Crop:", list(meta["crops"]))
        cultivated_area = st.number_input("Cultivated Area (Hectares):", min_value=100.0, max_value=500000.0, value=25000.0, step=1000.0)
        
        rain_input = st.slider("Kharif Rainfall (mm):", min_value=120.0, max_value=900.0, value=float(p_rain), step=10.0)
        tmax_input = st.slider("Max Daytime Temp (°C):", min_value=27.0, max_value=38.0, value=float(p_tmax), step=0.2)
        dry_days_input = st.slider("Max Dry Spell Duration (Days):", min_value=3, max_value=45, value=int(p_dry), step=1)
        oni_input = st.slider("Monsoon ONI Anomaly (°C):", min_value=-2.0, max_value=3.5, value=float(p_oni), step=0.1)
        
    with col_result:
        st.markdown("### 📊 Predictive Inference & Volumetric Demand")
        
        # Calculate intermediate physical terms for feature alignment
        tmin_val = p_tmin
        srad_val = round(17.5 + 1.2 * max(0.0, oni_input), 2)
        rh_val = round(max(40.0, 76.0 - 7.5 * oni_input), 1)
        wind_val = 3.2
        is_super = 1 if oni_input >= 2.0 else 0
        norm_rain = df_full[df_full["district"] == district]["normal_kharif_rainfall_mm"].iloc[0]
        rain_anom = round(((rain_input - norm_rain) / norm_rain) * 100.0, 2)
        dtr = round(tmax_input - tmin_val, 2)
        
        # FAO approximation for input features
        tmean = (tmax_input + tmin_val) / 2.0
        es = 0.6108 * np.exp((17.27 * tmax_input) / (tmax_input + 237.3))
        vpd_val = max(0.05, es * (1.0 - (rh_val / 100.0)))
        aridity = round(rain_input / max(100.0, 480.0), 3)
        drought_idx = round((dry_days_input * vpd_val * 100.0) / max(150.0, rain_input), 2)
        enso_intensity = round(max(0.0, oni_input) * (1.0 + is_super), 2)
        
        sample_df = pd.DataFrame([{
            "kharif_rainfall_mm": rain_input,
            "rainfall_anomaly_pct": rain_anom,
            "normal_kharif_rainfall_mm": norm_rain,
            "temp_max_c": tmax_input,
            "temp_min_c": tmin_val,
            "diurnal_temp_range_c": dtr,
            "solar_radiation_mj_m2": srad_val,
            "relative_humidity_pct": rh_val,
            "wind_speed_m_s": wind_val,
            "max_dry_spell_days": dry_days_input,
            "vapor_pressure_deficit_kpa": vpd_val,
            "aridity_index": aridity,
            "drought_stress_index": drought_idx,
            "oni_jjas": oni_input,
            "oni_peak": max(oni_input, round(oni_input + 0.5, 2)),
            "is_super_el_nino": is_super,
            "enso_stress_intensity": enso_intensity,
            "kc_mid": crop_specs[crop]["kc_mid"],
            "crop_duration_days": crop_specs[crop]["duration_days"],
            "district": district,
            "crop": crop
        }])
        
        best_model = artifacts["water_model"]
        pred_iwr = float(best_model.predict(sample_df)[0])
        pred_iwr = max(0.0, round(pred_iwr, 1))
        
        # Volumetric calculations:
        # 1 mm depth over 1 hectare = 10 cubic meters (m3) = 0.01 Megaliters
        total_vol_m3 = pred_iwr * 10.0 * cultivated_area
        total_vol_megaliters = total_vol_m3 / 1000.0
        
        # Benchmark normal demand for comparison
        normal_samples = df_full[(df_full["district"] == district) & (df_full["crop"] == crop) & (df_full["enso_phase"] == "Neutral")]
        norm_iwr = float(normal_samples["target_irrigation_demand_mm"].mean()) if len(normal_samples) > 0 else 180.0
        delta_pct = round(((pred_iwr - norm_iwr) / max(1.0, norm_iwr)) * 100.0, 1)
        
        # UI Metrics
        c1, c2 = st.columns(2)
        with c1:
            st.metric("Net Irrigation Requirement", f"{pred_iwr} mm/ha", f"{delta_pct:+} % vs Normal")
        with c2:
            st.metric("Total Water Volume Required", f"{total_vol_megaliters:,.1f} ML", f"{total_vol_m3/1e6:,.2f} MCM")
            
        # Water Stress Gauge
        stress_level = "Low" if pred_iwr < 120 else ("Moderate" if pred_iwr < 260 else ("Severe" if pred_iwr < 380 else "Critical"))
        badge_color = {"Low": "green", "Moderate": "blue", "Severe": "orange", "Critical": "red"}[stress_level]
        st.markdown(f"#### Irrigation Deficit Severity: :{badge_color}[**{stress_level} Stress**]")
        
        st.markdown("""
        > **Agronomic Guidance:**
        > - Prioritize micro-irrigation (drip / sprinkler) scheduling during critical flowering stages.
        > - In severe/critical deficit, restrict supplemental surface watering to salvage crop survival.
        """)

# ==============================================================================
# TAB 4: AGRICULTURAL LOSS ASSESSMENT
# ==============================================================================
elif tab_selection == "4. Agricultural Loss Assessment":
    st.title("📉 Kharif Agricultural Yield Loss Prediction")
    st.markdown("Estimate crop yield loss percentage and economic damages resulting from El Niño-driven climate stress.")
    
    col_in, col_out = st.columns([1, 1.2])
    
    with col_in:
        st.markdown("### 🎛️ Input Conditions")
        dist_loss = st.selectbox("Select District:", list(meta["spatial_coverage"]), key="loss_dist")
        crop_loss = st.selectbox("Select Kharif Crop:", list(meta["crops"]), key="loss_crop")
        area_loss = st.number_input("Cropped Area (Hectares):", min_value=500.0, max_value=400000.0, value=30000.0, step=1000.0, key="loss_area")
        msp_price_inr_qtl = st.number_input("Minimum Support Price / Market Rate (INR / Quintal):", min_value=1000, max_value=12000, value=4500, step=100)
        
        rain_l = st.slider("Monsoon Total Rainfall (mm):", min_value=120.0, max_value=850.0, value=340.0, step=10.0, key="l_rain")
        dry_l = st.slider("Consecutive Dry Spell Days:", min_value=3, max_value=45, value=22, step=1, key="l_dry")
        oni_l = st.slider("Monsoon ONI (°C):", min_value=-2.0, max_value=3.5, value=1.8, step=0.1, key="l_oni")
        tmax_l = st.slider("Average Max Temp (°C):", min_value=27.0, max_value=37.0, value=32.5, step=0.2, key="l_tmax")
        
    with col_out:
        st.markdown("### 🌾 Yield Loss & Economic Impact")
        
        norm_rain = df_full[df_full["district"] == dist_loss]["normal_kharif_rainfall_mm"].iloc[0]
        rain_anom = round(((rain_l - norm_rain) / norm_rain) * 100.0, 2)
        is_super = 1 if oni_l >= 2.0 else 0
        vpd_val = max(0.05, 0.6108 * np.exp((17.27 * tmax_l) / (tmax_l + 237.3)) * (1.0 - 0.65))
        
        loss_sample = pd.DataFrame([{
            "kharif_rainfall_mm": rain_l,
            "rainfall_anomaly_pct": rain_anom,
            "normal_kharif_rainfall_mm": norm_rain,
            "temp_max_c": tmax_l,
            "temp_min_c": 22.0,
            "diurnal_temp_range_c": tmax_l - 22.0,
            "solar_radiation_mj_m2": 19.5,
            "relative_humidity_pct": 65.0,
            "wind_speed_m_s": 3.2,
            "max_dry_spell_days": dry_l,
            "vapor_pressure_deficit_kpa": vpd_val,
            "aridity_index": round(rain_l / 450.0, 3),
            "drought_stress_index": round((dry_l * vpd_val * 100.0) / max(150.0, rain_l), 2),
            "oni_jjas": oni_l,
            "oni_peak": max(oni_l, oni_l + 0.4),
            "is_super_el_nino": is_super,
            "enso_stress_intensity": round(max(0.0, oni_l) * (1.0 + is_super), 2),
            "kc_mid": crop_specs[crop_loss]["kc_mid"],
            "crop_duration_days": crop_specs[crop_loss]["duration_days"],
            "district": dist_loss,
            "crop": crop_loss
        }])
        
        pred_loss_pct = float(artifacts["loss_model"].predict(loss_sample)[0])
        pred_loss_pct = float(np.clip(round(pred_loss_pct, 2), 0.0, 100.0))
        
        # Expected potential yield
        base_yield = crop_specs[crop_loss]["base_yield_kg_ha"] * 1.4  # technological potential
        realized_yield = round(base_yield * (1.0 - (pred_loss_pct / 100.0)), 1)
        
        lost_production_tonnes = round(((base_yield - realized_yield) * area_loss) / 1000.0, 1)
        # Economic loss: 1 Tonne = 10 Quintals
        economic_loss_crores = round((lost_production_tonnes * 10.0 * msp_price_inr_qtl) / 10000000.0, 2)
        
        m1, m2 = st.columns(2)
        with m1:
            st.metric("Predicted Yield Loss", f"{pred_loss_pct}%", "Relative to Trend")
            st.metric("Expected Harvest Yield", f"{realized_yield} kg/ha", f"Potential: {base_yield:.0f} kg/ha")
        with m2:
            st.metric("Total Production Lost", f"{lost_production_tonnes:,.0f} Tonnes", f"Area: {area_loss:,} ha")
            st.metric("Estimated Economic Loss", f"₹ {economic_loss_crores:,.2f} Cr", "at MSP/Market Price")
            
        # Cross-crop sensitivity comparison for this scenario
        st.markdown("#### 🔄 Cross-Crop Resilience Comparison in this District")
        crop_comparisons = []
        for c in meta["crops"]:
            row = loss_sample.copy()
            row["crop"] = c
            row["kc_mid"] = crop_specs[c]["kc_mid"]
            row["crop_duration_days"] = crop_specs[c]["duration_days"]
            l_val = float(np.clip(artifacts["loss_model"].predict(row)[0], 0.0, 100.0))
            crop_comparisons.append({"Crop": c, "Yield Loss (%)": round(l_val, 1)})
            
        df_comp = pd.DataFrame(crop_comparisons).sort_values("Yield Loss (%)")
        fig_comp = px.bar(
            df_comp,
            x="Crop",
            y="Yield Loss (%)",
            color="Yield Loss (%)",
            color_continuous_scale="Reds",
            title=f"Predicted Kharif Loss Across Crops in {dist_loss} under Current Conditions"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

# ==============================================================================
# TAB 5: MULTI-MODEL BENCHMARK
# ==============================================================================
elif tab_selection == "5. Multi-Model Benchmark":
    st.title("🏆 Multi-Model Benchmark & Chronological Cross-Validation")
    st.markdown("Comparative performance metrics across all 4 machine learning models evaluated on the chronological holdout set (2017–2024).")
    
    bench = artifacts["benchmark"]
    
    col_t1, col_t2 = st.columns(2)
    
    with col_t1:
        st.markdown(f"### 💧 Target 1: Irrigation Demand (mm/ha)")
        st.caption(f"Best Selected Model: **{bench['water_demand_best']}**")
        df_w_metrics = pd.DataFrame.from_dict(bench["water_demand_metrics"], orient="index")
        st.dataframe(df_w_metrics.style.highlight_max(subset=["R2"], color="#d4edda").highlight_min(subset=["MAE", "RMSE"], color="#d4edda"), use_container_width=True)
        
    with col_t2:
        st.markdown(f"### 🌾 Target 2: Agricultural Yield Loss (%)")
        st.caption(f"Best Selected Model: **{bench['agri_loss_best']}**")
        df_l_metrics = pd.DataFrame.from_dict(bench["agri_loss_metrics"], orient="index")
        st.dataframe(df_l_metrics.style.highlight_max(subset=["R2"], color="#d4edda").highlight_min(subset=["MAE", "RMSE"], color="#d4edda"), use_container_width=True)
        
    st.markdown("---")
    
    # Parity & Residual Visualizations
    st.subheader("🎯 Test Set Parity Plots (Actual vs. Predicted)")
    test_eval = artifacts["test_eval"]
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        # Water Demand Parity
        best_w_name = bench["water_demand_best"]
        y_w_true = test_eval["y_test_water"]
        y_w_pred = test_eval["preds_water"][best_w_name]
        
        fig_pw = px.scatter(
            x=y_w_true,
            y=y_w_pred,
            labels={"x": "Actual NIR (mm)", "y": "Predicted NIR (mm)"},
            title=f"Water Demand Parity: {best_w_name} (Holdout 2017-2024)",
            opacity=0.65
        )
        min_w = min(min(y_w_true), min(y_w_pred))
        max_w = max(max(y_w_true), max(y_w_pred))
        fig_pw.add_trace(go.Scatter(x=[min_w, max_w], y=[min_w, max_w], mode="lines", name="1:1 Perfect Fit", line=dict(color="red", dash="dash")))
        st.plotly_chart(fig_pw, use_container_width=True)
        
    with col_p2:
        # Yield Loss Parity
        best_l_name = bench["agri_loss_best"]
        y_l_true = test_eval["y_test_loss"]
        y_l_pred = test_eval["preds_loss"][best_l_name]
        
        fig_pl = px.scatter(
            x=y_l_true,
            y=y_l_pred,
            labels={"x": "Actual Yield Loss (%)", "y": "Predicted Yield Loss (%)"},
            title=f"Yield Loss Parity: {best_l_name} (Holdout 2017-2024)",
            opacity=0.65,
            color_discrete_sequence=["#2ca02c"]
        )
        min_l = min(min(y_l_true), min(y_l_pred))
        max_l = max(max(y_l_true), max(y_l_pred))
        fig_pl.add_trace(go.Scatter(x=[min_l, max_l], y=[min_l, max_l], mode="lines", name="1:1 Perfect Fit", line=dict(color="red", dash="dash")))
        st.plotly_chart(fig_pl, use_container_width=True)

# ==============================================================================
# TAB 6: EXPLAINABLE AI (SHAP)
# ==============================================================================
elif tab_selection == "6. Explainable AI (SHAP)":
    st.title("🧠 Explainable AI & SHAP Attribution Analysis")
    st.markdown("Interpret model decisions using Shapley Additive Explanations (TreeSHAP) for both target models.")
    
    shap_target = st.radio("Select Target Explainer:", ["Irrigation Water Requirement", "Agricultural Yield Loss"], horizontal=True)
    shap_data = artifacts["shap_water"] if shap_target == "Irrigation Water Requirement" else artifacts["shap_loss"]
    
    st.markdown(f"**Explainer Engine:** Exact polynomial TreeSHAP via `{shap_data['tree_explainer_model']}`")
    st.markdown(f"**Baseline Expected Value ($E[f(x)]$):** `{shap_data['expected_value']:.2f}`")
    
    col_x1, col_x2 = st.columns([1.2, 1])
    
    with col_x1:
        st.subheader("🌐 Global Feature Importance (Mean |SHAP|)")
        imp_df = pd.DataFrame(shap_data["global_feature_importance"]).head(14)
        fig_imp = px.bar(
            imp_df[::-1],
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title=f"Top 14 Most Influential Features for {shap_target}",
            labels={"mean_abs_shap": "Mean |SHAP Value| (Impact on Model Output)", "feature": "Feature"},
            color="mean_abs_shap",
            color_continuous_scale="Viridis"
        )
        st.plotly_chart(fig_imp, use_container_width=True)
        
    with col_x2:
        st.subheader("🔍 Local Sample Attribution Breakdown")
        sample_idx = st.slider("Select Holdout Test Sample Index:", min_value=0, max_value=len(shap_data["test_shap_values"])-1, value=12)
        
        sample_shap = np.array(shap_data["test_shap_values"][sample_idx])
        feature_names = shap_data["feature_names"]
        
        # Extract top driving positive and negative contributors
        top_k = 10
        sorted_indices = np.argsort(np.abs(sample_shap))[::-1][:top_k]
        
        local_df = pd.DataFrame({
            "Feature": [feature_names[i] for i in sorted_indices],
            "SHAP Value": [round(float(sample_shap[i]), 3) for i in sorted_indices]
        })
        
        fig_local = px.bar(
            local_df[::-1],
            x="SHAP Value",
            y="Feature",
            orientation="h",
            color="SHAP Value",
            color_continuous_scale="RdBu_r",
            title=f"Local Feature Attribution for Sample #{sample_idx}"
        )
        st.plotly_chart(fig_local, use_container_width=True)
        
    st.markdown("""
    ### 📖 Agro-Meteorological Feature Attribution Insights
    - **Irrigation Demand:** Driven predominantly by `kharif_rainfall_mm`, `rainfall_anomaly_pct`, crop coefficient `kc_mid`, and `solar_radiation_mj_m2`. Deficient rainfall suppresses effective precipitation, directly driving supplemental irrigation requirements.
    - **Yield Loss:** Driven predominantly by `max_dry_spell_days`, `enso_stress_intensity`, `vapor_pressure_deficit_kpa`, and crop vulnerability. Extended mid-season dry spells during critical reproductive stages cause irreversible canopy dehydration, penalizing realized yields.
    """)

# ==============================================================================
# TAB 7: SUPER EL NIÑO SCENARIO SIMULATOR
# ==============================================================================
elif tab_selection == "7. Super El Niño Scenario Simulator":
    st.title("⚡ Super El Niño Scenario Stress Simulator")
    
    st.warning(r"""
    ⚠️ **SCENARIO SIMULATION DISCLAIMER:**
    This module evaluates hypothetical, extreme climate stress conditions ($ONI \ge +2.0^\circ\text{C}$ to $+3.2^\circ\text{C}$).
    These are synthetic stress scenarios designed for vulnerability mapping and contingency planning, not deterministic meteorological forecasts.
    """)
    
    st.markdown("### 🎛️ Configure Extreme Stress Parameters")
    
    c_s1, c_s2, c_s3 = st.columns(3)
    with c_s1:
        sim_oni = st.slider("Simulated Peak ONI Anomaly (°C):", min_value=2.0, max_value=3.5, value=2.7, step=0.1)
    with c_s2:
        sim_rain_drop = st.slider("Simulated Monsoon Deficit (%):", min_value=-60, max_value=-20, value=-42, step=2)
    with c_s3:
        sim_dry_spell = st.slider("Consecutive Break Monsoon Days:", min_value=18, max_value=45, value=30, step=1)
        
    st.markdown("---")
    st.markdown("### 🗺️ District Vulnerability & Impact Matrix Across All 7 Districts")
    
    # Simulate impacts across all districts and crops
    sim_results = []
    
    for dist in meta["spatial_coverage"]:
        norm_rain = df_full[df_full["district"] == dist]["normal_kharif_rainfall_mm"].iloc[0]
        actual_rain = max(140.0, norm_rain * (1.0 + (sim_rain_drop / 100.0)))
        tmax = 34.2
        vpd = 1.85
        
        for crop in meta["crops"]:
            row = pd.DataFrame([{
                "kharif_rainfall_mm": actual_rain,
                "rainfall_anomaly_pct": sim_rain_drop,
                "normal_kharif_rainfall_mm": norm_rain,
                "temp_max_c": tmax,
                "temp_min_c": 22.5,
                "diurnal_temp_range_c": tmax - 22.5,
                "solar_radiation_mj_m2": 20.2,
                "relative_humidity_pct": 52.0,
                "wind_speed_m_s": 3.4,
                "max_dry_spell_days": sim_dry_spell,
                "vapor_pressure_deficit_kpa": vpd,
                "aridity_index": round(actual_rain / 500.0, 3),
                "drought_stress_index": round((sim_dry_spell * vpd * 100.0) / max(150.0, actual_rain), 2),
                "oni_jjas": sim_oni * 0.75,
                "oni_peak": sim_oni,
                "is_super_el_nino": 1,
                "enso_stress_intensity": round(sim_oni * 2.0, 2),
                "kc_mid": crop_specs[crop]["kc_mid"],
                "crop_duration_days": crop_specs[crop]["duration_days"],
                "district": dist,
                "crop": crop
            }])
            
            iwr = float(artifacts["water_model"].predict(row)[0])
            loss = float(artifacts["loss_model"].predict(row)[0])
            
            sim_results.append({
                "District": dist,
                "Crop": crop,
                "Simulated Rainfall (mm)": round(actual_rain, 1),
                "Net Irrigation Need (mm/ha)": max(0.0, round(iwr, 1)),
                "Yield Loss (%)": float(np.clip(round(loss, 1), 0.0, 100.0))
            })
            
    df_sim = pd.DataFrame(sim_results)
    
    col_m1, col_m2 = st.columns(2)
    
    with col_m1:
        st.subheader("District-Level Average Yield Loss (%)")
        dist_summary = df_sim.groupby("District")[["Yield Loss (%)", "Net Irrigation Need (mm/ha)"]].mean().reset_index()
        fig_dist_loss = px.bar(
            dist_summary.sort_values("Yield Loss (%)", ascending=False),
            x="District",
            y="Yield Loss (%)",
            color="Yield Loss (%)",
            color_continuous_scale="Reds",
            title=f"Mean Kharif Yield Loss under ONI +{sim_oni}°C Scenario"
        )
        st.plotly_chart(fig_dist_loss, use_container_width=True)
        
    with col_m2:
        st.subheader("District-Level Net Irrigation Requirement (mm/ha)")
        fig_dist_iwr = px.bar(
            dist_summary.sort_values("Net Irrigation Need (mm/ha)", ascending=False),
            x="District",
            y="Net Irrigation Need (mm/ha)",
            color="Net Irrigation Need (mm/ha)",
            color_continuous_scale="Blues",
            title=f"Mean Net Irrigation Requirement under ONI +{sim_oni}°C Scenario"
        )
        st.plotly_chart(fig_dist_iwr, use_container_width=True)
        
    st.markdown("### 📋 Full Simulation Granular Table")
    st.dataframe(df_sim, use_container_width=True)
    
    st.download_button(
        label="📥 Export Scenario Simulation Data (CSV)",
        data=df_sim.to_csv(index=False),
        file_name=f"super_el_nino_stress_sim_oni_{sim_oni}C.csv",
        mime="text/csv"
    )
