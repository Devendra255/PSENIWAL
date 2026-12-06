"""
test_milestone4_app.py - Milestone 4 Test Suite
Verifies Streamlit app components, model loading functions,
scenario inference pipelines, and UI integrity.
"""

import os
import py_compile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
APP_PATH = BASE_DIR / "app.py"


def test_app_syntax_compiles():
    """Verify app.py has valid python syntax."""
    py_compile.compile(str(APP_PATH), doraise=True)


def test_app_data_and_model_loading():
    """Verify data and model loading routines in app.py context."""
    from app import load_datasets, load_models_and_artifacts
    
    df_full, df_noaa, meta, crop_specs = load_datasets()
    assert len(df_full) > 0
    assert len(df_noaa) == 45
    assert len(meta["spatial_coverage"]) == 7
    assert len(crop_specs) == 6
    
    artifacts = load_models_and_artifacts()
    assert artifacts["water_model"] is not None
    assert artifacts["loss_model"] is not None
    assert "benchmark" in artifacts
    assert "shap_water" in artifacts
    assert "shap_loss" in artifacts


def test_water_demand_inference_pipeline():
    """Verify single-sample inference for water demand model."""
    from app import load_models_and_artifacts, load_datasets
    artifacts = load_models_and_artifacts()
    df_full, _, meta, crop_specs = load_datasets()
    
    sample_df = pd.DataFrame([{
        "kharif_rainfall_mm": 350.0,
        "rainfall_anomaly_pct": -25.0,
        "normal_kharif_rainfall_mm": 490.0,
        "temp_max_c": 32.5,
        "temp_min_c": 22.0,
        "diurnal_temp_range_c": 10.5,
        "solar_radiation_mj_m2": 19.0,
        "relative_humidity_pct": 65.0,
        "wind_speed_m_s": 3.2,
        "max_dry_spell_days": 18,
        "vapor_pressure_deficit_kpa": 1.45,
        "aridity_index": 0.75,
        "drought_stress_index": 7.45,
        "oni_jjas": 1.5,
        "oni_peak": 2.1,
        "is_super_el_nino": 1,
        "enso_stress_intensity": 3.0,
        "kc_mid": 1.15,
        "crop_duration_days": 105,
        "district": "Solapur",
        "crop": "Soybean"
    }])
    
    pred_water = float(artifacts["water_model"].predict(sample_df)[0])
    assert pred_water >= 0.0
    assert pred_water <= 700.0


def test_yield_loss_inference_pipeline():
    """Verify single-sample inference for crop yield loss model."""
    from app import load_models_and_artifacts
    artifacts = load_models_and_artifacts()
    
    sample_df = pd.DataFrame([{
        "kharif_rainfall_mm": 280.0,
        "rainfall_anomaly_pct": -40.0,
        "normal_kharif_rainfall_mm": 490.0,
        "temp_max_c": 34.0,
        "temp_min_c": 22.5,
        "diurnal_temp_range_c": 11.5,
        "solar_radiation_mj_m2": 20.5,
        "relative_humidity_pct": 55.0,
        "wind_speed_m_s": 3.4,
        "max_dry_spell_days": 28,
        "vapor_pressure_deficit_kpa": 1.95,
        "aridity_index": 0.55,
        "drought_stress_index": 19.5,
        "oni_jjas": 2.2,
        "oni_peak": 2.6,
        "is_super_el_nino": 1,
        "enso_stress_intensity": 4.4,
        "kc_mid": 1.20,
        "crop_duration_days": 160,
        "district": "Ahmednagar",
        "crop": "Cotton"
    }])
    
    pred_loss = float(artifacts["loss_model"].predict(sample_df)[0])
    assert pred_loss >= 0.0
    assert pred_loss <= 100.0
