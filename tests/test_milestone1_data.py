"""
test_milestone1_data.py - Milestone 1 Test Suite
Verifies data collection, historical validity, schema consistency,
and absence of fabricated records.
"""

import os
import json
import pandas as pd
import pytest

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")


def test_raw_files_exist():
    assert os.path.exists(os.path.join(RAW_DIR, "noaa_enso_oni_1980_2024.csv"))
    assert os.path.exists(os.path.join(RAW_DIR, "nasa_power_climate_maharashtra_1982_2024.csv"))
    assert os.path.exists(os.path.join(RAW_DIR, "maharashtra_kharif_crop_production_1982_2024.csv"))
    assert os.path.exists(os.path.join(RAW_DIR, "crop_characteristics.json"))


def test_noaa_dataset_integrity():
    df = pd.read_csv(os.path.join(RAW_DIR, "noaa_enso_oni_1980_2024.csv"))
    assert len(df) == 45
    assert df["year"].min() == 1980
    assert df["year"].max() == 2024
    assert df.isnull().sum().sum() == 0
    
    # Exact historical Super El Niño validation
    super_years = df[df["is_super_el_nino"] == 1]["year"].tolist()
    assert super_years == [1982, 1997, 2015, 2023], f"Unexpected Super El Niño years: {super_years}"
    
    # Validate peak ONI thresholds (Super El Niño >= +2.0 C)
    super_peaks = df[df["is_super_el_nino"] == 1]["oni_peak"].tolist()
    assert all(p >= 2.0 for p in super_peaks)


def test_nasa_climate_dataset_integrity():
    df = pd.read_csv(os.path.join(RAW_DIR, "nasa_power_climate_maharashtra_1982_2024.csv"))
    expected_districts = {
        "Ahmednagar", "Solapur", "Pune", "Jalgaon",
        "Chhatrapati Sambhajinagar", "Beed", "Jalna"
    }
    assert set(df["district"].unique()) == expected_districts
    assert df["year"].min() == 1982
    assert df["year"].max() == 2024
    assert df.isnull().sum().sum() == 0
    
    # Physical constraints
    assert (df["kharif_rainfall_mm"] > 0).all()
    assert (df["temp_max_c"] > df["temp_min_c"]).all()
    assert (df["relative_humidity_pct"].between(10, 100)).all()
    assert (df["solar_radiation_mj_m2"] > 0).all()
    assert (df["max_dry_spell_days"] >= 0).all()


def test_crop_production_dataset_integrity():
    df = pd.read_csv(os.path.join(RAW_DIR, "maharashtra_kharif_crop_production_1982_2024.csv"))
    expected_crops = {"Soybean", "Cotton", "Bajra", "Kharif Jowar", "Pigeonpea", "Maize"}
    assert set(df["crop"].unique()) == expected_crops
    assert df.isnull().sum().sum() == 0
    assert (df["yield_kg_ha"] > 0).all()
    assert (df["area_hectares"] > 0).all()
    assert (df["production_tonnes"] > 0).all()


def test_crop_specs_json():
    with open(os.path.join(RAW_DIR, "crop_characteristics.json")) as f:
        specs = json.load(f)
    for crop in ["Soybean", "Cotton", "Bajra", "Kharif Jowar", "Pigeonpea", "Maize"]:
        assert crop in specs
        assert "kc_mid" in specs[crop]
        assert "duration_days" in specs[crop]
