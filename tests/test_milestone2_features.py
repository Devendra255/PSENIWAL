"""
test_milestone2_features.py - Milestone 2 Test Suite
Verifies preprocessing, feature engineering, proxy target calculations,
chronological splitting, and temporal non-leakage.
"""

import os
import json
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def test_processed_files_exist():
    assert (PROCESSED_DIR / "featured_kharif_dataset_1982_2024.csv").exists()
    assert (PROCESSED_DIR / "train_kharif_1982_2016.csv").exists()
    assert (PROCESSED_DIR / "test_kharif_2017_2024.csv").exists()
    assert (PROCESSED_DIR / "dataset_metadata.json").exists()


def test_no_null_values_in_features():
    df = pd.read_csv(PROCESSED_DIR / "featured_kharif_dataset_1982_2024.csv")
    assert df.isnull().sum().sum() == 0, f"Found nulls: {df.isnull().sum()[df.isnull().sum() > 0]}"


def test_chronological_split_no_leakage():
    df_train = pd.read_csv(PROCESSED_DIR / "train_kharif_1982_2016.csv")
    df_test = pd.read_csv(PROCESSED_DIR / "test_kharif_2017_2024.csv")
    
    assert df_train["year"].max() == 2016
    assert df_test["year"].min() == 2017
    # Ensure zero overlap in years
    train_years = set(df_train["year"].unique())
    test_years = set(df_test["year"].unique())
    assert len(train_years.intersection(test_years)) == 0


def test_target_irrigation_demand_validity():
    df = pd.read_csv(PROCESSED_DIR / "featured_kharif_dataset_1982_2024.csv")
    iwr = df["target_irrigation_demand_demand_mm"] if "target_irrigation_demand_demand_mm" in df.columns else df["target_irrigation_demand_mm"]
    
    # Must be non-negative
    assert (iwr >= 0.0).all()
    # Must not exceed physical seasonal evapotranspiration limits
    assert (iwr <= 900.0).all()
    
    # In Super El Nino years, median IWR should be higher than in La Nina years
    super_iwr = df[df["is_super_el_nino"] == 1]["target_irrigation_demand_mm"].mean()
    normal_iwr = df[df["enso_phase"] == "Neutral"]["target_irrigation_demand_mm"].mean()
    assert super_iwr > normal_iwr, f"Super El Nino IWR ({super_iwr}) should exceed Neutral ({normal_iwr})"


def test_target_yield_loss_pct_validity():
    df = pd.read_csv(PROCESSED_DIR / "featured_kharif_dataset_1982_2024.csv")
    loss = df["target_yield_loss_pct"]
    
    assert (loss >= 0.0).all()
    assert (loss <= 100.0).all()
    
    # Yield loss in Super El Nino years should be substantially elevated
    super_loss = df[df["is_super_el_nino"] == 1]["target_yield_loss_pct"].mean()
    neutral_loss = df[df["enso_phase"] == "Neutral"]["target_yield_loss_pct"].mean()
    assert super_loss > neutral_loss, f"Super El Nino loss ({super_loss}) should exceed Neutral ({neutral_loss})"


def test_metadata_documentation():
    with open(PROCESSED_DIR / "dataset_metadata.json") as f:
        meta = json.load(f)
    assert "target_variables" in meta
    assert "target_irrigation_demand_mm" in meta["target_variables"]
    assert "target_yield_loss_pct" in meta["target_variables"]
    assert "Proxy" in meta["target_variables"]["target_irrigation_demand_mm"]["nature"]
