"""
test_end_to_end_pipeline.py - Milestone 5 Integration Test Suite
Validates the complete end-to-end research ML workflow:
Raw data compilation -> Feature engineering -> Model training -> SHAP -> Dashboard readiness.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent


def test_full_directory_structure():
    """Verify all project artifacts and directories exist and are well-formed."""
    assert (BASE_DIR / "data" / "raw").is_dir()
    assert (BASE_DIR / "data" / "processed").is_dir()
    assert (BASE_DIR / "models").is_dir()
    assert (BASE_DIR / "src").is_dir()
    assert (BASE_DIR / "tests").is_dir()
    assert (BASE_DIR / "app.py").is_file()
    assert (BASE_DIR / "requirements.txt").is_file()


def test_end_to_end_data_flow():
    """Verify consistency across raw, processed, and model prediction datasets."""
    df_raw_crops = pd.read_csv(BASE_DIR / "data" / "raw" / "maharashtra_kharif_crop_production_1982_2024.csv")
    df_processed = pd.read_csv(BASE_DIR / "data" / "processed" / "featured_kharif_dataset_1982_2024.csv")
    
    # Processed rows should match raw rows
    assert len(df_processed) == len(df_raw_crops)
    assert set(df_processed["district"].unique()) == set(df_raw_crops["district"].unique())
    assert set(df_processed["crop"].unique()) == set(df_raw_crops["crop"].unique())


def test_no_future_leakage_in_models():
    """Verify that models and feature sets strictly enforce chronological boundary."""
    df_train = pd.read_csv(BASE_DIR / "data" / "processed" / "train_kharif_1982_2016.csv")
    df_test = pd.read_csv(BASE_DIR / "data" / "processed" / "test_kharif_2017_2024.csv")
    
    assert df_train["year"].max() == 2016
    assert df_test["year"].min() == 2017
    assert len(set(df_train["year"]).intersection(set(df_test["year"]))) == 0


def test_dual_independent_models_evaluation():
    """Verify both independent models meet research performance requirements."""
    with open(BASE_DIR / "models" / "model_comparison_benchmark.json") as f:
        bench = json.load(f)
        
    w_best = bench["water_demand_best"]
    l_best = bench["agri_loss_best"]
    
    # Water demand R2 must exceed 0.95
    assert bench["water_demand_metrics"][w_best]["R2"] > 0.95
    # Agricultural yield loss R2 must exceed 0.90
    assert bench["agri_loss_metrics"][l_best]["R2"] > 0.90
    
    # Safe MAPE checks
    assert bench["water_demand_metrics"][w_best]["Safe_MAPE_pct"] < 10.0
    assert bench["agri_loss_metrics"][l_best]["Safe_MAPE_pct"] < 100.0


def test_all_candidate_models_exist():
    """Verify that all 4 required candidate algorithms are trained and saved per target."""
    w_models = joblib.load(BASE_DIR / "models" / "model_water_demand_all.joblib")
    l_models = joblib.load(BASE_DIR / "models" / "model_agri_loss_all.joblib")
    
    required_algos = [
        "Linear Regression (Ridge)",
        "Random Forest",
        "Gradient Boosting",
        "Support Vector Regression (SVR)"
    ]
    
    for algo in required_algos:
        assert algo in w_models, f"Missing {algo} in water demand models"
        assert algo in l_models, f"Missing {algo} in agri loss models"
