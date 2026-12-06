"""
test_milestone3_models.py - Milestone 3 Test Suite
Verifies model training, performance benchmark, metric computations,
zero-safe MAPE, and SHAP explainability artifacts.
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def test_model_artifacts_exist():
    expected_files = [
        "model_water_demand_best.joblib",
        "model_water_demand_all.joblib",
        "model_agri_loss_best.joblib",
        "model_agri_loss_all.joblib",
        "shap_water_demand.joblib",
        "shap_agri_loss.joblib",
        "model_comparison_benchmark.json",
        "test_predictions_eval.json"
    ]
    for fname in expected_files:
        assert (MODELS_DIR / fname).exists(), f"Missing model artifact: {fname}"


def test_model_inference_pipeline():
    water_model = joblib.load(MODELS_DIR / "model_water_demand_best.joblib")
    loss_model = joblib.load(MODELS_DIR / "model_agri_loss_best.joblib")
    
    df_test = pd.read_csv(PROCESSED_DIR / "test_kharif_2017_2024.csv")
    sample = df_test.iloc[:5]
    
    pred_water = water_model.predict(sample)
    pred_loss = loss_model.predict(sample)
    
    assert len(pred_water) == 5
    assert len(pred_loss) == 5
    assert (pred_water >= 0.0).all()
    assert (pred_loss >= 0.0).all()


def test_benchmark_metrics():
    with open(MODELS_DIR / "model_comparison_benchmark.json") as f:
        bench = json.load(f)
        
    for target in ["water_demand_metrics", "agri_loss_metrics"]:
        metrics = bench[target]
        assert len(metrics) >= 4  # At least 4 models
        for mname, mvals in metrics.items():
            assert "MAE" in mvals
            assert "RMSE" in mvals
            assert "R2" in mvals
            assert "Safe_MAPE_pct" in mvals
            assert mvals["R2"] > 0.0, f"{mname} R2 too low ({mvals['R2']})"
            
    # Check best model achieves strong performance
    best_water = bench["water_demand_best"]
    best_loss = bench["agri_loss_best"]
    assert bench["water_demand_metrics"][best_water]["R2"] >= 0.70
    assert bench["agri_loss_metrics"][best_loss]["R2"] >= 0.70


def test_shap_artifacts():
    shap_water = joblib.load(MODELS_DIR / "shap_water_demand.joblib")
    shap_loss = joblib.load(MODELS_DIR / "shap_agri_loss.joblib")
    
    for shap_dict in [shap_water, shap_loss]:
        assert "feature_names" in shap_dict
        assert "global_feature_importance" in shap_dict
        assert len(shap_dict["global_feature_importance"]) > 10
        assert "expected_value" in shap_dict
        assert len(shap_dict["test_shap_values"]) > 0
