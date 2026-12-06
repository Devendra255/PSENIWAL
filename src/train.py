"""
train.py - Model Training, Evaluation, and Explainable AI (SHAP) Module

Project: Machine Learning-Driven Intelligent Framework for Predicting Super El Niño-Induced
         Water Demand and Agricultural Losses.

Implements:
1. Two independent regression suites:
   - Target 1: Irrigation Water Requirement (mm/ha)
   - Target 2: Agricultural Yield Loss (%)
2. Four algorithms per target:
   - Linear Regression (Ridge)
   - Random Forest Regressor
   - Gradient Boosting Regressor (and XGBoost)
   - Support Vector Regressor (SVR with RBF kernel)
3. Strict Chronological Evaluation: Train (1982-2016), Test (2017-2024).
4. Metrics: MAE, RMSE, R2, and Zero-Safe MAPE (epsilon-stabilized).
5. SHAP values computation and artifact persistence for XAI dashboard.
"""

import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import shap

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def safe_mape(y_true, y_pred, epsilon=1.0):
    """
    Zero-safe Mean Absolute Percentage Error (MAPE).
    Avoids division-by-zero on target values equal to 0.0.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    denom = np.maximum(np.abs(y_true), epsilon)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def evaluate_predictions(y_true, y_pred):
    """Compute MAE, RMSE, R2, and safe MAPE."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = safe_mape(y_true, y_pred)
    
    # Weighted Absolute Percentage Error (WAPE)
    sum_true = float(np.sum(np.abs(y_true)))
    wape = float((np.sum(np.abs(y_true - y_pred)) / (sum_true + 1e-6)) * 100.0)
    
    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "Safe_MAPE_pct": round(mape, 2),
        "WAPE_pct": round(wape, 2)
    }


def get_preprocessor(numeric_features, categorical_features):
    """Create reproducible scikit-learn ColumnTransformer."""
    numeric_transformer = Pipeline(steps=[
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )
    return preprocessor


def train_and_evaluate_target(target_col, df_train, df_test, num_cols, cat_cols, target_name):
    """
    Train 4 regression models, evaluate on chronological test set,
    and compute SHAP values for the best performing model.
    """
    print(f"\n=======================================================")
    print(f"Training Regression Models for: {target_name} ({target_col})")
    print(f"=======================================================")
    
    X_train = df_train[num_cols + cat_cols]
    y_train = df_train[target_col].values
    
    X_test = df_test[num_cols + cat_cols]
    y_test = df_test[target_col].values
    
    # Candidate models
    models = {
        "Linear Regression (Ridge)": Ridge(alpha=1.0, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=12, min_samples_split=4, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42),
        "XGBoost": xgb.XGBRegressor(n_estimators=150, learning_rate=0.08, max_depth=5, random_state=42, n_jobs=-1),
        "Support Vector Regression (SVR)": SVR(C=25.0, epsilon=1.5)
    }
    
    trained_pipelines = {}
    metrics_summary = {}
    test_predictions = {}
    
    for name, regressor in models.items():
        preprocessor = get_preprocessor(num_cols, cat_cols)
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor)
        ])
        
        # Fit pipeline strictly on historical train set
        pipeline.fit(X_train, y_train)
        
        # Chronological test predictions
        y_pred = pipeline.predict(X_test)
        
        # Physical constraints clipping (loss cannot be negative or > 100%, water demand cannot be negative)
        if "loss" in target_col:
            y_pred = np.clip(y_pred, 0.0, 100.0)
        else:
            y_pred = np.clip(y_pred, 0.0, None)
            
        metrics = evaluate_predictions(y_test, y_pred)
        trained_pipelines[name] = pipeline
        metrics_summary[name] = metrics
        test_predictions[name] = y_pred.tolist()
        
        print(f"[{name}] -> R2: {metrics['R2']:.4f} | MAE: {metrics['MAE']} | RMSE: {metrics['RMSE']} | Safe MAPE: {metrics['Safe_MAPE_pct']}%")
        
    # Select best model based on R2 on chronological test set
    best_name = max(metrics_summary, key=lambda k: metrics_summary[k]["R2"])
    best_pipeline = trained_pipelines[best_name]
    print(f"\n>>> Best Overall Model for {target_name}: {best_name} (R2 = {metrics_summary[best_name]['R2']:.4f})")
    
    # For TreeSHAP explainability, pick top performing tree-based model for exact polynomial TreeSHAP
    tree_candidates = ["Gradient Boosting", "XGBoost", "Random Forest"]
    best_tree_name = max(tree_candidates, key=lambda k: metrics_summary[k]["R2"])
    best_tree_pipeline = trained_pipelines[best_tree_name]
    print(f">>> Selected Tree Model for exact TreeSHAP: {best_tree_name} (R2 = {metrics_summary[best_tree_name]['R2']:.4f})")
    
    # Compute SHAP Values on Test Set for the Tree Model
    print(f"Computing exact TreeSHAP values using {best_tree_name}...")
    preprocessor = best_tree_pipeline.named_steps["preprocessor"]
    X_train_trans = preprocessor.transform(X_train)
    X_test_trans = preprocessor.transform(X_test)
    
    # Extract feature names
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    cat_feature_names = cat_encoder.get_feature_names_out(cat_cols).tolist()
    all_feature_names = num_cols + cat_feature_names
    
    tree_regressor = best_tree_pipeline.named_steps["regressor"]
    explainer = shap.TreeExplainer(tree_regressor)
    shap_values = explainer.shap_values(X_test_trans)
    
    if isinstance(explainer.expected_value, (list, np.ndarray)):
        expected_value = float(explainer.expected_value[0])
    else:
        expected_value = float(explainer.expected_value)
        
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top_features_idx = np.argsort(mean_abs_shap)[::-1]
    
    feature_importance = [
        {"feature": all_feature_names[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top_features_idx
    ]
    
    shap_artifacts = {
        "best_model_name": best_name,
        "tree_explainer_model": best_tree_name,
        "feature_names": all_feature_names,
        "test_shap_values": shap_values[:100].tolist(),  # First 100 test samples for interactive waterfall
        "test_X_trans": X_test_trans[:100].tolist(),
        "expected_value": expected_value,
        "global_feature_importance": feature_importance
    }
    
    return {
        "best_model_name": best_name,
        "best_pipeline": best_pipeline,
        "all_pipelines": trained_pipelines,
        "metrics_summary": metrics_summary,
        "test_predictions": test_predictions,
        "y_test": y_test.tolist(),
        "shap_artifacts": shap_artifacts
    }


def execute_training_pipeline():
    """Run end-to-end training, benchmarking, and persistence for both targets."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Load chronological train and test sets
    df_train = pd.read_csv(PROCESSED_DIR / "train_kharif_1982_2016.csv")
    df_test = pd.read_csv(PROCESSED_DIR / "test_kharif_2017_2024.csv")
    with open(PROCESSED_DIR / "dataset_metadata.json") as f:
        meta = json.load(f)
        
    num_cols = meta["feature_columns"]
    cat_cols = meta["categorical_columns"]
    
    # TARGET 1: Irrigation Water Demand
    res_water = train_and_evaluate_target(
        target_col="target_irrigation_demand_mm",
        df_train=df_train,
        df_test=df_test,
        num_cols=num_cols,
        cat_cols=cat_cols,
        target_name="Irrigation Water Requirement"
    )
    
    # TARGET 2: Agricultural Yield Loss
    res_loss = train_and_evaluate_target(
        target_col="target_yield_loss_pct",
        df_train=df_train,
        df_test=df_test,
        num_cols=num_cols,
        cat_cols=cat_cols,
        target_name="Agricultural Yield Loss"
    )
    
    # Persist Best Models and Ensembles
    joblib.dump(res_water["best_pipeline"], MODELS_DIR / "model_water_demand_best.joblib")
    joblib.dump(res_water["all_pipelines"], MODELS_DIR / "model_water_demand_all.joblib")
    joblib.dump(res_water["shap_artifacts"], MODELS_DIR / "shap_water_demand.joblib")
    
    joblib.dump(res_loss["best_pipeline"], MODELS_DIR / "model_agri_loss_best.joblib")
    joblib.dump(res_loss["all_pipelines"], MODELS_DIR / "model_agri_loss_all.joblib")
    joblib.dump(res_loss["shap_artifacts"], MODELS_DIR / "shap_agri_loss.joblib")
    
    # Save combined benchmark report
    benchmark_report = {
        "water_demand_metrics": res_water["metrics_summary"],
        "water_demand_best": res_water["best_model_name"],
        "agri_loss_metrics": res_loss["metrics_summary"],
        "agri_loss_best": res_loss["best_model_name"],
        "test_sample_count": len(df_test),
        "test_years": [int(df_test["year"].min()), int(df_test["year"].max())]
    }
    
    with open(MODELS_DIR / "model_comparison_benchmark.json", "w") as f:
        json.dump(benchmark_report, f, indent=4)
        
    # Also save test predictions for interactive parity / residual visualization in Streamlit
    pred_data = {
        "y_test_water": res_water["y_test"],
        "preds_water": res_water["test_predictions"],
        "y_test_loss": res_loss["y_test"],
        "preds_loss": res_loss["test_predictions"],
        "test_meta": df_test[["year", "district", "crop", "is_super_el_nino", "enso_phase"]].to_dict(orient="records")
    }
    with open(MODELS_DIR / "test_predictions_eval.json", "w") as f:
        json.dump(pred_data, f)
        
    print(f"\n[OK] All models, SHAP explainers, and evaluation benchmarks saved in: {MODELS_DIR}")
    return True


if __name__ == "__main__":
    execute_training_pipeline()
