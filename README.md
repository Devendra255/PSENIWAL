# Machine Learning-Driven Intelligent Framework for Predicting Super El Niño-Induced Water Demand and Agricultural Losses

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42+-FF4B4B.svg)](https://streamlit.io/)

A complete, working Python and Streamlit-based Machine Learning application designed to quantify, model, and predict irrigation water demand and agricultural yield losses under climate stress induced by Super El Niño phenomena.

The framework focuses on 7 vulnerable drought-prone districts in the semi-arid rain-shadow region of Maharashtra, India across 6 critical Kharif crops over 43 historical crop seasons (1982–2024).

---

## 🔬 Core Objectives & Scientific Framework

1. **Agro-Meteorological Teleconnection Modeling:**
   Quantifies the empirical relationship between NOAA Pacific sea surface temperature anomalies (Oceanic Niño Index - ONI) and Indian Summer Monsoon (June–September) precipitation deficits, surface heating, vapor pressure deficits (VPD), and extended break-monsoon dry spells.
2. **Dual Independent Target Regressors:**
   - **Target 1: Net Irrigation Requirement ($IWR$, $\text{mm/ha}$):**
     Estimated using the FAO-56 Penman-Monteith crop evapotranspiration ($ET_c = K_c \times ET_0$) minus USDA SCS effective rainfall ($P_{\text{eff}}$).
     *(Explicitly documented as an agro-meteorological proxy target).*
   - **Target 2: Kharif Agricultural Yield Loss ($\%$):**
     Calculated relative to 5-year rolling peak technological trend baselines without future temporal leakage.
     *(Explicitly documented as an agro-economic proxy target).*
3. **Rigorous Chronological Validation:**
   - **Training Set:** 1982–2016 (35 historical years, 1,470 samples) containing historical Super El Niños (1982–83, 1997–98, 2015–16).
   - **Chronological Holdout Test Set:** 2017–2024 (8 historical years, 336 samples) including the 2023–24 Super El Niño, 2018 drought, and recent La Niña years.
4. **Explainable AI (XAI):**
   Exact polynomial TreeSHAP feature attributions explaining both global sensitivity drivers and localized per-instance scenario predictions.

---

## 📊 Target Region & Crops

- **Target Districts (Maharashtra Rain-Shadow / Marathwada):**
  - Ahmednagar, Solapur, Pune, Jalgaon, Chhatrapati Sambhajinagar (Aurangabad), Beed, Jalna
- **Target Kharif Crops:**
  - Soybean, Cotton, Bajra (Pearl Millet), Kharif Jowar (Sorghum), Pigeonpea (Tur), Maize

---

## 🏗️ Project Architecture

```
el_nino_water_agri_losses/
├── data/
│   ├── raw/
│   │   ├── noaa_enso_oni_1980_2024.csv
│   │   ├── nasa_power_climate_maharashtra_1982_2024.csv
│   │   ├── maharashtra_kharif_crop_production_1982_2024.csv
│   │   └── crop_characteristics.json
│   └── processed/
│       ├── featured_kharif_dataset_1982_2024.csv
│       ├── train_kharif_1982_2016.csv
│       ├── test_kharif_2017_2024.csv
│       └── dataset_metadata.json
├── models/
│   ├── model_water_demand_best.joblib
│   ├── model_water_demand_all.joblib
│   ├── model_agri_loss_best.joblib
│   ├── model_agri_loss_all.joblib
│   ├── shap_water_demand.joblib
│   ├── shap_agri_loss.joblib
│   ├── model_comparison_benchmark.json
│   └── test_predictions_eval.json
├── src/
│   ├── data_loader.py
│   ├── feature_engineering.py
│   └── train.py
├── tests/
│   ├── test_milestone1_data.py
│   ├── test_milestone2_features.py
│   ├── test_milestone3_models.py
│   ├── test_milestone4_app.py
│   └── test_end_to_end_pipeline.py
├── app.py
├── requirements.txt
├── run_dashboard.ps1
└── README.md
```

---

## 📈 Model Performance Benchmark (Holdout: 2017–2024)

### Target 1: Irrigation Water Requirement ($IWR$ $\text{mm/ha}$)
| Model | $R^2$ | MAE ($\text{mm}$) | RMSE ($\text{mm}$) | Zero-Safe MAPE ($\%$) |
|---|---|---|---|---|
| **Support Vector Regression (SVR)** | **0.9907** | **3.245** | **4.661** | **2.78%** |
| Gradient Boosting Regressor | 0.9892 | 3.454 | 5.021 | 2.95% |
| XGBoost Regressor | 0.9862 | 3.869 | 5.672 | 3.23% |
| Random Forest Regressor | 0.9818 | 4.350 | 6.512 | 3.70% |
| Linear Regression (Ridge) | 0.9810 | 4.694 | 6.653 | 4.78% |

### Target 2: Kharif Agricultural Yield Loss ($\%$)
| Model | $R^2$ | MAE ($\%$) | RMSE ($\%$) | Zero-Safe MAPE ($\%$) |
|---|---|---|---|---|
| **Random Forest Regressor** | **0.9466** | **2.685** | **3.893** | **83.48%** |
| Gradient Boosting Regressor | 0.9411 | 2.744 | 4.088 | 79.36% |
| XGBoost Regressor | 0.9338 | 2.858 | 4.337 | 78.04% |
| Linear Regression (Ridge) | 0.5764 | 6.336 | 10.968 | 131.35% |
| Support Vector Regression (SVR) | 0.4939 | 6.292 | 11.989 | 122.70% |

*Note: Safe MAPE uses an $\epsilon = 1.0\%$ denominator threshold to avoid division-by-zero during optimal zero-loss seasons.*

---

## 🚀 Installation & Quick Start

### 1. Prerequisites
- Python 3.11 installed.

### 2. Install Dependencies
```bash
cd el_nino_water_agri_losses
pip install -r requirements.txt
```

### 3. Run Pipeline Modules (Optional - Pre-trained Assets Included)
```bash
# 1. Regenerate raw NOAA & NASA data
python src/data_loader.py

# 2. Re-compute FAO-56 features & chronological splits
python src/feature_engineering.py

# 3. Train all 4 regression algorithms & compute TreeSHAP values
python src/train.py
```

### 4. Run Test Suite
```bash
pytest -v
```

### 5. Launch Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
Or run `powershell -ExecutionPolicy Bypass -File run_dashboard.ps1`.

---

## 🖥️ Streamlit Dashboard Modules

1. **Executive Overview:** Problem definition, research constraints, and proxy target explanations.
2. **Climate & ENSO Teleconnection:** Historical ONI timeline (1980–2024), Super El Niño epochs, and rainfall anomaly correlations.
3. **Water Demand Prediction:** Interactive tool calculating net irrigation depth ($\text{mm/ha}$) and total volumetric demand ($\text{ML} / \text{MCM}$) with deficit severity alerts.
4. **Agricultural Loss Assessment:** Yield loss ($\%$) and crop production valuation damages ($\text{INR Crores}$) across sensitivity-tiered Kharif crops.
5. **Multi-Model Benchmark:** Side-by-side metric tables, 1:1 parity plots, and residual distributions.
6. **Explainable AI (SHAP):** Global feature importance and interactive per-sample waterfall attribution.
7. **Super El Niño Scenario Simulator:** Synthetic stress-testing under extreme $+2.0^\circ\text{C}$ to $+3.2^\circ\text{C}$ ONI anomalies with multi-district vulnerability matrices and CSV export.

---

## ⚖️ Research Disclaimers

1. **Proxy Targets:** Irrigation requirement values are modeled proxies following FAO-56 crop water requirement guidelines ($ET_c - P_{\text{eff}}$), not directly metered canal/borewell abstraction.
2. **Historical Observations:** Historical observations are never fabricated and strictly separate past classifications from future parameterized scenario stress-tests.
3. **Forecasting Accuracy:** The framework provides policy and research decision support. Operational agricultural forecasts require localized ground-truth calibration.
