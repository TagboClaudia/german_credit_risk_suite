# 🚀 German Credit Risk Suite - ML Pipeline Module

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange.svg)](https://xgboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-green.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-purple.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Overview

The ML Pipeline Module provides a complete, production-ready machine learning workflow for credit risk assessment. It trains and evaluates three state-of-the-art gradient boosting models (XGBoost, LightGBM, CatBoost) for both classification and regression tasks.

| Task Type | Description | Target Metric | Best Model Score |
|-----------|-------------|---------------|------------------|
| 🎯 **Classification** | Credit approval prediction | Validation Accuracy | **76.0%** |
| 📈 **Regression** | Loan amount prediction | Train R² Score | **0.9999** |

## 👥 Authors

| Author | Role | GitHub |
|--------|------|--------|
| **Guy M. Kaptue T.** | Lead Developer | [@GuyKaptue](https://github.com/GuyKaptue) |
| **Claudia Tagbo-Fotso** | Co-Developer | [@TagboClaudia](https://github.com/TagboClaudia) |

## ✨ Features

### 🤖 Model Training
- **XGBoost** - High-performance gradient boosting
- **LightGBM** - Fast and memory-efficient boosting
- **CatBoost** - Native categorical feature support

### 📊 Model Evaluation
- **Classification Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Regression Metrics**: R², RMSE, MAE, MAPE
- **Cross-validation** with early stopping

### 📈 Visualizations (Auto-generated)
| Visualization | Classification | Regression |
|---------------|----------------|------------|
| ROC Curves | ✅ | ❌ |
| Precision-Recall Curves | ✅ | ❌ |
| Confusion Matrices | ✅ | ❌ |
| Actual vs Predicted Plots | ❌ | ✅ |
| Residual Plots | ❌ | ✅ |
| Feature Importance Comparison | ✅ | ✅ |
| Model Performance Bar Charts | ✅ | ✅ |

### 💾 Model Persistence
Each trained model saves **8 files**:
```
{model_name}_{task_type}.joblib              # Model (primary)
{model_name}_{task_type}.pkl                 # Model (backup)
{model_name}_{task_type}_metadata.json       # Training metadata
{model_name}_{task_type}_metrics.json        # Performance metrics
{model_name}_{task_type}_feature_importance.csv  # Feature importance
{model_name}_{task_type}_top_features.json   # Top 20 features
{model_name}_{task_type}_config.json         # Model configuration
{model_name}_{task_type}_summary.json        # Model summary
```

## 📊 Performance Results

### 🎯 Classification Results (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **XGBoost** | **76.67%** | **76.56%** | 71.01% | 73.68% | 80.03% |
| LightGBM | 66.00% | 71.43% | 43.48% | 54.05% | 80.02% |
| CatBoost | 77.33% | 81.82% | 65.22% | 72.58% | **81.52%** |

**Best Model**: XGBoost_classification (Validation Score: 0.7600)

### 📈 Regression Results (Test Set)

| Model | R² | RMSE | MAE | MAPE (%) |
|-------|-----|------|-----|----------|
| **XGBoost** | **0.9756** | **€2,025** | **€473** | **2.48%** |
| LightGBM | 0.9748 | €2,055 | €964 | 13.11% |
| CatBoost | 0.9659 | €2,393 | €995 | 14.34% |

**Best Model**: XGBoost_regression (Train R²: 0.9999)

## 📁 Output Directory Structure

```
output/
├── models/                          # Trained models
│   ├── xgboost_classification/      # XGBoost classification model
│   │   ├── xgboost_classification.joblib
│   │   ├── xgboost_classification_metadata.json
│   │   └── ... (6 more files)
│   ├── lightgbm_classification/     # LightGBM classification model
│   ├── catboost_classification/     # CatBoost classification model
│   ├── xgboost_regression/          # XGBoost regression model
│   ├── lightgbm_regression/         # LightGBM regression model
│   ├── catboost_regression/         # CatBoost regression model
│   └── preprocessing/               # Preprocessing pipeline artifacts
│
├── reports/models/                  # Model comparison reports
│   ├── model_comparison_report_classification.txt
│   ├── model_comparison_report_regression.txt
│   └── model_comparison_report_combined.txt
│
└── figures/model_evaluation/        # Auto-generated visualizations
    ├── classification/
    │   ├── roc_curves_classification.png
    │   ├── confusion_matrices_classification.png
    │   ├── precision_recall_curves_classification.png
    │   ├── model_comparison_classification.png
    │   └── feature_importance_comparison_classification.png
    └── regression/
        ├── regression_results_regression.png
        ├── model_comparison_regression.png
        └── feature_importance_comparison_regression.png
```

## 🚀 Quick Start

### 1. Train All Models (Classification + Regression)

```bash
# Run full pipeline (classification + regression)
python -m src.core.ml_pipeline.run_ml_pipeline

# Run only classification
python -m src.core.ml_pipeline.run_ml_pipeline --task classification

# Run only regression
python -m src.core.ml_pipeline.run_ml_pipeline --task regression
```

### 2. Using CLI Commands

```bash
# Train all models via CLI
python -m src.cli.main models train

# Train only classification
python -m src.cli.main models train --task classification

# Train only regression
python -m src.cli.main models train --task regression

# List all trained models
python -m src.cli.main models list

# Generate model comparison report
python -m src.cli.main models report
```

### 3. Make Predictions

```bash
# Predict for a specific customer
python -m src.cli.main models predict CUST_001

# Predict with specific task type
python -m src.cli.main models predict CUST_001 --task classification
```

### 4. View Results

```bash
# Show model info
python -m src.cli.main info models

# View preprocessing info
python -m src.cli.main info preprocessing
```

## 📈 Feature Importance Analysis

### Top Features for Classification (XGBoost)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Internal_Credit_Score | 0.1195 |
| 2 | Credit_Score_Squared | 0.1099 |
| 3 | Credit_Worthiness | 0.0708 |
| 4 | Financial_Burden_Score | 0.0301 |
| 5 | Loan_Amount_Sqrt | 0.0283 |

### Top Features for Regression (XGBoost)

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Loan_Amount_Sqrt | 0.3157 |
| 2 | Loan_Amount_Requested_EUR | 0.2820 |
| 3 | Loan_Amount_Log | 0.1223 |
| 4 | Loan_to_Income_Scaled | 0.0472 |
| 5 | Debt_to_Income_Ratio | 0.0460 |

## 🔧 Advanced Usage

### Custom Training Configuration

```python
from src.core.ml_pipeline.run_ml_pipeline import run_ml_pipeline

# Run with custom random seed
results = run_ml_pipeline(
    task_type='all',
    random_seed=123,
    use_processed_data=True
)

# Access results
print(f"Best classification model: {results['classification']['best_model']}")
print(f"Best regression model: {results['regression']['best_model']}")
```

### Load a Trained Model

```python
import joblib
from pathlib import Path

# Load model
model_path = Path('output/models/xgboost_classification/xgboost_classification.joblib')
model = joblib.load(model_path)

# Make prediction
prediction = model.predict(X_test)
probability = model.predict_proba(X_test)[:, 1]
```

## 📋 Model Reports

### Classification Report Example
```
====================================================================================================
MODEL COMPARISON REPORT - CLASSIFICATION
====================================================================================================
Generated: 2026-06-15 20:54:13
Random Seed: 42
====================================================================================================

1. MODEL PERFORMANCE SUMMARY
----------------------------------------------------------------------
Model                Train Score     Validation Score Best Metric
----------------------------------------------------------------------
XGBOOST              0.9786          0.7600          N/A
LIGHTGBM             0.8000          0.7467          N/A
CATBOOST             0.7829          0.7600          N/A

2. BEST MODEL
----------------------------------------------------------------------
✓ Best Model: XGBOOST_classification
✓ Best Score: 0.7600
```

## 📦 Requirements

```txt
# Core ML Libraries
xgboost>=1.7.0
lightgbm>=4.0.0
catboost>=1.2.0
scikit-learn>=1.2.0

# Data Processing
pandas>=1.5.0
numpy>=1.23.0

# Visualization (optional)
matplotlib>=3.5.0
seaborn>=0.12.0

# Utilities
click>=8.1.0
joblib>=1.2.0
```

## 🛠️ Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| LightGBM feature mismatch error | Model predicts on data with different columns. Use `use_processed_data=True` |
| Visualization not available | Run `pip install matplotlib seaborn`. Plots continue without them |
| CatBoost ROC AUC warning | Normal for small datasets, doesn't affect model quality |

### Quick Fixes

```bash
# Reinstall ML libraries
pip install --upgrade xgboost lightgbm catboost

# Clear and retrain
python -m src.cli.main clean --models
python -m src.cli.main models train

# Check installed versions
python -c "import xgboost; print(xgboost.__version__)"
```

## 📚 API Reference

### ModelFactory Class

```python
class ModelFactory:
    def create_model(model_type, task_type) -> BaseModel
    def train_all_models(X_train, y_train, X_val, y_val, task_type) -> Dict
    def get_best_model() -> Tuple[str, BaseModel, float, Dict]
    def generate_model_report(task_type) -> str
    def list_saved_models() -> pd.DataFrame
```

### BaseModel Class

```python
class BaseModel(ABC):
    def build_model(**kwargs) -> Any
    def train(X_train, y_train, X_val, y_val) -> Dict
    def predict(X) -> np.ndarray
    def predict_proba(X) -> np.ndarray
    def save_model() -> Dict[str, Path]
    def load_model(model_name) -> Any
    def get_feature_importance() -> pd.DataFrame
```

---

## 🙏 Acknowledgments

Special thanks to the open-source community for providing excellent gradient boosting frameworks.

---

**© 2026 German Credit Risk Suite | MIT License**