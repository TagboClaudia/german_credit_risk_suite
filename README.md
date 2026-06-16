# 🏦 German Credit Risk Suite - Professional Credit Risk Assessment Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange.svg)](https://xgboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-green.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-purple.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Executive Summary

The **German Credit Risk Suite** is a comprehensive, production-ready machine learning platform designed to automate and optimize credit risk assessment for financial institutions. The platform addresses the critical challenge of accurately predicting loan default risk while providing transparent, explainable decisions that comply with regulatory requirements.

### 🎯 Business Problem

Financial institutions face three fundamental challenges in credit risk assessment:

| Challenge | Description | Business Impact |
|-----------|-------------|-----------------|
| **Credit Approval** | Determining whether to approve or reject a loan application | Direct revenue impact, customer acquisition costs |
| **Loan Amount Optimization** | Predicting appropriate loan amounts based on customer risk profile | Risk exposure, portfolio performance |
| **Temporal Risk Patterns** | Understanding how credit risk evolves over time | Seasonal adjustments, dynamic pricing |

### 💡 Business Solution

The German Credit Risk Suite solves these challenges through:

1. **Automated Credit Scoring**: Real-time prediction of loan approval probability with 76%+ accuracy
2. **Risk-Based Pricing**: Accurate loan amount estimation with 97.5% R² score
3. **Explainable AI**: Transparent, interpretable decisions for regulatory compliance
4. **Persona-Based Testing**: Pre-configured customer profiles for scenario analysis
5. **Professional Reporting**: Comprehensive dashboards for risk management teams

---

## 👥 Authors

| Author | Role | GitHub | Contribution                                 |
|--------|------|--------|----------------------------------------------|
| **Guy M. Kaptue T.** | Lead Developer | [@GuyKaptue](https://github.com/GuyKaptue) | Architecture, ML Models, CLI                 |
| **Claudia Tagbo-Fotso** | Co-Developer | [@TagboClaudia](https://github.com/TagboClaudia) | EDA, Preprocessing, ML Models, Documentation |

---

## 📊 Business Insights & Results

### Key Performance Metrics

| Task Type | Metric | Result | Business Interpretation |
|-----------|--------|--------|------------------------|
| **Classification** | Validation Accuracy | **76.0%** | Correctly predicts 3 out of 4 loan decisions |
| **Classification** | ROC-AUC | **81.5%** | Excellent discrimination between good/bad loans |
| **Regression** | R² Score | **0.9756** | Explains 97.5% of loan amount variance |
| **Regression** | MAPE | **2.48%** | Average prediction error of only 2.5% |

### Classification Model Performance (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| **XGBoost** | **76.67%** | **76.56%** | 71.01% | 73.68% | 80.03% |
| **LightGBM** | 66.00% | 71.43% | 43.48% | 54.05% | 80.02% |
| **CatBoost** | 77.33% | 81.82% | 65.22% | 72.58% | **81.52%** |

**Key Insight**: CatBoost provides the best ROC-AUC (81.5%), making it optimal for ranking applications by risk. XGBoost offers the best balance of precision and recall.

### Regression Model Performance (Test Set)

| Model | R² | RMSE | MAE | MAPE |
|-------|-----|------|-----|------|
| **XGBoost** | **0.9756** | **€2,025** | **€473** | **2.48%** |
| LightGBM | 0.9748 | €2,055 | €964 | 13.11% |
| CatBoost | 0.9659 | €2,393 | €995 | 14.34% |

**Key Insight**: XGBoost dramatically outperforms other models with MAPE of only 2.48%, meaning loan amount predictions are accurate within 2.5% on average.

---

## 🔍 Problem Definition & Methodology

### Problem 1: Credit Approval Classification

**Business Question**: Should we approve or reject this loan application?

**Methodology**:
- **Task Type**: Binary Classification
- **Target Variable**: `Credit_Approved` (0 = Reject, 1 = Approve)
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Algorithms**: XGBoost, LightGBM, CatBoost

**Why This Approach**:
- Gradient boosting handles non-linear relationships between features
- Ensemble methods provide robust performance with imbalanced data
- CatBoost's native categorical feature support eliminates manual encoding

### Problem 2: Loan Amount Regression

**Business Question**: What is the optimal loan amount for an approved customer?

**Methodology**:
- **Task Type**: Regression
- **Target Variable**: `Approved_Loan_Amount_EUR`
- **Evaluation Metrics**: R², RMSE, MAE, MAPE
- **Algorithms**: XGBoost, LightGBM, CatBoost with log transformation

**Why This Approach**:
- Log transformation handles skewed target distribution (2.72 skewness)
- Tree-based models capture complex income-to-loan relationships
- Ensemble methods reduce overfitting on small datasets

### Problem 3: Feature Engineering & Selection

**Business Question**: Which customer attributes most strongly predict credit risk?

**Methodology**:
- **Created 24+ engineered features**: ratios, interactions, polynomial transforms
- **Multiple selection methods**: Mutual Information, F-Score, Random Forest
- **Consensus selection**: Features selected by ≥2 methods (33 features)

**Top Predictive Features**:

| Rank | Feature | Importance | Business Meaning |
|------|---------|------------|------------------|
| 1 | Credit_Score_Squared | 37.11 | Non-linear credit score impact |
| 2 | Credit_Worthiness | 27.22 | Normalized credit health |
| 3 | Internal_Credit_Score | 12.32 | Raw credit bureau score |
| 4 | Years_At_Current_Address | 5.28 | Residential stability |
| 5 | Loan_Amount_Sqrt | 4.21 | Loan size normalization |

---

## 🏗️ Solution Architecture

### Complete Pipeline Overview
![german_credit_risk_ml_pipeline.png](data/german_credit_risk_ml_pipeline.png)
```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         GERMAN CREDIT RISK SUITE                            │
│                         END-TO-END ML PIPELINE                              │
└─────────────────────────────────────────────────────────────────────────────┘

Step 1: Data Generation          Step 2: Data Preprocessing
┌─────────────────────┐         ┌─────────────────────────┐
│  Synthetic Data      │    →    │  Missing Values         │
│  • 1,000 samples     │         │  • Median/Mode imputation│
│  • 5% missing values │         │  • 50% threshold drop    │
│  • 70/15/15 split    │         │                         │
└─────────────────────┘         └─────────────────────────┘
                                              ↓
Step 3: Feature Engineering      Step 4: Feature Selection
┌─────────────────────┐         ┌─────────────────────────┐
│  Create 24+ features│    →    │  • Mutual Information   │
│  • Ratios           │         │  • F-Score              │
│  • Interactions     │         │  • Random Forest        │
│  • Polynomials      │         │  • Consensus (33 feat)  │
│  • Risk Scores      │         │                         │
└─────────────────────┘         └─────────────────────────┘
                                              ↓
Step 5: Model Training           Step 6: Prediction & Reporting
┌─────────────────────┐         ┌─────────────────────────┐
│  XGBoost            │    →    │  • Real-time predictions│
│  LightGBM           │         │  • Risk classification  │
│  CatBoost           │         │  • Professional reports │
│  • Early stopping   │         │  • SHAP explanations    │
└─────────────────────┘         └─────────────────────────┘
```

### Data Flow Architecture

```
data/raw/                         data/processed/
├── german_credit_ml.csv    →    ├── train_after_preprocessing.csv
├── classification_train.csv →   ├── train_engineered.csv
├── classification_val.csv   →   ├── train_reduced.csv
└── classification_test.csv  →   └── train_target.csv

output/models/                    output/reports/
├── xgboost_classification/  →   ├── model_comparison_*.txt
├── lightgbm_regression/      →   ├── preprocessing_report_*.txt
└── catboost_classification/  →   └── professional_dashboard_*.txt
```

---

## 🚀 Implementation Steps

### Step 1: Data Generation

```bash
python -m src.cli.main generate quick both
```

**What happens**:
- Generates 1,000 synthetic loan applications
- Creates 38 ML features + 5 time series columns
- Introduces 5% realistic missing values
- Splits into train/validation/test (70/15/15)

**Output**: 7 CSV files in `data/raw/`

### Step 2: Data Preprocessing

```bash
python -m src.cli.main preprocess run --task all
```

**What happens**:
- Detects and handles missing values (median for numeric, mode for categorical)
- Removes columns with >50% missing values
- Detects and treats outliers using IQR method (winsorization)
- Removes constant features and near-zero variance features
- Saves both before/after datasets for audit

**Key Statistics**:
- Missing values reduced from 310 → 0 (training set)
- Outliers treated on 23 numeric columns
- No constant features detected

### Step 3: Feature Engineering

```bash
python -m src.cli.main features run --task all
```

**What happens**:
- Creates 24+ engineered features:
  - **Ratio features**: Debt-to-Income, Loan-to-Income, Age-to-Income
  - **Interaction features**: Income × Credit Score, Age × Employment
  - **Polynomial features**: Credit_Score_Squared, Age_Squared
  - **Risk scores**: Combined_Risk_Score, Financial_Burden_Score
- Saves engineered datasets (56-72 features)

### Step 4: Feature Selection

```bash
python -m src.cli.main features run --task classification
```

**What happens**:
- Applies 3 selection methods: Mutual Info, F-Score, Random Forest
- Uses consensus method (features selected by ≥2 methods)
- Reduces features from 56 → 33 (41% reduction)
- Saves reduced datasets for faster training

### Step 5: Model Training

```bash
python -m src.cli.main models train
```

**What happens**:
- Trains XGBoost, LightGBM, and CatBoost for both tasks
- Implements early stopping (50 rounds) to prevent overfitting
- Saves each model with 8 associated files:
  - Model file (.joblib + .pkl backup)
  - Metadata (.json)
  - Metrics (.json)
  - Feature importance (.csv + .json)
  - Configuration (.json)
  - Summary (.json)

### Step 6: Model Evaluation

```bash
python -m src.cli.main models report
```

**Generated Visualizations** (if matplotlib available):
- ROC curves with AUC scores
- Confusion matrices
- Precision-Recall curves
- Feature importance bar charts
- Actual vs Predicted scatter plots (regression)
- Residual plots (regression)

### Step 7: Persona Predictions

```bash
python -m src.cli.main persona predict all --report
```

**What happens**:
- Loads 4 pre-defined customer personas
- Automatically selects best trained model
- Generates predictions with risk levels
- Creates professional dashboard report

---

## 📊 Persona Analysis & Business Insights

### Customer Personas

| Persona | Credit Profile | Risk Assessment | Decision | Business Recommendation |
|---------|---------------|-----------------|----------|------------------------|
| **CUST_001** | 720 score, 25% DTI, 0 late payments | Low Risk | ✅ Approve | Standard terms, €25,000 |
| **CUST_002** | 580 score, 45% DTI, 3 late payments | Medium-High Risk | ✅ Approve | Higher interest rate, €15,000 |
| **CUST_003** | 810 score, 15% DTI, 0 late payments | Low Risk | ✅ Approve | Premium rates, €50,000 |
| **CUST_004** | 650 score, 35% DTI, 1 late payment | Medium-Low Risk | ✅ Approve | Standard + review, €30,000 |

### Risk-Based Decision Framework

| Risk Level | Probability | Action | Interest Rate | Collateral |
|------------|-------------|--------|---------------|------------|
| **VERY LOW** | ≥80% | Auto-approve | Prime - 1% | None |
| **LOW** | 60-79% | Approve | Standard | None |
| **MODERATE** | 40-59% | Review | Standard + 2% | Optional |
| **HIGH** | <40% | Reject | N/A | Required |

---

## 📁 Project Structure

```
german_credit_risk_suite/
│
├── data/                           # Data storage
│   ├── raw/                        # Generated raw datasets
│   │   ├── german_credit_ml.csv
│   │   ├── german_credit_classification_*.csv
│   │   └── german_credit_regression_loan_*.csv
│   └── processed/                  # Preprocessed & engineered data
│       ├── train_after_preprocessing.csv
│       ├── train_engineered.csv
│       └── train_reduced.csv
│
├── output/                         # All outputs
│   ├── models/                     # Trained models (6 models × 8 files)
│   │   ├── xgboost_classification/
│   │   ├── lightgbm_classification/
│   │   ├── catboost_classification/
│   │   ├── xgboost_regression/
│   │   ├── lightgbm_regression/
│   │   └── catboost_regression/
│   ├── reports/                    # All reports
│   │   ├── models/                 # Model comparison reports
│   │   ├── preprocessing/          # Preprocessing reports
│   │   ├── features/               # Feature engineering reports
│   │   ├── data_quality/           # Quality assessment reports
│   │   └── persona/                # Customer prediction reports
│   ├── figures/                    # Visualizations
│   │   ├── eda/                    # Exploratory analysis plots
│   │   └── model_evaluation/       # ROC, confusion matrices, etc.
│   └── logs/                       # Processing logs
│
└── src/                            # Source code
    ├── cli/                        # Command-line interface
    │   ├── commands.py             # All CLI commands
    │   └── main.py                 # Entry point
    └── core/                       # Core modules
        ├── data_generate/          # Synthetic data generation
        ├── preprocessing/          # Data cleaning & transformation
        ├── features/               # Feature engineering & selection
        ├── ml_pipeline/            # Model training & evaluation
        ├── persona/                # Customer profiles & predictions
        ├── config/                 # Configuration management
        ├── processing/             # Data loading utilities
        └── utils/                  # Path management, logging
```

---

## 📊 Complete CLI Reference

### Data Generation

| Command | Description |
|---------|-------------|
| `python -m src.cli.main generate quick both` | Generate ML + Time Series data |
| `python -m src.cli.main generate data --samples 2000` | Custom dataset generation |
| `python -m src.cli.main info data` | View dataset information |
| `python -m src.cli.main validate` | Validate data quality |

### Preprocessing

| Command | Description |
|---------|-------------|
| `python -m src.cli.main preprocess run --task all` | Preprocess all tasks |
| `python -m src.cli.main preprocess run --task classification` | Preprocess only classification |
| `python -m src.cli.main preprocess report --task classification` | Generate preprocessing report |

### Feature Engineering

| Command | Description |
|---------|-------------|
| `python -m src.cli.main features run --task all` | Full feature engineering |
| `python -m src.cli.main features importance --task classification` | Feature importance analysis |
| `python -m src.cli.main features info` | View feature engineering status |

### Model Training

| Command | Description |
|---------|-------------|
| `python -m src.cli.main models train` | Train all models (default) |
| `python -m src.cli.main models train --task classification` | Train only classification |
| `python -m src.cli.main models list` | List all trained models |
| `python -m src.cli.main models report` | Generate model comparison report |

### Persona Predictions

| Command | Description |
|---------|-------------|
| `python -m src.cli.main persona list` | List all customer personas |
| `python -m src.cli.main persona predict CUST_001` | Predict for single customer |
| `python -m src.cli.main persona predict all --report` | Batch prediction with report |
| `python -m src.cli.main persona professional-report` | Generate full dashboard |

### System Management

| Command | Description |
|---------|-------------|
| `python -m src.cli.main clean --all` | Remove all generated files |
| `python -m src.cli.main clean --models` | Remove only trained models |
| `python -m src.cli.main report` | Generate debug report |

---

## 🔧 Quick Start (30-Second Setup)

```bash
# 1. Generate data
python -m src.cli.main generate quick both

# 2. Preprocess
python -m src.cli.main preprocess run --task all

# 3. Feature engineering
python -m src.cli.main features run --task all

# 4. Train models
python -m src.cli.main models train

# 5. Get predictions
python -m src.cli.main persona predict all --report

# 6. View results
cat output/reports/persona/professional_dashboard_*.txt
```

---

## 📈 Business Value Proposition

### For Credit Risk Managers

| Benefit | Value |
|---------|-------|
| **Automated Decisioning** | 76% accurate approval predictions |
| **Risk Segmentation** | 4-tier risk classification system |
| **Explainable Decisions** | SHAP-based feature importance |
| **Regulatory Compliance** | Complete audit trail of decisions |

### For Data Scientists

| Benefit | Value |
|---------|-------|
| **Reproducible Pipeline** | Fixed random seed (42) for all operations |
| **Comprehensive Reports** | 8+ report types (TXT, JSON, HTML, CSV) |
| **Model Comparison** | Side-by-side performance evaluation |
| **Production Ready** | Serialized models with metadata |

### For Business Stakeholders

| Benefit | Value |
|---------|-------|
| **ROI Improvement** | 97.5% accurate loan amount predictions |
| **Risk Reduction** | 81.5% AUC for default detection |
| **Operational Efficiency** | 0.8-1.2 second training time |
| **Customer Experience** | Real-time approval decisions |

---

## 🛠️ Technical Requirements

```txt
# Core ML
xgboost>=1.7.0
lightgbm>=4.0.0
catboost>=1.2.0
scikit-learn>=1.2.0

# Data Processing
pandas>=1.5.0
numpy>=1.23.0
joblib>=1.2.0

# Visualization (optional)
matplotlib>=3.5.0
seaborn>=0.12.0

# CLI
click>=8.1.0
```

---

## 📝 Key Findings & Recommendations

### Classification Insights
1. **Credit_Worthiness** (normalized score) is the strongest predictor
2. **Non-linear effects** matter (Credit_Score_Squared importance: 37.1)
3. **CatBoost** provides best ROC-AUC (81.5%) for risk ranking
4. **Moderate confidence** (52-55%) suggests manual review for edge cases

### Regression Insights
1. **Loan amount features** dominate importance (Log, Sqrt, Raw)
2. **XGBoost** dramatically outperforms (MAPE: 2.48% vs 13-14%)
3. **Log transformation** critical for skewed target distribution
4. **Loan-to-income ratio** captures affordability

### Business Recommendations

| Recommendation | Expected Impact |
|----------------|-----------------|
| Deploy CatBoost for initial risk screening | 81.5% accuracy in identifying high-risk applications |
| Use XGBoost for loan amount optimization | Reduce over/under-lending by 97.5% |
| Implement 4-tier risk classification | Optimize interest rate pricing |
| Regular model retraining (quarterly) | Maintain performance as market conditions change |

---

## 🙏 Acknowledgments

Special thanks to the open-source community for providing the excellent tools that made this project possible:

- **XGBoost** for high-performance gradient boosting
- **LightGBM** for efficient training on large datasets
- **CatBoost** for native categorical feature support
- **scikit-learn** for comprehensive ML utilities
- **Click** for elegant CLI framework

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**© 2026 German Credit Risk Suite | MIT License**

---

## 📞 Contact & Support

| Author | Role | GitHub |
|--------|------|--------|
| Guy M. Kaptue T. | Lead Developer | [@GuyKaptue](https://github.com/GuyKaptue) |
| Claudia Tagbo-Fotso | Co-Developer | [@TagboClaudia](https://github.com/TagboClaudia) |

---

*"Democratizing Credit Risk Assessment through Machine Learning"*