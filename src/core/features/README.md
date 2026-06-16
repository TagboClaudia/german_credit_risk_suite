# 🔧 German Credit Risk Suite - Feature Engineering Module

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-black.svg)](https://github.com/psf/black)

## 📋 Overview

The Feature Engineering module provides a comprehensive suite for creating, selecting, and analyzing features for credit risk modeling. It supports both classification and regression tasks with automated feature engineering, multiple selection methods, and detailed importance analysis.

## 👥 Authors

| Author | Role | GitHub |
|--------|------|--------|
| **Guy M. Kaptue T.** | Lead Developer | [@GuyKaptue](https://github.com/GuyKaptue) |
| **Claudia Tagbo-Fotso** | Co-Developer | [@TagboClaudia](https://github.com/TagboClaudia) |

## ✨ Features

### 🏗️ Feature Engineering
- **Ratio Features**: Debt-to-Income, Loan-to-Income, Age-to-Income ratios
- **Interaction Features**: Age×Employment, Income×CreditScore interactions
- **Polynomial Features**: Squared and cubic transformations for key variables
- **Binning Features**: Age groups, Income groups, Credit Score groups, DTI groups
- **Risk Scores**: Combined risk score, financial burden score, payment history score
- **Temporal Features**: Day of week, week of year, weekend indicators

### 🎯 Feature Selection
Multiple selection methods available:

| Method | Description | Best For |
|--------|-------------|----------|
| `mutual_info` | Mutual information score | Non-linear relationships |
| `f_score` | ANOVA F-score (classification) / F-regression | Linear relationships |
| `rfe` | Recursive Feature Elimination | Wrapper method |
| `lasso` | Lasso regularization | Sparse feature selection |
| `random_forest` | Random Forest importance | Tree-based models |
| `consensus` | Features selected by ≥2 methods | Robust selection |

### 📊 Feature Importance Analysis
- **Model-based importance** from trained Random Forest
- **Permutation importance** for model-agnostic evaluation
- **Correlation importance** with target variable
- **Combined ranking** averaging multiple methods

## 📈 Feature Engineering Results Summary

### Classification Task (Credit Approval)

| Metric | Before | After |
|--------|--------|-------|
| Original Features | 32 | - |
| Engineered Features | - | 72 |
| Total Features | 32 | 56 |
| Selected Features | - | 33 |
| Reduction | - | 41% |

#### Top Engineered Features Created
- `Credit_Worthiness` - Normalized credit score (0-1 scale)
- `Credit_Score_Squared` - Polynomial transformation
- `Income_CreditScore_Interaction` - Income × Credit Score interaction
- `Combined_Risk_Score` - Composite risk metric
- `Financial_Burden_Score` - Debt + late payments composite

#### Top Selected Features by Combined Importance
| Rank | Feature | Importance Score |
|------|---------|-----------------|
| 1 | Credit_Worthiness | 0.5455 |
| 2 | Internal_Credit_Score | 0.3158 |
| 3 | Credit_Score_Squared | 0.2727 |
| 4 | Income_CreditScore_Interaction | 0.1429 |
| 5 | Savings_Account_Balance_EUR | 0.1132 |

#### Feature Selection Consensus (33 features selected by ≥2 methods)
- Credit score features dominate importance
- Demographic features (Age, Dependents, Employment Years)
- Financial features (Income, Debt, Savings)
- Interaction terms capture non-linear relationships

### Regression Task (Loan Amount)

| Metric | Before | After |
|--------|--------|-------|
| Original Features | 31 | - |
| Engineered Features | - | 48 |
| Total Features | 31 | 55 |
| Selected Features | - | 33 |
| Reduction | - | 40% |

#### Top Engineered Features Created
- `Loan_Amount_Log` - Log transformation for skewed target
- `Loan_Amount_Sqrt` - Square root transformation
- `Loan_to_Income_Scaled` - Loan amount relative to income
- `Income_CreditScore_Interaction` - Combined financial power score
- `Age_to_Income` - Lifecycle earnings ratio

#### Top Selected Features by Combined Importance
| Rank | Feature | Importance Score |
|------|---------|-----------------|
| 1 | Loan_Amount_Log | 0.6000 |
| 2 | Loan_Amount_Sqrt | 0.5000 |
| 3 | Loan_Amount_Requested_EUR | 0.4286 |
| 4 | Monthly_Income_EUR | 0.1875 |
| 5 | Income_CreditScore_Interaction | 0.1304 |

#### Highly Correlated Features Detected
- `Loan_Amount_Requested_EUR` ↔ `Approved_Loan_Amount_EUR` (correlation: 1.00)

## 🚀 CLI Commands

### Feature Engineering Pipeline

```bash
# Run complete feature engineering for all tasks
python -m src.cli.main features run

# Run for specific task only
python -m src.cli.main features run --task classification
python -m src.cli.main features run --task regression

# Run with custom random seed and feature count
python -m src.cli.main features run --seed 123 --n-features 25
```

### Feature Selection

```bash
# Select features using consensus method (default)
python -m src.cli.main features select --task classification

# Select using specific method
python -m src.cli.main features select --task regression --method mutual_info

# Select top 20 features
python -m src.cli.main features select --task classification --n-features 20
```

### Feature Importance Analysis

```bash
# Analyze feature importance for classification
python -m src.cli.main features importance --task classification

# Show top 15 features
python -m src.cli.main features importance --task regression --top 15

# Skip saving detailed results
python -m src.cli.main features importance --task classification --no-save
```

### View Results

```bash
# Display feature engineering status and results
python -m src.cli.main features info

# Validate feature engineering quality
python -m src.cli.main features validate --task classification
```

### Clean Artifacts

```bash
# Remove all feature engineering artifacts
python -m src.cli.main features clean
```

## 📁 Output Files

### Engineered Datasets (`data/processed/`)

| File | Description |
|------|-------------|
| `train_engineered.csv` | Classification engineered training set (56 features) |
| `validation_engineered.csv` | Classification engineered validation set |
| `test_engineered.csv` | Classification engineered test set |
| `train_reduced.csv` | Classification reduced set (33 selected features) |
| `validation_reduced.csv` | Classification reduced validation set |
| `test_reduced.csv` | Classification reduced test set |
| `train_regression_engineered.csv` | Regression engineered training set (55 features) |
| `test_regression_engineered.csv` | Regression engineered test set |
| `train_regression_reduced.csv` | Regression reduced set (33 selected features) |
| `test_regression_reduced.csv` | Regression reduced test set |
| `train_target.csv` | Classification target labels |
| `train_regression_target.csv` | Regression target values |

### Reports (`output/reports/features/`)

| File | Description |
|------|-------------|
| `feature_engineering_report_classification.txt` | Complete classification report |
| `feature_engineering_report_regression.txt` | Complete regression report |
| `classification_feature_selection_report.json` | Selection results (JSON) |
| `regression_feature_selection_report.json` | Selection results (JSON) |
| `random_forest_classification_feature_importance.csv` | Importance scores |
| `random_forest_regression_feature_importance.csv` | Importance scores |
| `classification_feature_scores.csv` | All selection method scores |
| `regression_feature_scores.csv` | All selection method scores |

## 📊 Feature Engineering Summary

### Classification Engineered Features (24 new features)

#### Ratio Features
- `Debt_to_Income_Ratio_Scaled`, `Debt_to_Income_Log`
- `Loan_to_Income_Scaled`, `Existing_Loan_to_Income`
- `Age_to_Income`

#### Interaction Features
- `Age_Employment_Interaction`
- `Income_CreditScore_Interaction`
- `Late_Payment_Loan_Interaction`
- `Dependents_Income_Ratio`

#### Polynomial Features
- `Age_Squared`, `Age_Cubed`
- `Credit_Score_Squared`
- `Loan_Amount_Log`, `Loan_Amount_Sqrt`

#### Binning Features
- `Age_Group`, `Income_Group`, `Credit_Score_Group`, `DTI_Group`

#### Risk Scores
- `Credit_Worthiness` - Normalized credit score
- `Combined_Risk_Score` - Composite risk metric
- `Financial_Burden_Score` - Debt + late payments
- `Payment_History_Score` - Payment reliability

### Regression Engineered Features (24 new features)

Similar to classification plus:
- Additional loan amount transformations
- Income-based ratios
- Credit score interactions

## 🎯 Selection Method Performance

### Classification Task

| Method | Features Selected | Top Features |
|--------|------------------|--------------|
| Mutual Info | 30 | Credit_Score_Squared, Internal_Credit_Score, Credit_Worthiness |
| F-Score | 30 | Age, Dependents, Employment_Years, Monthly_Income_EUR |
| Random Forest | 30 | Credit_Worthiness, Internal_Credit_Score, Credit_Score_Squared |
| **Consensus** | **33** | Features from ≥2 methods |

### Regression Task

| Method | Features Selected | Top Features |
|--------|------------------|--------------|
| Mutual Info | 30 | Loan_Amount_Requested_EUR, Loan_Amount_Sqrt, Loan_Amount_Log |
| F-Score | 30 | Age, Dependents, Monthly_Income_EUR, Property_Value_EUR |
| Random Forest | 30 | Loan_Amount_Sqrt, Loan_Amount_Requested_EUR, Loan_Amount_Log |
| **Consensus** | **33** | Features from ≥2 methods |

## 💡 Recommendations

### For Classification Task
- **Use reduced dataset** with 33 selected features for faster training
- **Top features**: Credit_Worthiness, Internal_Credit_Score, Credit_Score_Squared
- **Engineered features** significantly improved predictive power
- **Balance check**: Target is balanced (49.7% approval rate)

### For Regression Task
- **Use reduced dataset** with 33 selected features
- **Apply log transformation** to target variable (highly skewed)
- **Top features**: Loan_Amount_Log, Loan_Amount_Sqrt, Monthly_Income_EUR
- **Remove highly correlated features** (Loan_Amount_Requested_EUR → Approved_Loan_Amount_EUR)

### General Best Practices
1. **Feature Selection**: Use consensus method for robust results
2. **Validation**: Run `features validate --task [task]` to check quality
3. **Importance**: Analyze `features importance` to understand drivers
4. **Iterate**: Adjust `--n-features` parameter based on model performance

## 📦 Requirements

```txt
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
click>=8.1.0
```

## 🔄 Workflow Integration

```
Raw Data → Preprocessing → Feature Engineering → Model Training
                              ↓
                    ┌─────────┼─────────┐
                    ↓         ↓         ↓
              Engineering  Selection  Importance
              (72 features) (33 features) (Ranking)
```

---

**© 2024 German Credit Risk Suite | MIT License**