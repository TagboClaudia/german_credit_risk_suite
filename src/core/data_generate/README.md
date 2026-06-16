# 🏦 German Credit Risk Suite - Data Generation Module

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-black.svg)](https://github.com/psf/black)

## 📋 Overview

The German Credit Risk Suite provides a comprehensive synthetic data generation system for credit risk assessment, supporting three ML task types:

| Task Type | Description | Target Variable |
|-----------|-------------|-----------------|
| 🎯 **Classification** | Credit approval prediction | `Credit_Approved` (Binary) |
| 📈 **Regression** | Loan amount prediction | `Approved_Loan_Amount_EUR` (Continuous) |
| ⏰ **Time Series** | Temporal pattern analysis | `Credit_Approved` over time |

## 👥 Authors

| Author | Role | GitHub |
|--------|------|--------|
| **Guy M. Kaptue T.** | Lead Developer | [@GuyKaptue](https://github.com/GuyKaptue) |
| **Claudia Tagbo-Fotso** | Co-Developer | [@TagboClaudia](https://github.com/TagboClaudia) |

## ✨ Data Generation Features

### 📊 Generated Dataset Characteristics

Based on the debug report, the generated datasets include:

| Feature | Value |
|---------|-------|
| 📦 Total Samples | 1,000 rows |
| 📐 ML Dataset Shape | 1,000 rows × 38 columns |
| ⏰ Time Series Dataset | 1,000 rows × 43 columns |
| ❓ Missing Values | 5% (configurable) |
| 🔄 Train/Val/Test Split | 70%/15%/15% |
| 🎲 Random Seed | 42 (reproducible) |

### 🏷️ Column Categories

#### 👤 Demographic Information
- Age (18-75 years)
- Gender (Male/Female)
- Marital Status (Single/Married/Divorced/Widowed)
- Dependents (0-4)

#### 💼 Employment & Financial
- Employment Years (0-50 years)
- Job Type (Unskilled/Skilled/Management/Self-Employed/Retired/Student)
- Monthly Income (€1,200 - €15,000)

#### 🏠 Housing & Assets
- Housing Type (Own/Rent/Free/Mortgage)
- Property Value (€50,000 - €1,000,000)
- Years at Current Address (1-30 years)

#### 💳 Banking & Credit History
- Existing Loan Status
- Credit Card Utilization (0-95%)
- Late Payments History
- Internal Credit Score (300-850)

#### 📝 Loan Application Details
- Loan Purpose (8 categories)
- Loan Duration (6-72 months)
- Proposed Interest Rate (3.5%-12.5%)

## 📁 Generated Files

### 💾 Raw Data Files (`data/raw/`)

| File | Description | Size |
|------|-------------|------|
| `german_credit_ml.csv` | Complete ML dataset (38 columns) | 188 KB |
| `german_credit_timeseries.csv` | Time series dataset (43 columns) | 215 KB |
| `german_credit_classification_train.csv` | Classification training set (700 samples) | 114 KB |
| `german_credit_classification_validation.csv` | Classification validation set (150 samples) | 26 KB |
| `german_credit_classification_test.csv` | Classification test set (150 samples) | 25 KB |
| `german_credit_regression_loan_train.csv` | Regression training set (348 samples) | 58 KB |
| `german_credit_regression_loan_test.csv` | Regression test set (69 samples) | 12 KB |

## 📊 Data Quality Summary

### ❓ Missing Values Distribution

| Column | Missing Count | Percentage |
|--------|---------------|------------|
| Employment_Years | 56 | 5.6% |
| Num_Late_Payments_Last_2Y | 56 | 5.6% |
| Credit_Card_Utilization_pct | 54 | 5.4% |
| Property_Value_EUR | 51 | 5.1% |
| Existing_Loan_Amount_EUR | 50 | 5.0% |
| Checking_Account_Balance_EUR | 45 | 4.5% |
| Savings_Account_Balance_EUR | 43 | 4.3% |
| Marital_Status | 31 | 3.1% |
| Job_Type | 27 | 2.7% |
| Housing_Type | 18 | 1.8% |

### 🎯 Target Variables

#### Classification Target (`Credit_Approved`)

| Split | Approved | Rejected | Balance |
|-------|----------|----------|---------|
| Training | 49.7% | 50.3% | ✅ Balanced |
| Validation | 52.7% | 47.3% | ✅ Balanced |
| Test | 46.0% | 54.0% | ✅ Balanced |

#### 📈 Regression Target (`Approved_Load_Amount_EUR`)

| Split | Min | Max | Mean | Median |
|-------|-----|-----|------|--------|
| Training | €668 | €100,874 | €14,494 | €9,574 |
| Test | €631 | €77,884 | €13,104 | €8,920 |

#### ⏰ Time Series Features

| Feature | Value |
|---------|-------|
| Date Range | 2024-06-11 to 2026-06-08 (2 years) |
| 🌸 Spring | 26.7% |
| ❄️ Winter | 25.7% |
| 🍂 Fall | 24.1% |
| ☀️ Summer | 23.5% |

## 🚀 Quick Start

### 1. Generate Complete Dataset

```bash
# Generate ML dataset (classification + regression)
python -m src.cli.main generate data --samples 1000

# Generate with time series
python -m src.cli.main generate data --timeseries --samples 1000

# Quick generation (ML + Time Series)
python -m src.cli.main generate quick both
```

### 2. View Dataset Information

```bash
# List all available datasets
python -m src.cli.main info data

# View data split information
python -m src.cli.main info splits

# Validate dataset quality
python -m src.cli.main validate
```

### 3. Generate Debug Report

```bash
# Generate comprehensive debug report
python -m src.cli.main report

# Save with custom filename
python -m src.cli.main report --output my_report.txt
```

### 4. Clean Generated Files

```bash
# Remove only split files
python -m src.cli.main clean --splits

# Remove all generated files
python -m src.cli.main clean --all
```

## 📖 Command Reference

### 🔧 Generate Commands

| Command | Description |
|---------|-------------|
| `generate data` | Generate dataset with custom parameters |
| `generate quick ml` | Quick ML dataset generation |
| `generate quick timeseries` | Quick time series generation |
| `generate quick both` | Generate both datasets |

### ℹ️ Info Commands

| Command | Description |
|---------|-------------|
| `info data` | Show dataset information |
| `info splits` | Show data split details |
| `info preprocessing` | Show preprocessing results |

### 🛠️ Other Commands

| Command | Description |
|---------|-------------|
| `validate` | Validate dataset quality |
| `report` | Generate debug report |
| `clean` | Clean generated files |

## 📈 Dataset Statistics Summary

### Numeric Columns Statistics (Top 20)

| Column | Min | Max | Mean | Std |
|--------|-----|-----|------|-----|
| Age | 18.00 | 74.00 | 46.25 | 16.29 |
| Monthly_Income_EUR | 1,200 | 15,000 | 3,212 | 2,333 |
| Property_Value_EUR | 50,000 | 1,000,000 | 178,293 | 171,673 |
| Internal_Credit_Score | 300 | 849 | 580 | 158 |
| Total_Debt_EUR | 37 | 531,756 | 59,187 | 64,915 |

### 🏷️ Categorical Columns

| Column | Unique Values | Top Category |
|--------|---------------|--------------|
| Gender | 2 | Male (71.5%) |
| Marital_Status | 4 | Single (43%) |
| Job_Type | 6 | Skilled (36%) |
| Housing_Type | 4 | Own (57.3%) |
| Loan_Purpose | 8 | Car (22.5%) |
| Branch_Code | 10 | BR005 (12.2%) |

## 📦 Requirements

```txt
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.2.0
click>=8.1.0
```

## 📁 Output Directory Structure

```
german_credit_risk_suite/
├── data/
│   ├── raw/           # Generated raw datasets
│   └── processed/     # Preprocessed datasets
├── output/
│   ├── reports/       # Quality reports and debug reports
│   ├── figures/       # EDA visualizations
│   ├── logs/          # Processing logs
│   └── models/        # Saved models and artifacts
└── src/
    ├── cli/           # Command-line interface
    └── core/          # Core modules
```

## 📝 Notes

- ✅ The dataset is **balanced** for classification (49.7% approval rate)
- ❓ Missing values are **intentionally introduced** at 5% ratio
- 🎲 Data splits are **reproducible** using random seed 42
- ⏰ Time series data covers **2 years** with seasonal patterns
- 📁 All generated files are saved using `path_lab` centralized path management

---

## 🙏 Acknowledgments

Special thanks to the open-source community for providing the excellent tools that made this project possible.

---

**© 2024 German Credit Risk Suite | MIT License**
