# 🔧 German Credit Risk Suite - Preprocessing Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-black.svg)](https://github.com/psf/black)

## 📋 Overview

The preprocessing pipeline provides a comprehensive data cleaning and transformation system for credit risk datasets. It handles missing values, detects and treats outliers, performs feature consistency checks, and generates detailed reports for all preprocessing operations.

## 👥 Authors

| Author | Role | GitHub |
|--------|------|--------|
| **Guy M. Kaptue T.** | Lead Developer | [@GuyKaptue](https://github.com/GuyKaptue) |
| **Claudia Tagbo-Fotso** | Co-Developer | [@TagboClaudia](https://github.com/TagboClaudia) |

## ✨ Features

### 🔍 Data Quality Assessment
- Comprehensive data quality reports (HTML format)
- Duplicate detection and analysis
- Data type validation
- Invalid value detection
- Class distribution analysis for classification tasks
- Regression target statistics

### ❓ Missing Value Handling
- Numerical features: Mean, Median imputation
- Categorical features: Mode, Constant imputation
- Configurable maximum missing percentage threshold
- Automatic column dropping for high missing rates
- Missing value reports and visualizations

### 📊 Outlier Detection & Treatment
- **Detection Methods**: IQR, Z-Score
- **Treatment Strategies**: Winsorization, Capping, Removal
- Side-by-side before/after visualizations
- Detailed outlier treatment logs
- Configurable IQR multiplier (default: 1.5)

### 🔧 Feature Consistency Checks
- Constant feature detection
- Near-zero variance detection
- High cardinality detection
- Highly correlated feature detection
- VIF (Variance Inflation Factor) analysis (optional)

### 📁 Dataset Versioning
- Saves both before and after preprocessing datasets
- Separate files for train, validation, and test sets
- CSV format for easy integration

### 📝 Comprehensive Reporting
- Detailed TXT preprocessing reports
- HTML quality reports
- JSON summary files
- CSV reports for missing values and correlations
- Complete preprocessing logs

## 📊 Preprocessing Results Summary

### Classification Task (`Credit_Approved`)

| Metric | Before | After |
|--------|--------|-------|
| Training Set Shape | 700 × 33 | 700 × 33 |
| Validation Set Shape | 150 × 33 | 150 × 33 |
| Test Set Shape | 150 × 33 | 150 × 33 |
| Missing Values (Train) | 310 | 0 |
| Missing Values (Val) | 57 | 0 |
| Missing Values (Test) | 64 | 0 |
| Constant Features Removed | - | `Data_Split` |
| Outlier Columns Treated | - | 23 columns |

**Target Distribution (Balanced):**
- Approved: 49.7% (348 samples)
- Rejected: 50.3% (352 samples)

### Regression Task (`Approved_Loan_Amount_EUR`)

| Metric | Before | After |
|--------|--------|-------|
| Training Set Shape | 348 × 32 | 348 × 32 |
| Test Set Shape | 69 × 32 | 69 × 32 |
| Missing Values (Train) | 153 | 0 |
| Missing Values (Test) | 29 | 0 |
| Outlier Columns Treated | - | 23 columns |

**Target Statistics:**
- Min: €631.00 | Max: €100,874.00
- Mean: €14,494.38 | Median: €9,574.00
- Skewness: 2.72 (Highly Skewed)

**Highly Correlated Features Detected:**
- `Loan_Amount_Requested_EUR` ↔ `Approved_Loan_Amount_EUR` (correlation: 1.00)

### Time Series Task

| Metric | Value |
|--------|-------|
| Shape | 1,000 × 5 |
| Columns | Application_Date, Year, Month, Quarter, Season |
| Duplicates | 464 (expected for time-based data) |
| Missing Values | 0 |

## 🚀 Quick Start

### 1. Run Preprocessing for All Tasks

```bash
# Run preprocessing for ALL ML types (classification, regression, timeseries)
python -m src.cli.main preprocess run

# Run with custom random seed
python -m src.cli.main preprocess run --seed 123