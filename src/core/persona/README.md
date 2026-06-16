# 👥 German Credit Risk Suite - Persona & Prediction Module

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-orange.svg)](https://xgboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-green.svg)](https://lightgbm.readthedocs.io/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-purple.svg)](https://catboost.ai/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Overview

The Persona & Prediction Module provides production-ready credit risk assessment with **persona-based customer profiles**, **automated model loading**, and **professional report generation**. It enables instant credit decisions with explainable AI capabilities.

| Feature | Description | Status |
|---------|-------------|--------|
| 👤 **Persona Management** | Predefined customer profiles with realistic credit attributes | ✅ |
| 🤖 **Auto Model Loading** | Automatically finds and loads the best trained model | ✅ |
| 📊 **Batch Predictions** | Process multiple customers simultaneously | ✅ |
| 📝 **Professional Reports** | Generate comprehensive TXT reports with recommendations | ✅ |
| 🎯 **Risk Assessment** | Multi-level risk classification with explanations | ✅ |
| 📈 **Feature Importance** | Global and local feature impact analysis | ✅ |

## 👥 Persona Customers

The module includes **4 predefined customer personas** representing different credit risk profiles:

| Customer ID | Credit Score | Rating | Risk Category | DTI Level | Late Payments | Income | Loan Requested |
|-------------|--------------|--------|---------------|-----------|---------------|--------|----------------|
| **CUST_001** | 720 | Good | Low Risk | Good (25%) | None | €5,000 | €25,000 |
| **CUST_002** | 580 | Fair | Medium-High Risk | Elevated (45%) | 3 | €2,500 | €15,000 |
| **CUST_003** | 810 | Excellent | Low Risk | Excellent (15%) | None | €8,000 | €50,000 |
| **CUST_004** | 650 | Fair | Medium-Low Risk | Good (35%) | 1 | €3,500 | €30,000 |

## 📊 Model Performance (Classification)

Based on the CatBoost model (best validation score: **0.7600**):

| Customer | Credit Rating | Prediction | Probability | Risk Level |
|----------|---------------|------------|-------------|------------|
| CUST_001 | Good (720) | ✅ APPROVED | 54.6% | MODERATE RISK |
| CUST_002 | Fair (580) | ✅ APPROVED | 52.1% | MODERATE RISK |
| CUST_003 | Excellent (810) | ✅ APPROVED | 54.6% | MODERATE RISK |
| CUST_004 | Fair (650) | ✅ APPROVED | 54.6% | MODERATE RISK |

**Batch Summary:**
- Total Applications: 4
- Approval Rate: 100%
- Average Probability: 53.95%

## 🚀 Quick Start

### Prerequisites

First, ensure you have completed the full pipeline:

```bash
# 1. Generate data
python -m src.cli.main generate quick both

# 2. Preprocess data
python -m src.cli.main preprocess run --task all

# 3. Run feature engineering (optional but recommended)
python -m src.cli.main features run --task all

# 4. Train models
python -m src.cli.main models train
```

### 1. List Available Personas

```bash
python -m src.cli.main persona list
```

**Output:**
```
================================================================================
👥 AVAILABLE PERSONA CUSTOMERS
================================================================================

📋 Customer Profiles:
----------------------------------------------------------------------

   👤 CUST_001:
      ├── Credit Score: 720 (Good)
      ├── Risk Category: Low Risk
      ├── DTI Level: Good
      ├── Late Payments: Excellent (No late payments)
      ├── Employment: Stable
      ├── Monthly Income: €5,000
      └── Loan Requested: €25,000

   👤 CUST_002:
      ├── Credit Score: 580 (Fair)
      ├── Risk Category: Medium-High Risk
      ├── DTI Level: Elevated
      ├── Late Payments: Moderate (3-4 late payments)
      ├── Employment: Moderately Stable
      ├── Monthly Income: €2,500
      └── Loan Requested: €15,000

   👤 CUST_003:
      ├── Credit Score: 810 (Excellent)
      ├── Risk Category: Low Risk
      ├── DTI Level: Excellent
      ├── Late Payments: Excellent (No late payments)
      ├── Employment: Very Stable
      ├── Monthly Income: €8,000
      └── Loan Requested: €50,000

   👤 CUST_004:
      ├── Credit Score: 650 (Fair)
      ├── Risk Category: Medium-Low Risk
      ├── DTI Level: Good
      ├── Late Payments: Minor (1-2 late payments)
      ├── Employment: Very Stable
      ├── Monthly Income: €3,500
      └── Loan Requested: €30,000
```

### 2. Predict for a Single Customer

```bash
# Predict for CUST_001 (classification default)
python -m src.cli.main persona predict CUST_001

# Predict with regression task
python -m src.cli.main persona predict CUST_001 --task regression

# Generate professional report for single customer
python -m src.cli.main persona predict CUST_001 --report

# Save report with custom filename
python -m src.cli.main persona predict CUST_001 --report --output my_customer_report.txt
```

**Output:**
```
================================================================================
🔮 PERSONA PREDICTION - CLASSIFICATION
================================================================================

🤖 Loading best model...
   ✅ Loaded: CATBOOST model

📊 Customer Profile:
   ├── Credit Score: 720 (Good)
   ├── Risk Category: Low Risk
   ├── DTI Level: Good
   ├── Late Payments: Excellent (No late payments)
   ├── Employment: Stable
   ├── Loan Burden: Moderate Burden
   ├── Monthly Income: €5,000
   ├── Credit Score: 720
   ├── Debt-to-Income: 25%
   ├── Late Payments (2Y): 0
   ├── Employment Years: 8
   └── Loan Requested: €25,000

🎯 DECISION:
   ✅ APPROVED
   Probability: 54.6%
   Risk Level: MODERATE RISK

💡 RECOMMENDATION:
   ⚠️ Review required - Consider higher interest rate or additional collateral

📝 EXPLANATION:
   Loan application APPROVED with 54.6% confidence based on credit profile.
```

### 3. Predict for All Customers (Batch)

```bash
# Process all personas at once
python -m src.cli.main persona predict all

# Generate professional report for all customers
python -m src.cli.main persona predict all --report

# Save report with custom filename
python -m src.cli.main persona predict all --report --output my_batch_report.txt
```

**Output:**
```
================================================================================
🔮 PERSONA PREDICTION - CLASSIFICATION
================================================================================

🤖 Loading best model...
   ✅ Loaded: CATBOOST model

📊 Processing 4 customers...

────────────────────────────────────────────────────────────
👤 CUST_001:
   Credit Score: 720 (Good)
   Risk Category: Low Risk
   Decision: ✅ APPROVED
   Probability: 54.6%
   Risk Level: MODERATE RISK

────────────────────────────────────────────────────────────
👤 CUST_002:
   Credit Score: 580 (Fair)
   Risk Category: Medium-High Risk
   Decision: ✅ APPROVED
   Probability: 52.1%
   Risk Level: MODERATE RISK

────────────────────────────────────────────────────────────
👤 CUST_003:
   Credit Score: 810 (Excellent)
   Risk Category: Low Risk
   Decision: ✅ APPROVED
   Probability: 54.6%
   Risk Level: MODERATE RISK

────────────────────────────────────────────────────────────
👤 CUST_004:
   Credit Score: 650 (Fair)
   Risk Category: Medium-Low Risk
   Decision: ✅ APPROVED
   Probability: 54.6%
   Risk Level: MODERATE RISK

────────────────────────────────────────────────────────────
📊 BATCH SUMMARY:
   Total: 4
   Approved: 4 (100.0%)
   Rejected: 0
   Avg Probability: 53.95%

📄 Professional report saved to: output/reports/persona/persona_batch_report_20260615_211425.txt
```

### 4. Generate Professional Dashboard Report

```bash
# Generate comprehensive dashboard for all personas
python -m src.cli.main persona professional-report

# For regression task
python -m src.cli.main persona professional-report --task regression

# Custom output filename
python -m src.cli.main persona professional-report --output my_dashboard.txt
```

**Output:**
```
================================================================================
📊 GENERATING PROFESSIONAL DASHBOARD REPORT
================================================================================

🤖 Loading best model...
   ✅ Loaded: CATBOOST model

📊 Processing 4 customers with SHAP analysis...

✅ Professional dashboard report generated successfully!
📄 Report saved to: output/reports/persona/professional_dashboard_classification_20260615_211430.txt
📊 Report size: 12.34 KB
```

## 📄 Professional Report Example

The generated report includes:

### Executive Summary
```
====================================================================================================
🏦 GERMAN CREDIT RISK SUITE - PROFESSIONAL DASHBOARD REPORT
====================================================================================================
Report Generated: 2026-06-15 21:14:30
Task Type: CLASSIFICATION
Model: CATBOOST
====================================================================================================

1. EXECUTIVE SUMMARY
------------------------------------------------------------
Total Applications Processed: 4
Approved: 4 (100.0%)
Rejected: 0 (0.0%)
Average Approval Probability: 53.95%

Risk Distribution:
   • MODERATE RISK: 4 (100.0%)
```

### Individual Customer Reports
```
────────────────────────────────────────────────────────────────────────────────
CUSTOMER 1: CUST_001
────────────────────────────────────────────────────────────────────────────────

📊 CREDIT PROFILE:
   • Credit Score: 720 (Good)
   • Risk Category: Low Risk
   • DTI Level: Good
   • Late Payments: Excellent (No late payments)
   • Employment Stability: Stable
   • Loan Burden: Moderate Burden

💰 FINANCIAL DETAILS:
   • Monthly Income: €5,000.00
   • Debt-to-Income Ratio: 25.0%
   • Late Payments (2Y): 0
   • Existing Loan: No
   • Employment Years: 8
   • Loan Requested: €25,000.00
   • Loan-to-Income Ratio: 5.0x

🎯 DECISION:
   ✅ APPROVED
   Probability: 54.6%
   Risk Level: MODERATE RISK

💡 RECOMMENDATION:
   ⚠️ Review required - Consider higher interest rate or additional collateral

📈 KEY FACTORS IMPACTING DECISION:
   ✓ Strong credit score (720) - Excellent
   ✓ Healthy DTI ratio (25.0%) - Good
   ✓ No late payment history - Excellent
   ✓ Stable employment (8 years) - Positive

🔧 ACTIONABLE RECOMMENDATIONS:
   • Maintain excellent credit behavior to qualify for better rates
   • Consider applying for higher loan amounts with improved terms
   • Keep monitoring credit score for future opportunities
```

### Global Feature Importance
```
4. MODEL PERFORMANCE SUMMARY
------------------------------------------------------------
Top 10 Global Feature Importance:
    1. Credit_Score_Squared                          37.108795
    2. Credit_Worthiness                             27.219166
    3. Internal_Credit_Score                         12.318598
    4. Years_At_Current_Address                      5.279437
    5. Loan_Amount_Sqrt                              4.209304
    6. Credit_Card_Utilization_pct                   2.317869
    7. Dependents                                    2.025723
    8. Checking_Account_Balance_EUR                  2.001690
    9. Age                                           1.886675
   10. Financial_Burden_Score                        1.512233
```

## 🎯 Risk Levels & Recommendations

| Risk Level | Probability Range | Recommendation |
|------------|------------------|----------------|
| **VERY LOW RISK** | ≥ 80% | ✅ Auto-approve with favorable terms (lower interest rate, higher amount) |
| **LOW RISK** | 60% - 79% | ✅ Approve loan with standard terms |
| **MODERATE RISK** | 40% - 59% | ⚠️ Review required - Consider higher interest rate or additional collateral |
| **HIGH RISK** | < 40% | ❌ Reject loan or require significant collateral and cosigner |

## 📋 Complete CLI Reference

### Persona Commands

| Command | Description |
|---------|-------------|
| `python -m src.cli.main persona list` | List all available persona customers |
| `python -m src.cli.main persona predict CUST_001` | Predict for a single customer |
| `python -m src.cli.main persona predict all` | Predict for all customers (batch) |
| `python -m src.cli.main persona predict all --report` | Batch prediction with professional report |
| `python -m src.cli.main persona professional-report` | Generate comprehensive dashboard |

### Command Options

| Option | Description | Example |
|--------|-------------|---------|
| `--task classification|regression` | Task type for prediction | `--task regression` |
| `--report` / `-r` | Generate professional report | `--report` |
| `--output` / `-o` | Custom output filename | `--output my_report.txt` |

### Info Commands

| Command | Description |
|---------|-------------|
| `python -m src.cli.main info personas` | Alias for `persona list` |
| `python -m src.cli.main info models` | List all trained models |
| `python -m src.cli.main info data` | Show dataset information |
| `python -m src.cli.main info splits` | Show data split details |
| `python -m src.cli.main info preprocessing` | Show preprocessing results |
| `python -m src.cli.main info features` | Show feature engineering status |

### Clean Commands

| Command | Description |
|---------|-------------|
| `python -m src.cli.main clean --persona-reports` | Remove persona prediction reports |
| `python -m src.cli.main clean --models` | Remove trained models |
| `python -m src.cli.main clean --all` | Remove all generated files |

## 📁 Output Structure

```
output/
├── reports/
│   ├── persona/                              # Persona-specific reports
│   │   ├── persona_batch_report_20260615_211425.txt
│   │   ├── professional_dashboard_classification_20260615_211430.txt
│   │   └── persona_CUST_001_20260615_211435.txt
│   ├── model_predictions/                    # Legacy prediction reports
│   │   └── prediction_report_20260615_211425.txt
│   └── models/                               # Model comparison reports
│       ├── model_comparison_report_classification.txt
│       ├── model_comparison_report_regression.txt
│       └── model_comparison_report_combined.txt
└── models/                                   # Trained models (auto-loaded)
    ├── catboost_classification/
    ├── xgboost_classification/
    ├── lightgbm_classification/
    ├── catboost_regression/
    ├── xgboost_regression/
    └── lightgbm_regression/
```

## 🔧 Advanced Usage Examples

### Python API

```python
from src.core.persona.model_client import ProfessionalModelClient
from src.core.persona.person import get_example_customer, get_all_example_customers

# Initialize client (auto-loads best model)
client = ProfessionalModelClient(task_type='classification')

# Get a single customer
customer = get_example_customer('CUST_001')

# Predict
result = client.predict_person(customer)

print(f"Decision: {'APPROVED' if result.prediction == 1 else 'REJECTED'}")
print(f"Probability: {result.probability:.1%}")
print(f"Risk Level: {result.risk_level}")
print(f"Recommendation: {result.recommendation}")

# Batch prediction for all customers
all_customers = get_all_example_customers()
results_df, summary = client.predict_batch_persons(all_customers)

print(f"\nBatch Summary:")
print(f"   Total: {summary.total_customers}")
print(f"   Approved: {summary.approved_count} ({summary.approval_rate:.1f}%)")
print(f"   Avg Probability: {summary.average_probability:.2%}")

# Generate professional report
report_path = client.generate_professional_report(predictions, summary)
print(f"Report saved to: {report_path}")
```

### Custom Customer Creation

```python
from src.core.persona.person import Person

# Create a custom customer
custom_customer = Person(
    customer_id='CUST_CUSTOM',
    age=40,
    monthly_income_eur=6000,
    internal_credit_score=700,
    credit_worthiness=0.72,
    credit_score_squared=490000,
    debt_to_income_ratio=30,
    num_late_payments_last_2y=0,
    has_existing_loan=0,
    employment_years=10,
    loan_amount_requested_eur=35000,
    loan_to_income_ratio=5.83,
    combined_risk_score=0.30,
    income_creditscore_interaction=42.0
)

# Predict for custom customer
result = client.predict_person(custom_customer)
print(f"Decision: {'APPROVED' if result.prediction == 1 else 'REJECTED'}")
```

## 💡 Key Insights from Current Model

Based on the CatBoost model predictions:

1. **All personas received APPROVAL** despite varying risk profiles
2. **Confidence scores are moderate** (52-55%), suggesting review recommended
3. **Most influential features:**
   - `Credit_Score_Squared` (37.1) - Highest impact
   - `Credit_Worthiness` (27.2)
   - `Internal_Credit_Score` (12.3)
   - `Years_At_Current_Address` (5.3)
   - `Loan_Amount_Sqrt` (4.2)

4. **Risk distribution:** All customers classified as MODERATE RISK

## 🛠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| `No trained model found` | Run `python -m src.cli.main models train` first |
| `Customer 'XXX' not found` | Use `persona list` to see available customers |
| matplotlib warnings | Install: `pip install matplotlib seaborn` (optional for reports) |
| SHAP not available | SHAP is disabled by default; reports work without it |
| Feature mismatch | Ensure data is preprocessed with `preprocess run` |
| Import errors | Ensure you're in the project root directory |

## 📊 Quick Reference Card

```bash
# Complete workflow
python -m src.cli.main generate quick both
python -m src.cli.main preprocess run --task all
python -m src.cli.main features run --task all
python -m src.cli.main models train

# Persona operations
python -m src.cli.main persona list                           # List all personas
python -m src.cli.main persona predict CUST_001               # Predict single
python -m src.cli.main persona predict all --report           # Batch with report
python -m src.cli.main persona professional-report            # Full dashboard

# View results
python -m src.cli.main info models                            # List trained models
python -m src.cli.main models report                          # Model comparison
cat output/reports/persona/professional_dashboard_*.txt       # View dashboard
```

---

## 🙏 Acknowledgments

Special thanks to the open-source community for providing excellent machine learning frameworks.

---

**© 2026 German Credit Risk Suite | MIT License**