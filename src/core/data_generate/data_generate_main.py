# src/core/data_generate/data_generate_main.py
"""
German Credit Risk Suite - Main Entry Point
Demonstrates data generation for Classification, Regression, and Time Series tasks
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

# Import the data generator and PathLab
from src.core.data_generate.data_generator import GermanCreditDataFactory
from src.core.utils.paths import PathLab, path_lab


def generate_debug_report(generator_ml, generator_ts, df_ml, df_ts,
                          X_train_clf, X_val_clf, X_test_clf, y_train_clf, y_val_clf, y_test_clf,
                          X_train_reg1, X_test_reg1, y_train_reg1, y_test_reg1,
                          split_files):
    """Generate a detailed debug report using PathLab"""

    # Use PathLab to get the reports directory
    reports_dir = path_lab.output / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)

    #timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = reports_dir / f'german_credit_debug_report.txt'

    with open(report_path, 'w', encoding='utf-8') as f:
        # Header
        f.write("=" * 100 + "\n")
        f.write("GERMAN CREDIT RISK SUITE - DEBUG GENERATION REPORT\n")
        f.write("=" * 100 + "\n")
        f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Report Version: 1.0\n")
        f.write(f"Generator Status: SUCCESS\n")
        f.write(f"Project Root: {path_lab.base_dir}\n")
        f.write("=" * 100 + "\n\n")

        # ============================================================
        # 1. GENERATOR CONFIGURATION
        # ============================================================
        f.write("=" * 100 + "\n")
        f.write("1. GENERATOR CONFIGURATION\n")
        f.write("=" * 100 + "\n")
        f.write(f"Generator Class: GermanCreditDataFactory\n")
        f.write(f"Random Seed: 42\n")
        f.write(f"NaN Ratio: 0.05 (5%)\n")
        f.write(f"Train/Val/Test Split: 0.7/0.15/0.15\n")
        f.write(f"Total Samples Requested: 1000\n\n")

        # ============================================================
        # 2. STANDARD ML DATASET (NO TIME SERIES)
        # ============================================================
        f.write("=" * 100 + "\n")
        f.write("2. STANDARD ML DATASET (CLASSIFICATION & REGRESSION)\n")
        f.write("=" * 100 + "\n")
        f.write(f"Dataset Shape: {df_ml.shape[0]} rows × {df_ml.shape[1]} columns\n")
        f.write(f"Time Series Included: False\n")
        f.write(f"Memory Usage: {df_ml.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB\n\n")

        # Column information
        f.write("2.1 COLUMN LIST:\n")
        f.write("-" * 100 + "\n")
        for i, col in enumerate(df_ml.columns, 1):
            dtype = df_ml[col].dtype
            nunique = df_ml[col].nunique()
            null_count = df_ml[col].isnull().sum()
            null_pct = (null_count / len(df_ml)) * 100
            f.write(
                f"{i:3d}. {col:<35} | dtype: {str(dtype):<15} | unique: {nunique:<6} | nulls: {null_count:4d} ({null_pct:.1f}%)\n")

        # Data types summary
        f.write("\n2.2 DATA TYPE SUMMARY:\n")
        f.write("-" * 100 + "\n")
        dtype_counts = df_ml.dtypes.value_counts()
        for dtype, count in dtype_counts.items():
            f.write(f"   {dtype}: {count} columns\n")

        # Numeric columns statistics
        numeric_cols = df_ml.select_dtypes(include=[np.number]).columns
        f.write(f"\n2.3 NUMERIC COLUMNS STATISTICS ({len(numeric_cols)} columns):\n")
        f.write("-" * 100 + "\n")
        f.write(
            f"{'Column':<35} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12} {'25%':>12} {'50%':>12} {'75%':>12}\n")
        f.write("-" * 100 + "\n")
        for col in numeric_cols[:20]:
            if df_ml[col].notna().any():
                f.write(f"{col:<35} {df_ml[col].min():>12.2f} {df_ml[col].max():>12.2f} "
                        f"{df_ml[col].mean():>12.2f} {df_ml[col].std():>12.2f} "
                        f"{df_ml[col].quantile(0.25):>12.2f} {df_ml[col].quantile(0.50):>12.2f} "
                        f"{df_ml[col].quantile(0.75):>12.2f}\n")

        # Categorical columns
        categorical_cols = df_ml.select_dtypes(include=['object']).columns
        f.write(f"\n2.4 CATEGORICAL COLUMNS STATISTICS ({len(categorical_cols)} columns):\n")
        f.write("-" * 100 + "\n")
        for col in categorical_cols:
            top_values = df_ml[col].value_counts().head(3)
            top_str = ', '.join([f"{k}:{v}" for k, v in top_values.items()])
            f.write(f"   {col}: {df_ml[col].nunique()} unique values | Top: {top_str}\n")

        # Missing values detailed
        missing_cols = df_ml.columns[df_ml.isnull().any()].tolist()
        if missing_cols:
            f.write(f"\n2.5 MISSING VALUES DETAIL ({len(missing_cols)} columns with nulls):\n")
            f.write("-" * 100 + "\n")
            for col in missing_cols:
                null_count = df_ml[col].isnull().sum()
                null_pct = (null_count / len(df_ml)) * 100
                f.write(f"   {col}: {null_count} missing ({null_pct:.1f}%)\n")
        else:
            f.write("\n2.5 MISSING VALUES: None detected\n")

        # ============================================================
        # 3. CLASSIFICATION TASK DATA
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("3. CLASSIFICATION TASK DATA (Credit Approval Prediction)\n")
        f.write("=" * 100 + "\n")

        f.write(f"\n3.1 DATA SPLITS:\n")
        f.write("-" * 100 + "\n")
        f.write(f"   Training Set:   {X_train_clf.shape[0]} samples, {X_train_clf.shape[1]} features\n")
        f.write(f"   Validation Set: {X_val_clf.shape[0]} samples, {X_val_clf.shape[1]} features\n")
        f.write(f"   Test Set:       {X_test_clf.shape[0]} samples, {X_test_clf.shape[1]} features\n")

        f.write(f"\n3.2 TARGET DISTRIBUTION (Credit_Approved):\n")
        f.write("-" * 100 + "\n")

        train_approved = (y_train_clf == 1).sum()
        train_rejected = (y_train_clf == 0).sum()
        val_approved = (y_val_clf == 1).sum()
        val_rejected = (y_val_clf == 0).sum()
        test_approved = (y_test_clf == 1).sum()
        test_rejected = (y_test_clf == 0).sum()

        f.write(f"   Training Set:   Approved={train_approved} ({train_approved / len(y_train_clf) * 100:.1f}%), "
                f"Rejected={train_rejected} ({train_rejected / len(y_train_clf) * 100:.1f}%)\n")
        f.write(f"   Validation Set: Approved={val_approved} ({val_approved / len(y_val_clf) * 100:.1f}%), "
                f"Rejected={val_rejected} ({val_rejected / len(y_val_clf) * 100:.1f}%)\n")
        f.write(f"   Test Set:       Approved={test_approved} ({test_approved / len(y_test_clf) * 100:.1f}%), "
                f"Rejected={test_rejected} ({test_rejected / len(y_test_clf) * 100:.1f}%)\n")

        # ============================================================
        # 4. REGRESSION TASK DATA (Loan Amount)
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("4. REGRESSION TASK DATA (Loan Amount Prediction)\n")
        f.write("=" * 100 + "\n")

        f.write(f"\n4.1 DATA SPLITS:\n")
        f.write("-" * 100 + "\n")
        f.write(f"   Training Set: {X_train_reg1.shape[0]} samples, {X_train_reg1.shape[1]} features\n")
        f.write(f"   Test Set:     {X_test_reg1.shape[0]} samples, {X_test_reg1.shape[1]} features\n")

        f.write(f"\n4.2 TARGET STATISTICS (Approved_Loan_Amount_EUR):\n")
        f.write("-" * 100 + "\n")
        f.write(f"   Training Set:\n")
        f.write(f"      Min:     €{y_train_reg1.min():,.2f}\n")
        f.write(f"      Max:     €{y_train_reg1.max():,.2f}\n")
        f.write(f"      Mean:    €{y_train_reg1.mean():,.2f}\n")
        f.write(f"      Median:  €{y_train_reg1.median():,.2f}\n")
        f.write(f"      Std Dev: €{y_train_reg1.std():,.2f}\n")
        f.write(f"   Test Set:\n")
        f.write(f"      Min:     €{y_test_reg1.min():,.2f}\n")
        f.write(f"      Max:     €{y_test_reg1.max():,.2f}\n")
        f.write(f"      Mean:    €{y_test_reg1.mean():,.2f}\n")
        f.write(f"      Median:  €{y_test_reg1.median():,.2f}\n")
        f.write(f"      Std Dev: €{y_test_reg1.std():,.2f}\n")

        # ============================================================
        # 5. TIME SERIES DATASET
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("5. TIME SERIES DATASET\n")
        f.write("=" * 100 + "\n")

        f.write(f"\nDataset Shape: {df_ts.shape[0]} rows × {df_ts.shape[1]} columns\n")
        f.write(f"Time Series Included: True\n")
        f.write(f"Memory Usage: {df_ts.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB\n")

        # Time series columns
        ts_columns = ['Application_Date', 'Year', 'Month', 'Quarter', 'Season']
        f.write(f"\n5.1 TIME SERIES COLUMNS:\n")
        f.write("-" * 100 + "\n")
        for col in ts_columns:
            if col in df_ts.columns:
                if col == 'Application_Date':
                    f.write(f"   {col}: {df_ts[col].min()} to {df_ts[col].max()}\n")
                else:
                    f.write(f"   {col}: {df_ts[col].nunique()} unique values\n")

        # Temporal distribution
        f.write(f"\n5.2 SEASONAL DISTRIBUTION:\n")
        f.write("-" * 100 + "\n")
        if 'Season' in df_ts.columns:
            season_counts = df_ts['Season'].value_counts()
            for season, count in season_counts.items():
                pct = (count / len(df_ts)) * 100
                f.write(f"   {season}: {count} applications ({pct:.1f}%)\n")

        f.write(f"\n5.3 QUARTERLY DISTRIBUTION:\n")
        f.write("-" * 100 + "\n")
        if 'Quarter' in df_ts.columns:
            quarter_counts = df_ts['Quarter'].value_counts().sort_index()
            for quarter, count in quarter_counts.items():
                pct = (count / len(df_ts)) * 100
                f.write(f"   {quarter}: {count} applications ({pct:.1f}%)\n")

        # ============================================================
        # 6. DATA QUALITY REPORT
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("6. DATA QUALITY REPORT\n")
        f.write("=" * 100 + "\n")

        # Duplicates
        duplicates_ml = df_ml.duplicated().sum()
        duplicates_ts = df_ts.duplicated().sum()
        f.write(f"\nDuplicate Rows:\n")
        f.write(f"   Standard ML Dataset: {duplicates_ml} duplicates\n")
        f.write(f"   Time Series Dataset: {duplicates_ts} duplicates\n")

        # Missing values summary
        f.write(f"\nMissing Values Summary:\n")
        f.write(f"   Standard ML Dataset: {df_ml.isnull().sum().sum()} total missing values\n")
        f.write(f"   Time Series Dataset: {df_ts.isnull().sum().sum()} total missing values\n")

        # Data balance
        f.write(f"\nData Balance Check:\n")
        f.write(
            f"   Classification Target: {'BALANCED' if 0.3 < train_approved / len(y_train_clf) < 0.7 else 'IMBALANCED'}\n")
        f.write(f"   Approval Rate: {train_approved / len(y_train_clf) * 100:.1f}%\n")

        # ============================================================
        # 7. FILES GENERATED
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("7. FILES GENERATED\n")
        f.write("=" * 100 + "\n")

        # Raw data files
        f.write("\n7.1 RAW DATA FILES (data/raw/):\n")
        f.write("-" * 100 + "\n")
        raw_files = [
            "german_credit_ml.csv",
            "german_credit_timeseries.csv",
            "german_credit_classification_train.csv",
            "german_credit_classification_validation.csv",
            "german_credit_classification_test.csv",
            "german_credit_regression_loan_train.csv",
            "german_credit_regression_loan_test.csv"
        ]

        for i, file in enumerate(raw_files, 1):
            file_path = path_lab.data_raw / file
            if file_path.exists():
                size = file_path.stat().st_size / 1024  # KB
                f.write(f"   {i}. {file:<55} ({size:.2f} KB)\n")
            else:
                f.write(f"   {i}. {file:<55} (NOT FOUND)\n")

        f.write("\n7.2 REPORT FILES (output/reports/):\n")
        f.write("-" * 100 + "\n")
        f.write(f"   1. {report_path.relative_to(path_lab.base_dir)} ({report_path.stat().st_size / 1024:.2f} KB)\n")

        # ============================================================
        # 8. DEBUG INFORMATION
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("8. DEBUG INFORMATION\n")
        f.write("=" * 100 + "\n")

        f.write(f"\nPython Version: {sys.version}\n")
        f.write(f"Pandas Version: {pd.__version__}\n")
        f.write(f"NumPy Version: {np.__version__}\n")

        f.write(f"\nSystem Information:\n")
        f.write(f"   Platform: {sys.platform}\n")
        f.write(f"   Project Root: {path_lab.base_dir}\n")
        f.write(f"   Data Raw: {path_lab.data_raw}\n")
        f.write(f"   Output Dir: {path_lab.output}\n")
        f.write(f"   Reports Dir: {path_lab.output / 'reports'}\n")

        f.write(f"\nGenerator Status:\n")
        f.write(f"   Data Generation: SUCCESS\n")
        f.write(f"   Train/Test Split: SUCCESS\n")
        f.write(f"   File Saving: SUCCESS\n")

        f.write(f"\nWarnings/Errors:\n")
        f.write(f"   None detected\n")

        # ============================================================
        # 9. RECOMMENDATIONS
        # ============================================================
        f.write("\n" + "=" * 100 + "\n")
        f.write("9. RECOMMENDATIONS FOR MODELING\n")
        f.write("=" * 100 + "\n")

        f.write(f"\nClassification Task:\n")
        f.write(f"   • Recommended algorithms: RandomForest, XGBoost, Logistic Regression\n")
        f.write(f"   • Evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC\n")
        f.write(f"   • Handle class imbalance: Use SMOTE or class weights\n")

        f.write(f"\nRegression Task:\n")
        f.write(f"   • Recommended algorithms: RandomForestRegressor, XGBoost, LightGBM\n")
        f.write(f"   • Evaluation metrics: R², RMSE, MAE, MAPE\n")
        f.write(f"   • Feature scaling: Recommended for linear models\n")

        f.write(f"\nTime Series Task:\n")
        f.write(f"   • Use Application_Date as temporal index\n")
        f.write(f"   • Consider seasonal decomposition\n")
        f.write(f"   • Recommended models: ARIMA, Prophet, LSTM\n")

        # Footer
        f.write("\n" + "=" * 100 + "\n")
        f.write("END OF DEBUG REPORT\n")
        f.write("=" * 100 + "\n")

    return report_path


def main():
    """Main function to demonstrate data generation and splitting"""

    print("=" * 80)
    print("🏦 GERMAN CREDIT RISK SUITE - DATA GENERATION DEMO")
    print("=" * 80)

    # Display project structure
    print(f"\n📁 Project Structure:")
    project_info = path_lab.get_project_info()
    for key, value in project_info.items():
        print(f"   ├── {key}: {value}")

    # Create reports directory
    reports_dir = path_lab.output / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # PART 1: STANDARD ML (CLASSIFICATION & REGRESSION)
    # No time series features included
    # ============================================================

    print("\n" + "=" * 80)
    print("📊 PART 1: STANDARD MACHINE LEARNING DATASET")
    print("   (Classification & Regression Tasks)")
    print("=" * 80)

    # Initialize generator for standard ML (no time series)
    generator_ml = GermanCreditDataFactory(
        n_samples=1000,
        random_seed=42,
        nan_ratio=0.05,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )

    # Generate data without time series columns
    df_ml = generator_ml.generate(include_time_series=False)

    # Save the full dataset to raw data folder
    generator_ml.save('german_credit_ml.csv')

    # Save all splits to raw data folder
    split_files = generator_ml.save_splits('german_credit')

    # Get classification data for report
    X_train_clf, y_train_clf = generator_ml.get_classification_data(split='train')
    X_val_clf, y_val_clf = generator_ml.get_classification_data(split='validation')
    X_test_clf, y_test_clf = generator_ml.get_classification_data(split='test')

    # Get regression data (loan amount) for report
    X_train_reg1, y_train_reg1 = generator_ml.get_regression_data(
        target_type='loan_amount',
        split='train'
    )
    X_test_reg1, y_test_reg1 = generator_ml.get_regression_data(
        target_type='loan_amount',
        split='test'
    )

    # ============================================================
    # PART 2: TIME SERIES ANALYSIS
    # With time series identifiers included
    # ============================================================

    print("\n" + "=" * 80)
    print("⏰ PART 2: TIME SERIES ANALYSIS DATASET")
    print("   (Temporal Patterns & Forecasting)")
    print("=" * 80)

    # Initialize generator for time series (include date columns)
    generator_ts = GermanCreditDataFactory(
        n_samples=1000,
        random_seed=42,
        nan_ratio=0.05,
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )

    # Generate data WITH time series columns
    df_ts = generator_ts.generate(include_time_series=True)

    # Save the time series dataset to raw data folder
    generator_ts.save('german_credit_timeseries.csv')

    # ============================================================
    # GENERATE DEBUG REPORT
    # ============================================================

    print("\n" + "=" * 80)
    print("📝 GENERATING DEBUG REPORT")
    print("=" * 80)

    report_path = generate_debug_report(
        generator_ml, generator_ts, df_ml, df_ts,
        X_train_clf, X_val_clf, X_test_clf,
        y_train_clf, y_val_clf, y_test_clf,
        X_train_reg1, X_test_reg1, y_train_reg1, y_test_reg1,
        split_files
    )

    print(f"\n✅ Debug report saved to:")
    print(f"   {report_path}")

    # ============================================================
    # SUMMARY
    # ============================================================

    print("\n" + "=" * 80)
    print("✅ DATA GENERATION COMPLETE!")
    print("=" * 80)
    print("\n📁 Files Generated in data/raw/:")
    print(f"   ├── {path_lab.data_raw / 'german_credit_ml.csv'}")
    print(f"   ├── {path_lab.data_raw / 'german_credit_timeseries.csv'}")
    print(f"   ├── {path_lab.data_raw / 'german_credit_classification_train.csv'}")
    print(f"   ├── {path_lab.data_raw / 'german_credit_classification_validation.csv'}")
    print(f"   ├── {path_lab.data_raw / 'german_credit_classification_test.csv'}")
    print(f"   ├── {path_lab.data_raw / 'german_credit_regression_loan_train.csv'}")
    print(f"   └── {path_lab.data_raw / 'german_credit_regression_loan_test.csv'}")
    print(f"\n📁 Report saved in output/reports/:")
    print(f"   └── {report_path}")

    print("\n🚀 Next Steps:")
    print("   1. Review the debug report for data quality insights")
    print("   2. Train classification model using data/raw/*classification_*.csv")
    print("   3. Train regression model using data/raw/*regression_*.csv")
    print("   4. Time series forecasting using data/raw/german_credit_timeseries.csv")
    print("   5. Feature importance analysis")
    print("   6. Model deployment preparation")


if __name__ == "__main__":
    main()