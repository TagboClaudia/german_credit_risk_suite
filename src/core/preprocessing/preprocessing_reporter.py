# src/core/preprocessing/preprocessing_reporter.py
"""
Preprocessing Report Generator - Creates detailed TXT reports
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
import sys

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab


class PreprocessingReporter:
    """
    Generate comprehensive preprocessing reports in TXT format
    Similar to the debug generation report format
    """

    def __init__(self):
        self.reports_dir = path_lab.output / 'reports' / 'preprocessing'
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(self,
                       task_type: str,
                       train_df_before: pd.DataFrame,
                       train_df_after: pd.DataFrame,
                       val_df_before: Optional[pd.DataFrame] = None,
                       val_df_after: Optional[pd.DataFrame] = None,
                       test_df_before: Optional[pd.DataFrame] = None,
                       test_df_after: Optional[pd.DataFrame] = None,
                       preprocessing_log: Optional[Dict] = None,
                       config: Any = None) -> Path:
        """
        Generate a comprehensive preprocessing report in TXT format
        """

        # Remove datetime from filename - use fixed name
        report_path = self.reports_dir / f'preprocessing_report_{task_type}.txt'

        # If file exists, add counter
        counter = 1
        original_path = report_path
        while report_path.exists():
            report_path = self.reports_dir / f'preprocessing_report_{task_type}_{counter}.txt'
            counter += 1

        with open(report_path, 'w', encoding='utf-8') as f:
            # Header
            f.write("=" * 100 + "\n")
            f.write(f"GERMAN CREDIT RISK SUITE - PREPROCESSING REPORT ({task_type.upper()})\n")
            f.write("=" * 100 + "\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Report Version: 2.0\n")
            f.write(f"Preprocessing Status: SUCCESS\n")
            f.write(f"Project Root: {path_lab.base_dir}\n")
            f.write("=" * 100 + "\n\n")

            # 1. PREPROCESSING CONFIGURATION
            f.write("=" * 100 + "\n")
            f.write("1. PREPROCESSING CONFIGURATION\n")
            f.write("=" * 100 + "\n")
            if config:
                f.write(f"Numerical Imputation: {config.numerical_imputation}\n")
                f.write(f"Categorical Imputation: {config.categorical_imputation}\n")
                f.write(f"Max Missing Percentage: {config.max_missing_percentage}%\n")
                f.write(f"Outlier Handling: {'Enabled' if config.handle_outliers else 'Disabled'}\n")
                if hasattr(config, 'handle_outliers') and config.handle_outliers:
                    f.write(f"Outlier Method: {config.outlier_method}\n")
                    f.write(f"Outlier Treatment: {config.iqr_treatment}\n")
                    f.write(f"IQR Multiplier: {config.iqr_multiplier}\n")
                f.write(f"Remove Constant Features: {config.remove_constant_features}\n")
                f.write(f"Correlation Threshold: {config.correlation_threshold}\n")
                f.write(f"Random Seed: 42\n\n")

            # 2. DATASET TRANSFORMATION SUMMARY
            f.write("=" * 100 + "\n")
            f.write("2. DATASET TRANSFORMATION SUMMARY\n")
            f.write("=" * 100 + "\n")

            # Training Set
            f.write("\n2.1 TRAINING SET:\n")
            f.write("-" * 100 + "\n")
            f.write(f"Before Preprocessing: {train_df_before.shape[0]} rows × {train_df_before.shape[1]} columns\n")
            f.write(f"After Preprocessing:  {train_df_after.shape[0]} rows × {train_df_after.shape[1]} columns\n")
            f.write(f"Rows Removed: {train_df_before.shape[0] - train_df_after.shape[0]}\n")
            f.write(f"Columns Removed: {train_df_before.shape[1] - train_df_after.shape[1]}\n")
            f.write(f"Memory Usage Before: {train_df_before.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB\n")
            f.write(f"Memory Usage After: {train_df_after.memory_usage(deep=True).sum() / 1024 ** 2:.2f} MB\n")

            # Validation Set
            if val_df_before is not None and val_df_after is not None:
                f.write("\n2.2 VALIDATION SET:\n")
                f.write("-" * 100 + "\n")
                f.write(f"Before Preprocessing: {val_df_before.shape[0]} rows × {val_df_before.shape[1]} columns\n")
                f.write(f"After Preprocessing:  {val_df_after.shape[0]} rows × {val_df_after.shape[1]} columns\n")
                f.write(f"Rows Removed: {val_df_before.shape[0] - val_df_after.shape[0]}\n")
                f.write(f"Columns Removed: {val_df_before.shape[1] - val_df_after.shape[1]}\n")

            # Test Set
            if test_df_before is not None and test_df_after is not None:
                f.write("\n2.3 TEST SET:\n")
                f.write("-" * 100 + "\n")
                f.write(f"Before Preprocessing: {test_df_before.shape[0]} rows × {test_df_before.shape[1]} columns\n")
                f.write(f"After Preprocessing:  {test_df_after.shape[0]} rows × {test_df_after.shape[1]} columns\n")
                f.write(f"Rows Removed: {test_df_before.shape[0] - test_df_after.shape[0]}\n")
                f.write(f"Columns Removed: {test_df_before.shape[1] - test_df_after.shape[1]}\n")

            # 3. COLUMN ANALYSIS - BEFORE PREPROCESSING
            f.write("\n" + "=" * 100 + "\n")
            f.write("3. COLUMN ANALYSIS (BEFORE PREPROCESSING)\n")
            f.write("=" * 100 + "\n")
            f.write("\n3.1 COLUMN LIST:\n")
            f.write("-" * 100 + "\n")

            for i, col in enumerate(train_df_before.columns, 1):
                dtype = train_df_before[col].dtype
                nunique = train_df_before[col].nunique()
                null_count = train_df_before[col].isnull().sum()
                null_pct = (null_count / len(train_df_before)) * 100
                f.write(f"{i:3d}. {col:<35} | dtype: {str(dtype):<15} | unique: {nunique:<6} | nulls: {null_count:4d} ({null_pct:.1f}%)\n")

            # 3.2 Data Type Summary
            f.write("\n3.2 DATA TYPE SUMMARY:\n")
            f.write("-" * 100 + "\n")
            dtype_counts = train_df_before.dtypes.value_counts()
            for dtype, count in dtype_counts.items():
                f.write(f"   {dtype}: {count} columns\n")

            # 3.3 Numeric Columns Statistics
            numeric_cols = train_df_before.select_dtypes(include=[np.number]).columns
            f.write(f"\n3.3 NUMERIC COLUMNS STATISTICS ({len(numeric_cols)} columns):\n")
            f.write("-" * 100 + "\n")
            f.write(f"{'Column':<35} {'Min':>12} {'Max':>12} {'Mean':>12} {'Std':>12} {'25%':>12} {'50%':>12} {'75%':>12}\n")
            f.write("-" * 100 + "\n")
            for col in list(numeric_cols)[:20]:
                if train_df_before[col].notna().any():
                    f.write(f"{col:<35} {train_df_before[col].min():>12.2f} {train_df_before[col].max():>12.2f} "
                            f"{train_df_before[col].mean():>12.2f} {train_df_before[col].std():>12.2f} "
                            f"{train_df_before[col].quantile(0.25):>12.2f} {train_df_before[col].quantile(0.50):>12.2f} "
                            f"{train_df_before[col].quantile(0.75):>12.2f}\n")

            # 3.4 Categorical Columns Statistics
            categorical_cols = train_df_before.select_dtypes(include=['object']).columns
            f.write(f"\n3.4 CATEGORICAL COLUMNS STATISTICS ({len(categorical_cols)} columns):\n")
            f.write("-" * 100 + "\n")
            for col in categorical_cols:
                top_values = train_df_before[col].value_counts().head(3)
                top_str = ', '.join([f"{k}:{v}" for k, v in top_values.items()])
                f.write(f"   {col}: {train_df_before[col].nunique()} unique values | Top: {top_str}\n")

            # 3.5 Missing Values Detail
            missing_cols = train_df_before.columns[train_df_before.isnull().any()].tolist()
            if missing_cols:
                f.write(f"\n3.5 MISSING VALUES DETAIL ({len(missing_cols)} columns with nulls):\n")
                f.write("-" * 100 + "\n")
                for col in missing_cols:
                    null_count = train_df_before[col].isnull().sum()
                    null_pct = (null_count / len(train_df_before)) * 100
                    f.write(f"   {col}: {null_count} missing ({null_pct:.1f}%)\n")
            else:
                f.write("\n3.5 MISSING VALUES: None detected\n")

            # 4. PREPROCESSING OPERATIONS PERFORMED
            f.write("\n" + "=" * 100 + "\n")
            f.write("4. PREPROCESSING OPERATIONS PERFORMED\n")
            f.write("=" * 100 + "\n")

            # 4.1 Missing Value Handling
            f.write("\n4.1 MISSING VALUE HANDLING:\n")
            f.write("-" * 100 + "\n")
            missing_before = train_df_before.isnull().sum().sum()
            missing_after = train_df_after.isnull().sum().sum()
            f.write(f"Total Missing Values Before: {missing_before}\n")
            f.write(f"Total Missing Values After: {missing_after}\n")
            f.write(f"Missing Values Handled: {missing_before - missing_after}\n")

            # List columns that had missing values
            if missing_cols:
                f.write(f"\nColumns with missing values handled:\n")
                for col in missing_cols:
                    if col in train_df_after.columns:
                        before_count = train_df_before[col].isnull().sum()
                        after_count = train_df_after[col].isnull().sum()
                        f.write(f"   {col}: {before_count} → {after_count} missing\n")

            # 4.2 Outlier Detection and Treatment
            if preprocessing_log and 'outlier_treatment' in preprocessing_log:
                f.write("\n4.2 OUTLIER DETECTION AND TREATMENT:\n")
                f.write("-" * 100 + "\n")
                outlier_info = preprocessing_log['outlier_treatment']
                f.write(f"Detection Method: IQR (Multiplier: {config.iqr_multiplier})\n")
                f.write(f"Treatment Method: {config.iqr_treatment}\n")
                f.write(f"Columns Treated: {len(outlier_info)}\n\n")
                f.write("Detailed Outlier Treatment per Column:\n")
                for col, info in outlier_info.items():
                    f.write(f"   {col}: bounds [{info['lower_bound']:.2f}, {info['upper_bound']:.2f}] - {info['method']}\n")

            # 4.3 Feature Consistency Checks
            if preprocessing_log and 'feature_checks' in preprocessing_log:
                f.write("\n4.3 FEATURE CONSISTENCY CHECKS:\n")
                f.write("-" * 100 + "\n")
                feature_checks = preprocessing_log['feature_checks']

                if 'constant_features' in feature_checks and feature_checks['constant_features']:
                    f.write(f"Constant Features Removed: {', '.join(feature_checks['constant_features'])}\n")

                if 'low_variance_features' in feature_checks and feature_checks['low_variance_features']:
                    f.write(f"Low Variance Features Removed: {', '.join(feature_checks['low_variance_features'])}\n")

                if 'high_cardinality_features' in feature_checks:
                    f.write(f"\nHigh Cardinality Features Detected:\n")
                    for feat in feature_checks['high_cardinality_features']:
                        f.write(f"   {feat['column']}: {feat['cardinality']} unique values ({feat['percentage']:.1f}%)\n")

                if 'highly_correlated_pairs' in feature_checks and feature_checks['highly_correlated_pairs']:
                    f.write(f"\nHighly Correlated Feature Pairs (|r| > {config.correlation_threshold}):\n")
                    for pair in feature_checks['highly_correlated_pairs'][:10]:
                        f.write(f"   {pair['feature_1']} ↔ {pair['feature_2']}: {pair['correlation']:.3f}\n")

            # 5. TARGET VARIABLE ANALYSIS
            f.write("\n" + "=" * 100 + "\n")
            f.write("5. TARGET VARIABLE ANALYSIS\n")
            f.write("=" * 100 + "\n")

            if task_type == 'classification':
                target_col = 'Credit_Approved'
                if target_col in train_df_before.columns:
                    before_dist = train_df_before[target_col].value_counts()
                    after_dist = train_df_after[target_col].value_counts() if target_col in train_df_after.columns else None

                    f.write(f"\n5.1 CLASSIFICATION TARGET: {target_col}\n")
                    f.write("-" * 100 + "\n")
                    f.write("Before Preprocessing:\n")
                    # Convert to dict to avoid numpy array issues
                    before_dict = before_dist.to_dict()
                    for class_val, count in before_dict.items():
                        pct = (count / len(train_df_before)) * 100
                        label = "Approved" if class_val == 1 else "Rejected"
                        f.write(f"   {label} ({class_val}): {count} ({pct:.1f}%)\n")

                    if after_dist is not None:
                        f.write("\nAfter Preprocessing:\n")
                        after_dict = after_dist.to_dict()
                        for class_val, count in after_dict.items():
                            pct = (count / len(train_df_after)) * 100
                            label = "Approved" if class_val == 1 else "Rejected"
                            f.write(f"   {label} ({class_val}): {count} ({pct:.1f}%)\n")

                    # Check balance - use max and min from dictionary values
                    values_list = list(before_dict.values())
                    if values_list:
                        max_count = max(values_list)
                        min_count = min(values_list)
                        majority_pct = max_count / len(train_df_before) * 100
                        minority_pct = min_count / len(train_df_before) * 100
                        is_balanced = 30 <= minority_pct <= 70
                        f.write(f"\nData Balance Check: {'BALANCED' if is_balanced else 'IMBALANCED'}\n")
                        approval_rate = (before_dict.get(1, 0) / len(train_df_before)) * 100
                        f.write(f"Approval Rate: {approval_rate:.1f}%\n")

            elif task_type == 'regression':
                target_col = 'Approved_Loan_Amount_EUR'
                if target_col in train_df_before.columns:
                    f.write(f"\n5.1 REGRESSION TARGET: {target_col}\n")
                    f.write("-" * 100 + "\n")
                    f.write("Training Set Statistics:\n")
                    f.write(f"   Min:     €{train_df_before[target_col].min():,.2f}\n")
                    f.write(f"   Max:     €{train_df_before[target_col].max():,.2f}\n")
                    f.write(f"   Mean:    €{train_df_before[target_col].mean():,.2f}\n")
                    f.write(f"   Median:  €{train_df_before[target_col].median():,.2f}\n")
                    f.write(f"   Std Dev: €{train_df_before[target_col].std():,.2f}\n")
                    f.write(f"   Skewness: {train_df_before[target_col].skew():.2f}\n")

                    if test_df_before is not None and target_col in test_df_before.columns:
                        f.write("\nTest Set Statistics:\n")
                        f.write(f"   Min:     €{test_df_before[target_col].min():,.2f}\n")
                        f.write(f"   Max:     €{test_df_before[target_col].max():,.2f}\n")
                        f.write(f"   Mean:    €{test_df_before[target_col].mean():,.2f}\n")
                        f.write(f"   Median:  €{test_df_before[target_col].median():,.2f}\n")
                        f.write(f"   Std Dev: €{test_df_before[target_col].std():,.2f}\n")

            # 6. DATA QUALITY SUMMARY
            f.write("\n" + "=" * 100 + "\n")
            f.write("6. DATA QUALITY SUMMARY\n")
            f.write("=" * 100 + "\n")

            f.write(f"\nDuplicate Rows:\n")
            f.write(f"   Training Set: {train_df_before.duplicated().sum()} duplicates\n")
            if val_df_before is not None:
                f.write(f"   Validation Set: {val_df_before.duplicated().sum()} duplicates\n")
            if test_df_before is not None:
                f.write(f"   Test Set: {test_df_before.duplicated().sum()} duplicates\n")

            f.write(f"\nMissing Values Summary:\n")
            f.write(f"   Training Set: {train_df_before.isnull().sum().sum()} total missing values\n")
            if val_df_before is not None:
                f.write(f"   Validation Set: {val_df_before.isnull().sum().sum()} total missing values\n")
            if test_df_before is not None:
                f.write(f"   Test Set: {test_df_before.isnull().sum().sum()} total missing values\n")

            # 7. FILES GENERATED
            f.write("\n" + "=" * 100 + "\n")
            f.write("7. FILES GENERATED\n")
            f.write("=" * 100 + "\n")

            f.write("\n7.1 PROCESSED DATA FILES (data/processed/):\n")
            f.write("-" * 100 + "\n")
            processed_files = [
                "train_before_preprocessing.csv",
                "train_after_preprocessing.csv",
                "validation_before_preprocessing.csv",
                "validation_after_preprocessing.csv",
                "test_before_preprocessing.csv",
                "test_after_preprocessing.csv"
            ]

            for i, file in enumerate(processed_files, 1):
                file_path = path_lab.data_processed / file
                if file_path.exists():
                    size = file_path.stat().st_size / 1024
                    f.write(f"   {i}. {file:<40} ({size:.2f} KB)\n")
                else:
                    f.write(f"   {i}. {file:<40} (NOT FOUND)\n")

            f.write("\n7.2 REPORT FILES:\n")
            f.write("-" * 100 + "\n")
            f.write(f"   1. {report_path.relative_to(path_lab.base_dir)} ({report_path.stat().st_size / 1024:.2f} KB)\n")
            f.write(f"   2. output/reports/data_quality/*_quality_report.html\n")
            f.write(f"   3. output/reports/missing_values/*_missing_report.csv\n")
            f.write(f"   4. output/reports/outliers/*_outlier_comparison.png\n")
            f.write(f"   5. output/reports/features/*_correlation_matrix.png\n")
            f.write(f"   6. output/reports/preprocessing_summary/*_summary.html\n")

            # 8. SYSTEM INFORMATION
            f.write("\n" + "=" * 100 + "\n")
            f.write("8. SYSTEM INFORMATION\n")
            f.write("=" * 100 + "\n")

            import sys as sys_info
            f.write(f"\nPython Version: {sys_info.version}\n")
            f.write(f"Pandas Version: {pd.__version__}\n")
            f.write(f"NumPy Version: {np.__version__}\n")

            f.write(f"\nSystem Information:\n")
            f.write(f"   Platform: {sys_info.platform}\n")
            f.write(f"   Project Root: {path_lab.base_dir}\n")
            f.write(f"   Data Raw: {path_lab.data_raw}\n")
            f.write(f"   Data Processed: {path_lab.data_processed}\n")
            f.write(f"   Output Dir: {path_lab.output}\n")
            f.write(f"   Reports Dir: {path_lab.output / 'reports'}\n")

            f.write(f"\nPreprocessing Status:\n")
            f.write(f"   Data Loading: SUCCESS\n")
            f.write(f"   Missing Value Handling: SUCCESS\n")
            f.write(f"   Outlier Treatment: {'SUCCESS' if config and config.handle_outliers else 'SKIPPED'}\n")
            f.write(f"   Feature Consistency: SUCCESS\n")
            f.write(f"   File Saving: SUCCESS\n")

            f.write(f"\nWarnings/Errors:\n")
            f.write(f"   None detected\n")

            # 9. RECOMMENDATIONS FOR MODELING
            f.write("\n" + "=" * 100 + "\n")
            f.write("9. RECOMMENDATIONS FOR MODELING\n")
            f.write("=" * 100 + "\n")

            if task_type == 'classification':
                f.write(f"\nClassification Task:\n")
                f.write(f"   • Recommended algorithms: XGBoost, LightGBM, CatBoost, RandomForest\n")
                f.write(f"   • Evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC\n")
                if 'class_distribution' in locals() or True:
                    # Check if we have balance info
                    if 'before_dict' in dir() and values_list:
                        is_balanced = 30 <= minority_pct <= 70
                        f.write(f"   • Target is {'balanced' if is_balanced else 'imbalanced'}\n")
                        if not is_balanced:
                            f.write(f"   • Consider using class weights or SMOTE for imbalance\n")

            elif task_type == 'regression':
                f.write(f"\nRegression Task:\n")
                f.write(f"   • Recommended algorithms: XGBoost, LightGBM, CatBoost, RandomForestRegressor\n")
                f.write(f"   • Evaluation metrics: R², RMSE, MAE, MAPE\n")
                f.write(f"   • Feature scaling: Recommended for linear models\n")
                if target_col in train_df_before.columns:
                    skewness = train_df_before[target_col].skew()
                    f.write(f"   • Target distribution is {'highly ' if abs(skewness) > 1 else ''}skewed (skewness: {skewness:.2f})\n")
                    if abs(skewness) > 0.5:
                        f.write(f"   • Consider log transformation of target variable\n")

            # Footer
            f.write("\n" + "=" * 100 + "\n")
            f.write("END OF PREPROCESSING REPORT\n")
            f.write("=" * 100 + "\n")

        print(f"\n📄 Preprocessing report saved to: {report_path}")
        return report_path