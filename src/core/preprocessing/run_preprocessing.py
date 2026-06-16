# src/core/preprocessing/run_preprocessing.py
"""
Script to run the preprocessing pipeline on German Credit Risk data
"""

# Set matplotlib backend before any imports
import os
os.environ['MPLBACKEND'] = 'Agg'

import pandas as pd
import sys
from pathlib import Path
import argparse
from typing import Dict, Any

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.processing.loader import DataLoader
from src.core.preprocessing.preprocessing_pipeline import PreprocessingPipeline, PreprocessingConfig
from src.core.preprocessing.preprocessing_reporter import PreprocessingReporter
from src.core.utils.paths import path_lab


def run_preprocessing_pipeline(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame = None,
    test_df: pd.DataFrame = None,
    task_type: str = 'classification',
    target_col: str = 'Credit_Approved',
    random_seed: int = 42
) -> dict:
    """
    Run preprocessing pipeline on datasets
    """
    print("=" * 80)
    print(f"🏦 GERMAN CREDIT RISK - PREPROCESSING PIPELINE ({task_type.upper()})")
    print("=" * 80)

    print(f"\n📊 Dataset shapes:")  # noqa: F541
    print(f"   Train: {train_df.shape}")
    if val_df is not None:
        print(f"   Validation: {val_df.shape}")
    if test_df is not None:
        print(f"   Test: {test_df.shape}")

    # Define columns to exclude based on task type
    exclude_columns = ['Customer_ID', 'Application_Date', 'Data_Split',
                      'Risk_Category', 'Risk_Score_Numeric', 'Loan_Advisor_ID']

    if task_type == 'classification':
        exclude_columns.extend(['Approved_Loan_Amount_EUR', 'Final_Interest_Rate_pct', 'Predicted_Score_Change'])
    elif task_type == 'regression':
        exclude_columns.extend(['Credit_Approved', 'Final_Interest_Rate_pct', 'Predicted_Score_Change'])

    # Configure preprocessing
    config = PreprocessingConfig(
        numerical_imputation='median',
        categorical_imputation='mode',
        max_missing_percentage=50.0,
        handle_outliers=True,
        outlier_method='iqr',
        iqr_multiplier=1.5,
        iqr_treatment='winsorize',
        remove_constant_features=True,
        variance_threshold=0.01,
        correlation_threshold=0.95,
        max_cardinality=50,
        calculate_vif=False,
        exclude_target=True,
        exclude_columns=exclude_columns,
        target_col=target_col
    )

    # Save before preprocessing dataframes for report
    train_df_before = train_df.copy()
    val_df_before = val_df.copy() if val_df is not None else None
    test_df_before = test_df.copy() if test_df is not None else None

    # Run pipeline
    pipeline = PreprocessingPipeline(config, random_seed=random_seed)

    results = pipeline.fit_transform(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df
    )

    # Generate comprehensive preprocessing report
    reporter = PreprocessingReporter()
    report_path = reporter.generate_report(
        task_type=task_type,
        train_df_before=train_df_before,
        train_df_after=results['train'],
        val_df_before=val_df_before,
        val_df_after=results.get('validation'),
        test_df_before=test_df_before,
        test_df_after=results.get('test'),
        preprocessing_log=pipeline.preprocessing_log,
        config=config
    )

    results['report_path'] = report_path

    print("\n" + "=" * 80)
    print(f"✅ PREPROCESSING COMPLETE FOR {task_type.upper()}!")
    print("=" * 80)
    print("\n📁 Output files saved to:")
    print(f"   Processed data: {path_lab.data_processed}/")
    print(f"   Reports: {path_lab.output}/reports/")
    print(f"   Logs: {path_lab.output}/logs/preprocessing/")
    print(f"   Artifacts: {path_lab.output_models}/preprocessing/")
    print(f"\n📄 Preprocessing Report: {report_path}")

    return results


def run_classification_preprocessing(random_seed: int = 42) -> dict:
    """Run preprocessing for classification task"""
    loader = DataLoader(random_seed=random_seed)

    print("\n📂 Loading classification datasets...")
    X_train, y_train = loader.load_classification_data(split='train')
    X_val, y_val = loader.load_classification_data(split='validation')
    X_test, y_test = loader.load_classification_data(split='test')

    train_df = X_train.copy()
    train_df['Credit_Approved'] = y_train

    val_df = X_val.copy()
    val_df['Credit_Approved'] = y_val

    test_df = X_test.copy()
    test_df['Credit_Approved'] = y_test

    return run_preprocessing_pipeline(
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        task_type='classification',
        target_col='Credit_Approved',
        random_seed=random_seed
    )


def run_regression_preprocessing(random_seed: int = 42) -> dict:
    """Run preprocessing for regression task"""
    loader = DataLoader(random_seed=random_seed)

    print("\n📂 Loading regression datasets...")
    X_train, y_train = loader.load_regression_data(
        target_type='loan_amount',
        split='train'
    )
    X_test, y_test = loader.load_regression_data(
        target_type='loan_amount',
        split='test'
    )

    train_df = X_train.copy()
    train_df['Approved_Loan_Amount_EUR'] = y_train

    test_df = X_test.copy()
    test_df['Approved_Loan_Amount_EUR'] = y_test

    return run_preprocessing_pipeline(
        train_df=train_df,
        val_df=None,
        test_df=test_df,
        task_type='regression',
        target_col='Approved_Loan_Amount_EUR',
        random_seed=random_seed
    )


def run_timeseries_preprocessing(random_seed: int = 42) -> dict:
    """Run preprocessing for time series task"""
    loader = DataLoader(random_seed=random_seed)

    print("\n📂 Loading time series datasets...")
    ts_data = loader.load_timeseries_data()

    train_df = ts_data.copy()

    from src.core.preprocessing.utils import save_dataframe
    save_dataframe(train_df, path_lab.data_processed, 'timeseries_processed.csv')

    print(f"   Time series data shape: {train_df.shape}")

    # Generate a simple report for time series
    reporter = PreprocessingReporter()

    # Create a simple config for time series
    class SimpleConfig:
        def __init__(self):
            self.numerical_imputation = 'median'
            self.categorical_imputation = 'mode'
            self.max_missing_percentage = 50.0
            self.handle_outliers = False
            self.outlier_method = 'iqr'
            self.iqr_treatment = 'winsorize'
            self.iqr_multiplier = 1.5
            self.remove_constant_features = False
            self.correlation_threshold = 0.95

    report_path = reporter.generate_report(
        task_type='timeseries',
        train_df_before=train_df,
        train_df_after=train_df,
        val_df_before=None,
        val_df_after=None,
        test_df_before=None,
        test_df_after=None,
        preprocessing_log=None,
        config=SimpleConfig()
    )

    print(f"\n📄 Preprocessing Report: {report_path}")

    return {'timeseries': train_df, 'report_path': report_path}


def run_all_preprocessing(random_seed: int = 42) -> Dict[str, Any]:
    """Run preprocessing for all ML task types"""
    print("\n" + "=" * 80)
    print("🚀 RUNNING PREPROCESSING FOR ALL ML TASK TYPES")
    print("=" * 80)

    results = {}
    ml_types = ['classification', 'regression', 'timeseries']

    for ml_type in ml_types:
        print(f"\n{'=' * 60}")
        print(f"📊 Processing: {ml_type.upper()}")
        print(f"{'=' * 60}")

        try:
            if ml_type == 'classification':
                results[ml_type] = run_classification_preprocessing(random_seed=random_seed)
            elif ml_type == 'regression':
                results[ml_type] = run_regression_preprocessing(random_seed=random_seed)
            elif ml_type == 'timeseries':
                results[ml_type] = run_timeseries_preprocessing(random_seed=random_seed)

            # Check if result contains error
            if results[ml_type] and isinstance(results[ml_type], dict) and 'error' in results[ml_type]:
                print(f"⚠️ {ml_type.upper()} completed with warnings: {results[ml_type]['error']}")
            else:
                print(f"✅ {ml_type.upper()} preprocessing completed successfully")
                if 'report_path' in results[ml_type]:
                    print(f"   📄 Report: {results[ml_type]['report_path']}")

        except Exception as e:
            print(f"❌ Error processing {ml_type}: {e}")
            import traceback
            traceback.print_exc()
            results[ml_type] = {'error': str(e)}

    # Print summary
    print("\n" + "=" * 80)
    print("📊 PREPROCESSING SUMMARY")
    print("=" * 80)
    print(f"\n{'Task':<20} {'Status':<15} {'Report Path'}")
    print("-" * 80)
    for ml_type, result in results.items():
        if result and isinstance(result, dict):
            if 'error' in result:
                print(f"   {ml_type.upper():<16} ❌ Failed")
            else:
                report_path = result.get('report_path', 'N/A')
                print(f"   {ml_type.upper():<16} ✅ Completed   {report_path}")
        else:
            print(f"   {ml_type.upper():<16} ✅ Completed")

    return results


def main():
    parser = argparse.ArgumentParser(
        description='Run preprocessing pipeline for German Credit Risk Suite',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run preprocessing for ALL ML types (DEFAULT)
  python -m src.core.preprocessing.run_preprocessing

  # Run preprocessing for specific ML type
  python -m src.core.preprocessing.run_preprocessing --task classification
  python -m src.core.preprocessing.run_preprocessing --task regression
  python -m src.core.preprocessing.run_preprocessing --task timeseries

  # Run with custom random seed
  python -m src.core.preprocessing.run_preprocessing --seed 123
        """
    )

    parser.add_argument('--task', type=str, default='all',
                       choices=['classification', 'regression', 'timeseries', 'all'],
                       help='Type of task to preprocess (default: all)')

    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility (default: 42)')

    args = parser.parse_args()

    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║     GERMAN CREDIT RISK SUITE - PREPROCESSING PIPELINE           ║
    ║                                                                  ║
    ║  This pipeline will:                                             ║
    ║    • Assess data quality                                        ║
    ║    • Handle missing values                                      ║
    ║    • Detect and treat outliers                                  ║
    ║    • Check feature consistency                                  ║
    ║    • Save processed datasets                                    ║
    ║    • Generate comprehensive reports                             ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

    # Determine which tasks to run (default is 'all')
    if args.task == 'all':
        # Run all ML types
        print("\n📊 Running preprocessing for ALL ML task types (DEFAULT)...")
        results = run_all_preprocessing(random_seed=args.seed)
    else:
        # Run specific ML type
        ml_types = ['classification', 'regression', 'timeseries']
        if args.task not in ml_types:
            raise ValueError(f"Invalid task type. Choose from: {ml_types}")

        print(f"\n📊 Running preprocessing for {args.task.upper()} task only...")

        if args.task == 'classification':
            results = run_classification_preprocessing(random_seed=args.seed)
        elif args.task == 'regression':
            results = run_regression_preprocessing(random_seed=args.seed)
        elif args.task == 'timeseries':
            results = run_timeseries_preprocessing(random_seed=args.seed)

        if 'report_path' in results:
            print(f"\n📄 Preprocessing Report: {results['report_path']}")

    print("\n" + "=" * 80)
    print("✅ PREPROCESSING PIPELINE COMPLETE!")
    print("=" * 80)

    return results


if __name__ == "__main__":
    results = main()