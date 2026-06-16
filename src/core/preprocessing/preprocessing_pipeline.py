# src/core/preprocessing/preprocessing_pipeline.py
"""
Main Preprocessing Pipeline - Orchestrates all preprocessing steps
"""

import pandas as pd
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime
import json

import sys
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab
from src.core.preprocessing.utils import (
    setup_logger, save_dataframe,
    save_artifact
)
from src.core.preprocessing.data_quality import DataQualityReporter
from src.core.preprocessing.missing_values import MissingValueHandler
from src.core.preprocessing.outliers import OutlierHandler
from src.core.preprocessing.feature_consistency import FeatureConsistencyChecker


class PreprocessingConfig:
    """Configuration for preprocessing pipeline"""

    def __init__(self,
                 numerical_imputation: str = 'median',
                 categorical_imputation: str = 'mode',
                 max_missing_percentage: float = 50.0,
                 scale_features: bool = True,
                 scaler_type: str = 'standard',
                 encoding_method: str = 'label',
                 handle_outliers: bool = True,
                 outlier_method: str = 'iqr',
                 iqr_multiplier: float = 1.5,
                 iqr_treatment: str = 'winsorize',
                 zscore_threshold: float = 3.0,
                 remove_constant_features: bool = True,
                 variance_threshold: float = 0.01,
                 correlation_threshold: float = 0.95,
                 max_cardinality: int = 50,
                 calculate_vif: bool = True,
                 vif_threshold: float = 10.0,
                 exclude_target: bool = True,
                 exclude_columns: list = None,
                 target_col: str = 'Credit_Approved'):

        self.numerical_imputation = numerical_imputation
        self.categorical_imputation = categorical_imputation
        self.max_missing_percentage = max_missing_percentage
        self.scale_features = scale_features
        self.scaler_type = scaler_type
        self.encoding_method = encoding_method
        self.handle_outliers = handle_outliers
        self.outlier_method = outlier_method
        self.iqr_multiplier = iqr_multiplier
        self.iqr_treatment = iqr_treatment
        self.zscore_threshold = zscore_threshold
        self.remove_constant_features = remove_constant_features
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        self.max_cardinality = max_cardinality
        self.calculate_vif = calculate_vif
        self.vif_threshold = vif_threshold
        self.exclude_target = exclude_target
        self.exclude_columns = exclude_columns or []
        self.target_col = target_col


class PreprocessingPipeline:
    """
    Complete preprocessing pipeline that applies transformations consistently
    across training, validation, and test datasets
    """

    def __init__(self, config: PreprocessingConfig, random_seed: int = 42):
        self.config = config
        self.random_seed = random_seed
        self.missing_handler = MissingValueHandler(config, random_seed)
        self.outlier_handler = OutlierHandler(config, random_seed)
        self.quality_reporter = DataQualityReporter(config)
        self.feature_checker = FeatureConsistencyChecker(config)

        self.fitted = False
        self.preprocessing_log = {}

    def fit_transform(self, train_df: pd.DataFrame,
                      val_df: Optional[pd.DataFrame] = None,
                      test_df: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
        """
        Fit pipeline on training data and transform all datasets
        """
        logger = setup_logger('pipeline', 'fit_transform')
        logger.info("=" * 60)
        logger.info("STARTING PREPROCESSING PIPELINE")
        logger.info("=" * 60)

        results = {'train': None}
        if val_df is not None:
            results['validation'] = None
        if test_df is not None:
            results['test'] = None

        # 1. Save original datasets
        logger.info("\n📁 Saving original datasets...")
        save_dataframe(train_df, path_lab.data_processed, 'train_before_preprocessing.csv')
        if val_df is not None:
            save_dataframe(val_df, path_lab.data_processed, 'validation_before_preprocessing.csv')
        if test_df is not None:
            save_dataframe(test_df, path_lab.data_processed, 'test_before_preprocessing.csv')

        # 2. Data Quality Assessment
        logger.info("\n📊 Step 1: Data Quality Assessment")
        self.quality_reporter.generate_report(train_df, 'train', self.config.target_col)
        if val_df is not None:
            self.quality_reporter.generate_report(val_df, 'validation', self.config.target_col)
        if test_df is not None:
            self.quality_reporter.generate_report(test_df, 'test', self.config.target_col)

        # 3. Feature Consistency Checks (only on training)
        logger.info("\n🔍 Step 2: Feature Consistency Checks")
        feature_results = self.feature_checker.check(train_df, 'train')
        self.preprocessing_log['feature_checks'] = feature_results

        # 4. Missing Value Handling
        logger.info("\n🔄 Step 3: Missing Value Handling")
        train_processed, missing_params = self.missing_handler.handle(train_df, 'train', fit=True)

        if val_df is not None:
            val_processed, _ = self.missing_handler.handle(val_df, 'validation', fit=False)
        else:
            val_processed = None

        if test_df is not None:
            test_processed, _ = self.missing_handler.handle(test_df, 'test', fit=False)
        else:
            test_processed = None

        # 5. Outlier Detection and Treatment
        if self.config.handle_outliers:
            logger.info("\n📈 Step 4: Outlier Detection and Treatment")
            self.outlier_handler.detect(train_processed, 'train')
            train_processed, outlier_params = self.outlier_handler.treat(train_processed, 'train', fit=True)

            if val_df is not None:
                val_processed, _ = self.outlier_handler.treat(val_processed, 'validation', fit=False)
            if test_df is not None:
                test_processed, _ = self.outlier_handler.treat(test_processed, 'test', fit=False)

            self.preprocessing_log['outlier_treatment'] = outlier_params

        # 6. Save processed datasets
        logger.info("\n💾 Step 5: Saving Processed Datasets")
        save_dataframe(train_processed, path_lab.data_processed, 'train_after_preprocessing.csv')
        if val_processed is not None:
            save_dataframe(val_processed, path_lab.data_processed, 'validation_after_preprocessing.csv')
        if test_processed is not None:
            save_dataframe(test_processed, path_lab.data_processed, 'test_after_preprocessing.csv')

        # 7. Generate summary report
        self._generate_summary_report(train_df, train_processed, 'train')
        if val_df is not None and val_processed is not None:
            self._generate_summary_report(val_df, val_processed, 'validation')
        if test_df is not None and test_processed is not None:
            self._generate_summary_report(test_df, test_processed, 'test')

        # 8. Save pipeline artifacts
        self._save_pipeline_artifacts()

        results['train'] = train_processed
        results['validation'] = val_processed
        results['test'] = test_processed

        logger.info("\n" + "=" * 60)
        logger.info("✅ PREPROCESSING PIPELINE COMPLETE")
        logger.info("=" * 60)

        self.fitted = True
        return results

    def transform(self, df: pd.DataFrame, dataset_name: str = 'inference') -> pd.DataFrame:
        """Apply fitted pipeline to new data"""
        if not self.fitted:
            raise ValueError("Pipeline must be fitted before transform")

        logger = setup_logger('pipeline', 'transform')
        logger.info(f"Applying preprocessing to {dataset_name}")

        df_processed = df.copy()

        # Apply missing value handling
        df_processed, _ = self.missing_handler.handle(df_processed, dataset_name, fit=False)

        # Apply outlier treatment
        if self.config.handle_outliers:
            df_processed, _ = self.outlier_handler.treat(df_processed, dataset_name, fit=False)

        return df_processed

    def _generate_summary_report(self, before_df: pd.DataFrame, after_df: pd.DataFrame, dataset_name: str):
        """Generate preprocessing summary report"""
        reports_dir = path_lab.output / 'reports' / 'preprocessing_summary'
        reports_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            'dataset': dataset_name,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'initial_shape': before_df.shape,
            'final_shape': after_df.shape,
            'rows_removed': before_df.shape[0] - after_df.shape[0],
            'columns_removed': before_df.shape[1] - after_df.shape[1],
            'features_removed': self.feature_checker.removed_features if hasattr(self.feature_checker, 'removed_features') else [],
            'missing_values_before': int(before_df.isnull().sum().sum()),
            'missing_values_after': int(after_df.isnull().sum().sum()),
        }

        # HTML Report
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Preprocessing Summary - {dataset_name}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .container {{ max-width: 1000px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 10px; }}
                h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #34495e; margin-top: 30px; }}
                .metric-box {{ background-color: #ecf0f1; padding: 15px; border-radius: 8px; margin: 10px 0; }}
                .success {{ background-color: #55efc4; border-left: 4px solid #00b894; }}
                table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #3498db; color: white; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Preprocessing Summary: {dataset_name}</h1>
                <p>Generated: {summary['timestamp']}</p>

                <h2>📋 Dataset Changes</h2>
                <div class="metric-box">
                    </table>
                        <tr><td><strong>Initial Shape:</strong></td><td>{summary['initial_shape'][0]:,} rows × {summary['initial_shape'][1]} columns</td></tr>
                        <tr><td><strong>Final Shape:</strong></td><td>{summary['final_shape'][0]:,} rows × {summary['final_shape'][1]} columns</td></tr>
                        <tr><td><strong>Rows Removed:</strong></td><td>{summary['rows_removed']:,}</td></tr>
                        <tr><td><strong>Columns Removed:</strong></td><td>{summary['columns_removed']}</td></tr>
                        <tr><td><strong>Missing Values (Before):</strong></td><td>{summary['missing_values_before']:,}</td></tr>
                        <tr><td><strong>Missing Values (After):</strong></td><td>{summary['missing_values_after']:,}</td></tr>
                    </table>
                </div>

                <h2>🗑️ Removed Features</h2>
                <div class="metric-box">
                    <p>{', '.join(summary['features_removed']) if summary['features_removed'] else 'None'}</p>
                </div>

                <h2>⚙️ Configuration Used</h2>
                <div class="metric-box">
                    <table>
                        <tr><td><strong>Numerical Imputation:</strong></td><td>{self.config.numerical_imputation}</td></tr>
                        <tr><td><strong>Categorical Imputation:</strong></td><td>{self.config.categorical_imputation}</td></tr>
                        <tr><td><strong>Outlier Method:</strong></td><td>{self.config.outlier_method if self.config.handle_outliers else 'Disabled'}</td></tr>
                        <tr><td><strong>Outlier Treatment:</strong></td><td>{self.config.iqr_treatment if self.config.handle_outliers else 'N/A'}</td></tr>
                    </table>
                </div>
            </div>
        </body>
        </html>
        """

        report_path = reports_dir / f'{dataset_name}_summary.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        # Save JSON summary
        json_path = reports_dir / f'{dataset_name}_summary.json'
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)

    def _save_pipeline_artifacts(self):
        """Save pipeline artifacts for inference"""
        artifacts = {
            'missing_imputation_params': self.missing_handler.imputation_params,
            'outlier_thresholds': self.outlier_handler.outlier_thresholds,
            'removed_features': self.feature_checker.removed_features,
            'config': self.config
        }
        save_artifact(artifacts, 'preprocessing_pipeline.pkl')