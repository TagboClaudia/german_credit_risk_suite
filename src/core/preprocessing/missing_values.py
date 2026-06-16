# src/core/preprocessing/missing_values.py
"""
Missing Value Detection and Handling Module
"""

from pathlib import Path

import pandas as pd
import numpy as np
from typing import Dict, Tuple

import sys
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab
from src.core.preprocessing.utils import setup_logger

# Safe import for matplotlib
MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Warning: matplotlib not available: {e}")


class MissingValueHandler:
    """Handle missing values in datasets"""

    def __init__(self, config, random_seed: int = 42):
        self.config = config
        self.random_seed = random_seed
        self.imputation_params = {}
        self.reports_dir = path_lab.output / 'reports' / 'missing_values'
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
        """Analyze missing values in the dataset"""
        logger = setup_logger('missing_values', dataset_name)
        logger.info(f"Analyzing missing values for {dataset_name}")

        missing_stats = []
        for col in df.columns:
            missing_count = df[col].isnull().sum()
            missing_pct = (missing_count / len(df)) * 100
            if missing_count > 0:
                missing_stats.append({
                    'column': col,
                    'dtype': str(df[col].dtype),
                    'missing_count': missing_count,
                    'missing_percentage': missing_pct,
                    'is_numeric': pd.api.types.is_numeric_dtype(df[col])
                })

        stats_df = pd.DataFrame(missing_stats)

        if len(stats_df) > 0:
            stats_df = stats_df.sort_values('missing_percentage', ascending=False)
            logger.info(f"Columns with missing values: {len(stats_df)}")
            logger.info(f"Total missing values: {stats_df['missing_count'].sum():,}")
        else:
            logger.info("No missing values found!")

        stats_df.to_csv(self.reports_dir / f'{dataset_name}_missing_report.csv', index=False)

        if MATPLOTLIB_AVAILABLE and len(stats_df) > 0:
            try:
                self._plot_missing_analysis(df, dataset_name)
            except Exception as e:
                logger.warning(f"Could not generate plot: {e}")

        return stats_df

    def handle(self, df: pd.DataFrame, dataset_name: str, fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """Handle missing values"""
        logger = setup_logger('missing_values', dataset_name)
        logger.info(f"Handling missing values for {dataset_name}")

        df_processed = df.copy()

        # Separate numeric and categorical columns
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df_processed.select_dtypes(include=['object']).columns.tolist()

        # Remove columns with too many missing values
        if self.config.max_missing_percentage < 100:
            cols_to_drop = []
            for col in numeric_cols + categorical_cols:
                missing_pct = (df_processed[col].isnull().sum() / len(df_processed)) * 100
                if missing_pct > self.config.max_missing_percentage:
                    cols_to_drop.append(col)
                    logger.info(f"Dropping {col} ({missing_pct:.1f}% missing)")

            df_processed = df_processed.drop(columns=cols_to_drop)
            numeric_cols = [c for c in numeric_cols if c not in cols_to_drop]
            categorical_cols = [c for c in categorical_cols if c not in cols_to_drop]

        # Handle numeric columns
        imputation_params = {}
        for col in numeric_cols:
            if df_processed[col].isnull().sum() > 0:
                strategy = self.config.numerical_imputation

                if strategy == 'mean':
                    impute_value = df_processed[col].mean() if fit else self.imputation_params.get(col, df_processed[col].median())
                    if fit:
                        imputation_params[col] = impute_value
                    df_processed[col] = df_processed[col].fillna(impute_value)
                    logger.info(f"Imputed {col} with mean: {impute_value:.2f}")

                elif strategy == 'median':
                    impute_value = df_processed[col].median() if fit else self.imputation_params.get(col, df_processed[col].median())
                    if fit:
                        imputation_params[col] = impute_value
                    df_processed[col] = df_processed[col].fillna(impute_value)
                    logger.info(f"Imputed {col} with median: {impute_value:.2f}")

        # Handle categorical columns
        for col in categorical_cols:
            if df_processed[col].isnull().sum() > 0:
                strategy = self.config.categorical_imputation

                if strategy == 'mode':
                    impute_value = df_processed[col].mode().iloc[0] if not df_processed[col].mode().empty else 'Unknown'
                    if fit:
                        imputation_params[col] = impute_value
                    df_processed[col] = df_processed[col].fillna(impute_value)
                    logger.info(f"Imputed {col} with mode: {impute_value}")

                elif strategy == 'constant':
                    df_processed[col] = df_processed[col].fillna('Unknown')
                    logger.info(f"Imputed {col} with constant: Unknown")

        if fit:
            self.imputation_params = imputation_params

        logger.info(f"Missing value handling complete. Remaining missing: {df_processed.isnull().sum().sum()}")

        return df_processed, imputation_params

    def _plot_missing_analysis(self, df: pd.DataFrame, dataset_name: str):
        """Plot missing values analysis"""
        if not MATPLOTLIB_AVAILABLE:
            return

        try:
            missing = df.isnull().sum()
            missing = missing[missing > 0]

            if len(missing) > 0:
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))

                missing.sort_values(ascending=False).plot(kind='bar', ax=axes[0], color='#ff6b6b')
                axes[0].set_title(f'Missing Values Count - {dataset_name}')
                axes[0].set_xlabel('Columns')
                axes[0].set_ylabel('Count')
                axes[0].tick_params(axis='x', rotation=45)

                missing_pct = (missing / len(df)) * 100
                missing_pct.sort_values(ascending=False).plot(kind='bar', ax=axes[1], color='#4ecdc4')
                axes[1].set_title(f'Missing Values Percentage - {dataset_name}')
                axes[1].set_xlabel('Columns')
                axes[1].set_ylabel('Percentage (%)')
                axes[1].tick_params(axis='x', rotation=45)

                plt.tight_layout()
                plt.savefig(self.reports_dir / f'{dataset_name}_missing_analysis.png', dpi=100, bbox_inches='tight')
                plt.close()
        except Exception as e:
            print(f"Could not plot missing analysis: {e}")