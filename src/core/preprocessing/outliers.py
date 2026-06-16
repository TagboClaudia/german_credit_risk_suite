# src/core/preprocessing/outliers.py
"""
Outlier Detection and Treatment Module with Side-by-Side Plots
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


class OutlierHandler:
    """Detect and treat outliers in numerical features"""

    def __init__(self, config, random_seed: int = 42):
        self.config = config
        self.random_seed = random_seed
        self.outlier_thresholds = {}
        self.outlier_summary = {}
        self.reports_dir = path_lab.output / 'reports' / 'outliers'
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def detect(self, df: pd.DataFrame, dataset_name: str) -> Dict[str, Dict]:
        """Detect outliers in numerical columns"""
        logger = setup_logger('outliers', dataset_name)
        logger.info(f"Detecting outliers for {dataset_name}")

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # Exclude target column if specified
        if hasattr(self.config, 'exclude_target') and self.config.exclude_target:
            target_col = getattr(self.config, 'target_col', None)
            if target_col and target_col in numeric_cols:
                numeric_cols.remove(target_col)

        outlier_info = {}

        for col in numeric_cols:
            if df[col].notna().sum() == 0:
                continue

            data = df[col].dropna()

            if self.config.outlier_method == 'iqr':
                Q1 = data.quantile(0.25)
                Q3 = data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - self.config.iqr_multiplier * IQR
                upper_bound = Q3 + self.config.iqr_multiplier * IQR
                outliers = data[(data < lower_bound) | (data > upper_bound)]

                outlier_info[col] = {
                    'method': 'iqr',
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound,
                    'outlier_count': len(outliers),
                    'outlier_percentage': (len(outliers) / len(data)) * 100,
                    'outlier_values': outliers.tolist()
                }
                self.outlier_thresholds[col] = (lower_bound, upper_bound)

            elif self.config.outlier_method == 'zscore':
                z_scores = np.abs((data - data.mean()) / data.std())
                outliers = data[z_scores > self.config.zscore_threshold]

                outlier_info[col] = {
                    'method': 'zscore',
                    'threshold': self.config.zscore_threshold,
                    'outlier_count': len(outliers),
                    'outlier_percentage': (len(outliers) / len(data)) * 100,
                    'outlier_values': outliers.tolist()
                }
                self.outlier_thresholds[col] = (data.mean() - self.config.zscore_threshold * data.std(),
                                                data.mean() + self.config.zscore_threshold * data.std())

            if outlier_info[col]['outlier_count'] > 0:
                logger.info(f"Column {col}: {outlier_info[col]['outlier_count']} outliers ({outlier_info[col]['outlier_percentage']:.2f}%)")

        self.outlier_summary[dataset_name] = outlier_info
        return outlier_info

    def treat(self, df: pd.DataFrame, dataset_name: str, fit: bool = True) -> Tuple[pd.DataFrame, Dict]:
        """Treat outliers and generate side-by-side plots"""
        logger = setup_logger('outliers', dataset_name)
        logger.info(f"Treating outliers for {dataset_name}")

        df_processed = df.copy()
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns.tolist()

        if hasattr(self.config, 'exclude_target') and self.config.exclude_target:
            target_col = getattr(self.config, 'target_col', None)
            if target_col and target_col in numeric_cols:
                numeric_cols.remove(target_col)

        treatment_info = {}

        for col in numeric_cols:
            if col not in self.outlier_thresholds and fit:
                # Detect thresholds if not already set
                data = df_processed[col].dropna()
                if self.config.outlier_method == 'iqr':
                    Q1 = data.quantile(0.25)
                    Q3 = data.quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - self.config.iqr_multiplier * IQR
                    upper = Q3 + self.config.iqr_multiplier * IQR
                    self.outlier_thresholds[col] = (lower, upper)
                elif self.config.outlier_method == 'zscore':
                    lower = data.mean() - self.config.zscore_threshold * data.std()
                    upper = data.mean() + self.config.zscore_threshold * data.std()
                    self.outlier_thresholds[col] = (lower, upper)

            if col in self.outlier_thresholds:
                lower, upper = self.outlier_thresholds[col]

                # Store original data for plotting
                original_data = df_processed[col].copy()

                # Apply treatment
                treatment_method = self.config.iqr_treatment if self.config.outlier_method == 'iqr' else 'remove'

                if treatment_method == 'winsorize':
                    df_processed[col] = df_processed[col].clip(lower=lower, upper=upper)
                    logger.info(f"Winsorized {col} at bounds [{lower:.2f}, {upper:.2f}]")
                elif treatment_method == 'remove':
                    mask = (df_processed[col] >= lower) & (df_processed[col] <= upper)
                    removed_count = (~mask).sum()
                    df_processed = df_processed[mask]
                    logger.info(f"Removed {removed_count} rows with outliers in {col}")
                elif treatment_method == 'cap':
                    df_processed[col] = df_processed[col].clip(lower=lower, upper=upper)
                    logger.info(f"Capped {col} at bounds [{lower:.2f}, {upper:.2f}]")

                # Generate side-by-side plot
                if MATPLOTLIB_AVAILABLE and len(original_data.dropna()) > 0:
                    try:
                        self._plot_side_by_side(original_data, df_processed[col], col, dataset_name)
                    except Exception as e:
                        logger.warning(f"Could not generate plot for {col}: {e}")

                treatment_info[col] = {
                    'lower_bound': lower,
                    'upper_bound': upper,
                    'method': treatment_method
                }

        logger.info(f"Outlier treatment complete. New shape: {df_processed.shape}")

        return df_processed, treatment_info

    def _plot_side_by_side(self, before_data: pd.Series, after_data: pd.Series,
                           column: str, dataset_name: str):
        """Create side-by-side plots comparing before and after treatment"""
        if not MATPLOTLIB_AVAILABLE:
            return

        try:
            # Create figure with 2 rows, 2 columns
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            # 1. Histogram (side by side)
            axes[0, 0].hist(before_data.dropna(), bins=30, alpha=0.7, color='#ff6b6b', label='Before', edgecolor='black')
            axes[0, 0].hist(after_data.dropna(), bins=30, alpha=0.7, color='#4ecdc4', label='After', edgecolor='black')
            axes[0, 0].set_title(f'Histogram - {column}')
            axes[0, 0].set_xlabel(column)
            axes[0, 0].set_ylabel('Frequency')
            axes[0, 0].legend()

            # 2. KDE Plot (side by side)
            if len(before_data.dropna()) > 1 and len(after_data.dropna()) > 1:
                before_data.dropna().plot(kind='density', ax=axes[0, 1], label='Before', color='#ff6b6b', linewidth=2)
                after_data.dropna().plot(kind='density', ax=axes[0, 1], label='After', color='#4ecdc4', linewidth=2)
                axes[0, 1].set_title(f'KDE Plot - {column}')
                axes[0, 1].set_xlabel(column)
                axes[0, 1].set_ylabel('Density')
                axes[0, 1].legend()

            # 3. Box Plot (side by side)
            box_data = [before_data.dropna(), after_data.dropna()]
            bp = axes[1, 0].boxplot(box_data, patch_artist=True, labels=['Before', 'After'])
            bp['boxes'][0].set_facecolor('#ff6b6b')
            bp['boxes'][1].set_facecolor('#4ecdc4')
            axes[1, 0].set_title(f'Box Plot - {column}')
            axes[1, 0].set_ylabel(column)

            # 4. Statistics comparison
            stats_data = {
                'Metric': ['Count', 'Mean', 'Std', 'Min', 'Max'],
                'Before': [
                    len(before_data.dropna()),
                    f'{before_data.mean():.2f}',
                    f'{before_data.std():.2f}',
                    f'{before_data.min():.2f}',
                    f'{before_data.max():.2f}'
                ],
                'After': [
                    len(after_data.dropna()),
                    f'{after_data.mean():.2f}',
                    f'{after_data.std():.2f}',
                    f'{after_data.min():.2f}',
                    f'{after_data.max():.2f}'
                ]
            }
            axes[1, 1].axis('tight')
            axes[1, 1].axis('off')
            table = axes[1, 1].table(cellText=list(zip(stats_data['Metric'], stats_data['Before'], stats_data['After'])),
                                     colLabels=['Metric', 'Before', 'After'],
                                     cellLoc='left', loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            axes[1, 1].set_title('Statistics Comparison')

            plt.suptitle(f'Outlier Treatment: {column} - {dataset_name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            plt.savefig(self.reports_dir / f'{dataset_name}_{column}_outlier_comparison.png', dpi=100, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"Could not create side-by-side plot for {column}: {e}")