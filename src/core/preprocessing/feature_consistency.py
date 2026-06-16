# src/core/preprocessing/feature_consistency.py
"""
Feature Consistency Checks Module
"""

from pathlib import Path

import pandas as pd
import numpy as np
from typing import Dict, Any, List

import sys
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab
from src.core.preprocessing.utils import setup_logger

try:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

# Safe import for matplotlib
MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Warning: matplotlib/seaborn not available: {e}")


class FeatureConsistencyChecker:
    """Check feature consistency and detect issues"""

    def __init__(self, config):
        self.config = config
        self.reports_dir = path_lab.output / 'reports' / 'features'
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.removed_features = []

    def check(self, df: pd.DataFrame, dataset_name: str) -> Dict[str, Any]:
        """Perform all feature consistency checks"""
        logger = setup_logger('feature_consistency', dataset_name)
        logger.info(f"Checking feature consistency for {dataset_name}")

        results = {}
        df_checked = df.copy()

        # 1. Constant feature detection
        constant_features = self._detect_constant_features(df_checked)
        if constant_features:
            results['constant_features'] = constant_features
            logger.info(f"Found {len(constant_features)} constant features: {constant_features}")
            if self.config.remove_constant_features:
                df_checked = df_checked.drop(columns=constant_features)
                self.removed_features.extend(constant_features)
                logger.info("Removed constant features")

        # 2. Near-zero variance detection
        low_variance_features = self._detect_low_variance_features(df_checked)
        if low_variance_features:
            results['low_variance_features'] = low_variance_features
            logger.info(f"Found {len(low_variance_features)} low variance features")
            if self.config.remove_constant_features:
                df_checked = df_checked.drop(columns=low_variance_features)
                self.removed_features.extend(low_variance_features)

        # 3. High cardinality detection
        high_cardinality = self._detect_high_cardinality(df_checked)
        if high_cardinality:
            results['high_cardinality_features'] = high_cardinality
            logger.info(f"Found {len(high_cardinality)} high cardinality features")

        # 4. Correlation analysis
        correlation_results = self._analyze_correlations(df_checked)
        if correlation_results:
            results.update(correlation_results)

        # 5. VIF analysis (multicollinearity)
        if STATSMODELS_AVAILABLE and self.config.calculate_vif:
            vif_results = self._calculate_vif(df_checked)
            if vif_results:
                results['vif_analysis'] = vif_results

        # Save reports
        self._save_reports(results, dataset_name)

        # Generate correlation matrix plot
        if MATPLOTLIB_AVAILABLE:
            try:
                self._plot_correlation_matrix(df_checked, dataset_name)
            except Exception as e:
                logger.warning(f"Could not plot correlation matrix: {e}")

        return results

    def _detect_constant_features(self, df: pd.DataFrame) -> List[str]:
        """Detect constant features (same value for all rows)"""
        constant_features = []
        for col in df.columns:
            if df[col].nunique() == 1:
                constant_features.append(col)
        return constant_features

    def _detect_low_variance_features(self, df: pd.DataFrame) -> List[str]:
        """Detect features with near-zero variance"""
        low_variance = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if df[col].var() < self.config.variance_threshold:
                low_variance.append(col)

        return low_variance

    def _detect_high_cardinality(self, df: pd.DataFrame) -> List[Dict]:
        """Detect high cardinality categorical features"""
        high_cardinality = []
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns

        for col in categorical_cols:
            cardinality = df[col].nunique()
            if cardinality > self.config.max_cardinality:
                high_cardinality.append({
                    'column': col,
                    'cardinality': cardinality,
                    'percentage': (cardinality / len(df)) * 100
                })

        return high_cardinality

    def _analyze_correlations(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze correlations between features"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            return {}

        corr_matrix = df[numeric_cols].corr()

        # Find highly correlated pairs
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) > self.config.correlation_threshold:
                    high_corr_pairs.append({
                        'feature_1': corr_matrix.columns[i],
                        'feature_2': corr_matrix.columns[j],
                        'correlation': corr_value
                    })

        return {'highly_correlated_pairs': high_corr_pairs}

    def _calculate_vif(self, df: pd.DataFrame) -> List[Dict]:
        """Calculate Variance Inflation Factor for multicollinearity"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns

        if len(numeric_cols) < 2:
            return []

        vif_data = []
        for i, col in enumerate(numeric_cols):
            vif = variance_inflation_factor(df[numeric_cols].values, i)
            vif_data.append({
                'feature': col,
                'VIF': vif,
                'multicollinearity': vif > self.config.vif_threshold
            })

        return sorted(vif_data, key=lambda x: x['VIF'], reverse=True)

    def _save_reports(self, results: Dict, dataset_name: str):
        """Save reports to CSV"""
        # Save constant features
        if 'constant_features' in results and results['constant_features']:
            pd.DataFrame({'constant_features': results['constant_features']}).to_csv(
                self.reports_dir / f'{dataset_name}_constant_features.csv', index=False
            )

        # Save high cardinality features
        if 'high_cardinality_features' in results and results['high_cardinality_features']:
            pd.DataFrame(results['high_cardinality_features']).to_csv(
                self.reports_dir / f'{dataset_name}_high_cardinality_features.csv', index=False
            )

        # Save highly correlated pairs
        if 'highly_correlated_pairs' in results and results['highly_correlated_pairs']:
            pd.DataFrame(results['highly_correlated_pairs']).to_csv(
                self.reports_dir / f'{dataset_name}_highly_correlated_pairs.csv', index=False
            )

        # Save VIF results
        if 'vif_analysis' in results and results['vif_analysis']:
            pd.DataFrame(results['vif_analysis']).to_csv(
                self.reports_dir / f'{dataset_name}_vif_report.csv', index=False
            )

    def _plot_correlation_matrix(self, df: pd.DataFrame, dataset_name: str):
        """Plot correlation matrix"""
        if not MATPLOTLIB_AVAILABLE:
            return

        try:
            numeric_cols = df.select_dtypes(include=[np.number]).columns

            if len(numeric_cols) > 1:
                fig, ax = plt.subplots(figsize=(12, 10))
                corr = df[numeric_cols].corr()
                mask = np.triu(np.ones_like(corr, dtype=bool))
                sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                           center=0, square=True, ax=ax, annot_kws={'size': 8})
                ax.set_title(f'Correlation Matrix - {dataset_name}')
                plt.tight_layout()
                plt.savefig(self.reports_dir / f'{dataset_name}_correlation_matrix.png', dpi=100, bbox_inches='tight')
                plt.close()
        except Exception as e:
            print(f"Could not plot correlation matrix: {e}")