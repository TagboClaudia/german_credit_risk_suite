# src/core/preprocessing/data_quality.py
"""
Data Quality Assessment Module
"""

import sys

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab  # noqa: E402
from src.core.preprocessing.utils import setup_logger, get_column_stats  # noqa: E402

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
    print("   Visualizations will be disabled")


class DataQualityReporter:
    """
    Generate comprehensive data quality reports for datasets
    """

    def __init__(self, config=None):
        self.config = config
        self.reports_dir = path_lab.output / 'reports' / 'data_quality'
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def generate_report(self, df: pd.DataFrame, dataset_name: str,
                       target_col: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate a comprehensive data quality report
        """
        logger = setup_logger('data_quality', dataset_name)
        logger.info(f"Generating data quality report for {dataset_name}")

        quality_metrics = {}

        # 1. Basic information
        quality_metrics['basic_info'] = self._get_basic_info(df, dataset_name, logger)

        # 2. Duplicate analysis
        quality_metrics['duplicates'] = self._analyze_duplicates(df, dataset_name, logger)

        # 3. Data type analysis
        quality_metrics['dtypes'] = self._analyze_dtypes(df, dataset_name, logger)

        # 4. Invalid values detection
        quality_metrics['invalid_values'] = self._detect_invalid_values(df, dataset_name, logger)

        # 5. Column statistics
        quality_metrics['column_stats'] = self._get_column_statistics(df, dataset_name, logger)

        # 6. Target analysis (if target column exists)
        if target_col and target_col in df.columns:
            # Check if it's classification (binary/multiclass) or regression
            target_dtype = df[target_col].dtype
            unique_values = df[target_col].nunique()

            if pd.api.types.is_numeric_dtype(target_dtype) and unique_values > 10:
                # Regression target
                quality_metrics['target_analysis'] = self._analyze_regression_target(
                    df, target_col, dataset_name, logger
                )
            else:
                # Classification target
                quality_metrics['class_distribution'] = self._analyze_class_distribution(
                    df, target_col, dataset_name, logger
                )

        # Generate HTML report
        self._generate_html_report(quality_metrics, df, dataset_name, target_col)

        # Generate visualizations only if matplotlib is available
        if MATPLOTLIB_AVAILABLE:
            try:
                self._generate_visualizations(df, dataset_name, target_col)
            except Exception as e:
                logger.warning(f"Could not generate visualizations: {e}")

        logger.info(f"Quality report saved to {self.reports_dir / f'{dataset_name}_quality_report.html'}")

        return quality_metrics

    def _get_basic_info(self, df: pd.DataFrame, dataset_name: str, logger) -> Dict:
        """Get basic dataset information"""
        info = {
            'rows': len(df),
            'columns': len(df.columns),
            'memory_mb': df.memory_usage(deep=True).sum() / 1024 ** 2,
            'missing_total': df.isnull().sum().sum(),
            'missing_pct': (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100,
            'duplicates': df.duplicated().sum(),
            'duplicates_pct': (df.duplicated().sum() / len(df)) * 100
        }

        logger.info(f"Dataset {dataset_name}: {info['rows']} rows, {info['columns']} columns")
        logger.info(f"Missing values: {info['missing_total']} ({info['missing_pct']:.2f}%)")
        logger.info(f"Duplicates: {info['duplicates']} ({info['duplicates_pct']:.2f}%)")

        return info

    def _analyze_duplicates(self, df: pd.DataFrame, dataset_name: str, logger) -> Dict:
        """Analyze duplicate records"""
        duplicates_info = {}

        # Full duplicates
        full_duplicates = df.duplicated()
        duplicates_info['full_duplicates_count'] = full_duplicates.sum()

        # Duplicates based on Customer_ID
        if 'Customer_ID' in df.columns:
            customer_duplicates = df.duplicated(subset=['Customer_ID'])
            duplicates_info['customer_id_duplicates'] = customer_duplicates.sum()

            if customer_duplicates.sum() > 0:
                duplicates_info['duplicate_customers'] = df[customer_duplicates]['Customer_ID'].tolist()[:10]
                logger.warning(f"Found {customer_duplicates.sum()} duplicate Customer_IDs")

        return duplicates_info

    def _analyze_dtypes(self, df: pd.DataFrame, dataset_name: str, logger) -> Dict:
        """Analyze data types and detect inconsistencies"""
        dtype_info = {
            'dtype_counts': df.dtypes.value_counts().astype(str).to_dict(),
            'object_columns': df.select_dtypes(include=['object']).columns.tolist(),
            'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
            'datetime_columns': df.select_dtypes(include=['datetime64']).columns.tolist(),
            'inconsistent_types': []
        }

        # Check for columns that should be numeric
        numeric_suspects = ['Age', 'Dependents', 'Employment_Years', 'Monthly_Income_EUR',
                           'Credit_Approved', 'Loan_Duration_Months']
        for col in numeric_suspects:
            if col in df.columns and df[col].dtype == 'object':
                dtype_info['inconsistent_types'].append({
                    'column': col,
                    'current_dtype': 'object',
                    'expected_dtype': 'numeric',
                    'sample_values': df[col].dropna().head(3).tolist()
                })
                logger.warning(f"Column {col} expected numeric but found object type")

        return dtype_info

    def _detect_invalid_values(self, df: pd.DataFrame, dataset_name: str, logger) -> Dict:
        """Detect invalid values in the dataset"""
        invalid_info = {
            'numeric_out_of_range': {},
            'categorical_invalid': {}
        }

        # Define valid ranges for numeric columns (based on debug report)
        valid_ranges = {
            'Age': (18, 75),
            'Dependents': (0, 4),
            'Employment_Years': (0, 50),
            'Monthly_Income_EUR': (1000, 20000),
            'Credit_Card_Utilization_pct': (0, 100),
            'Num_Late_Payments_Last_2Y': (0, 6),
            'Loan_Duration_Months': (6, 72),
            'Interest_Rate_Proposed_pct': (3, 13),
            'Internal_Credit_Score': (300, 850),
            'Credit_Approved': (0, 1)
        }

        for col, (min_val, max_val) in valid_ranges.items():
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                out_of_range = ((df[col] < min_val) | (df[col] > max_val)) & df[col].notna()
                count = out_of_range.sum()
                if count > 0:
                    invalid_info['numeric_out_of_range'][col] = {
                        'count': count,
                        'percentage': (count / len(df)) * 100,
                        'expected_range': f"[{min_val}, {max_val}]",
                        'actual_min': df[col].min(),
                        'actual_max': df[col].max()
                    }
                    logger.warning(f"Column {col}: {count} values outside expected range [{min_val}, {max_val}]")

        return invalid_info

    def _get_column_statistics(self, df: pd.DataFrame, dataset_name: str, logger) -> Dict:
        """Get detailed statistics for each column"""
        stats = {}
        for col in df.columns:
            stats[col] = get_column_stats(df, col)
        return stats

    def _analyze_class_distribution(self, df: pd.DataFrame, target_col: str,
                                    dataset_name: str, logger) -> Dict:
        """Analyze class distribution for classification tasks"""
        distribution = df[target_col].value_counts().to_dict()

        classes = sorted(distribution.keys())
        if len(classes) == 2:
            majority_pct = max(distribution.values()) / len(df) * 100
            minority_pct = min(distribution.values()) / len(df) * 100

            result = {
                'distribution': distribution,
                'class_percentages': {str(k): (v / len(df)) * 100 for k, v in distribution.items()},
                'is_balanced': 30 <= minority_pct <= 70,
                'imbalance_ratio': max(distribution.values()) / min(distribution.values()),
                'minority_class_pct': minority_pct,
                'majority_class_pct': majority_pct
            }

            logger.info(f"Class distribution: {distribution}")
            logger.info(f"Dataset is {'balanced' if result['is_balanced'] else 'imbalanced'}")

            return result

        return {'distribution': distribution, 'num_classes': len(classes)}

    def _analyze_regression_target(self, df: pd.DataFrame, target_col: str,
                                   dataset_name: str, logger) -> Dict:
        """Analyze target distribution for regression tasks"""
        target_data = df[target_col].dropna()

        result = {
            'target_type': 'regression',
            'count': len(target_data),
            'min': target_data.min(),
            'max': target_data.max(),
            'mean': target_data.mean(),
            'median': target_data.median(),
            'std': target_data.std(),
            'skewness': target_data.skew(),
            'q1': target_data.quantile(0.25),
            'q3': target_data.quantile(0.75),
            'iqr': target_data.quantile(0.75) - target_data.quantile(0.25)
        }

        logger.info(f"Regression target statistics for {target_col}:")
        logger.info(f"   Range: [{result['min']:.2f}, {result['max']:.2f}]")
        logger.info(f"   Mean: {result['mean']:.2f}, Median: {result['median']:.2f}")
        logger.info(f"   Std: {result['std']:.2f}, Skewness: {result['skewness']:.2f}")

        return result

    def _generate_html_report(self, metrics: Dict, df: pd.DataFrame,
                              dataset_name: str, target_col: Optional[str]):
        """Generate HTML report"""
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Data Quality Report - {dataset_name}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background-color: white; padding: 20px; border-radius: 10px; }}
                h1 {{ color: #2c3e50; border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
                h2 {{ color: #34495e; margin-top: 30px; }}
                .metric-box {{ background-color: #ecf0f1; padding: 15px; border-radius: 8px; margin: 10px 0; }}
                .warning {{ background-color: #ffeaa7; border-left: 4px solid #f39c12; }}
                .error {{ background-color: #ff7675; border-left: 4px solid #d63031; color: white; }}
                .success {{ background-color: #55efc4; border-left: 4px solid #00b894; }}
                table {{ border-collapse: collapse; width: 100%; margin: 15px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #3498db; color: white; }}
                tr:nth-child(even) {{ background-color: #f2f2f2; }}
                .badge {{ display: inline-block; padding: 3px 8px; border-radius: 4px; font-size: 12px; }}
                .badge-good {{ background-color: #00b894; color: white; }}
                .badge-warning {{ background-color: #f39c12; color: white; }}
                .badge-danger {{ background-color: #d63031; color: white; }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Data Quality Report: {dataset_name}</h1>
                <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

                <h2>📋 Basic Information</h2>
                <div class="metric-box">
                    <table>
                        <tr><td><strong>Rows:</strong></td><td>{metrics['basic_info']['rows']:,}</td></tr>
                        <tr><td><strong>Columns:</strong></td><td>{metrics['basic_info']['columns']}</td></tr>
                        <tr><td><strong>Memory Usage:</strong></td><td>{metrics['basic_info']['memory_mb']:.2f} MB</td></tr>
                        <tr><td><strong>Total Missing Values:</strong></td><td>{metrics['basic_info']['missing_total']:,} ({metrics['basic_info']['missing_pct']:.2f}%)</td></tr>
                        <tr><td><strong>Duplicate Rows:</strong></td><td>{metrics['basic_info']['duplicates']:,} ({metrics['basic_info']['duplicates_pct']:.2f}%)</td></tr>
                    </table>
                </div>
        """

        # Add class distribution if available (classification)
        if 'class_distribution' in metrics:
            html_content += """
                <h2>🎯 Class Distribution</h2>
                <div class="metric-box">
                <table>
                    <tr><th>Class</th><th>Count</th><th>Percentage</th></tr>
            """
            for class_name, count in metrics['class_distribution']['distribution'].items():
                pct = metrics['class_distribution']['class_percentages'][str(class_name)]
                badge_class = 'badge-good' if pct > 30 else 'badge-warning' if pct > 10 else 'badge-danger'
                html_content += f"""
                    <tr>
                        <td>{class_name}</td>
                        <td>{count:,}</td>
                        <td><span class="badge {badge_class}">{pct:.1f}%</span></td>
                    </tr>
                """
            html_content += """
                </table>
                </div>
            """

        # Add regression target statistics if available
        if 'target_analysis' in metrics:
            ta = metrics['target_analysis']
            html_content += f"""
                <h2>📈 Regression Target Statistics</h2>
                <div class="metric-box">
                    <table>
                        <tr><td><strong>Count:</strong></td><td>{ta['count']:,}</td></tr>
                        <tr><td><strong>Min:</strong></td><td>{ta['min']:.2f}</td></tr>
                        <tr><td><strong>Max:</strong></td><td>{ta['max']:.2f}</td></tr>
                        <tr><td><strong>Mean:</strong></td><td>{ta['mean']:.2f}</td></tr>
                        <tr><td><strong>Median:</strong></td><td>{ta['median']:.2f}</td></tr>
                        <tr><td><strong>Std Dev:</strong></td><td>{ta['std']:.2f}</td></tr>
                        <tr><td><strong>Skewness:</strong></td><td>{ta['skewness']:.2f}</td></tr>
                        <tr><td><strong>Q1:</strong></td><td>{ta['q1']:.2f}</td></tr>
                        <tr><td><strong>Q3:</strong></td><td>{ta['q3']:.2f}</td></tr>
                        <tr><td><strong>IQR:</strong></td><td>{ta['iqr']:.2f}</td></tr>
                    </table>
                </div>
            """

        # Add invalid values
        if metrics['invalid_values']['numeric_out_of_range']:
            html_content += """
                <h2>⚠️ Invalid Values - Out of Range</h2>
                <div class="metric-box warning">
                <table>
                    <tr><th>Column</th><th>Count</th><th>Percentage</th><th>Expected Range</th><th>Actual Range</th></tr>
            """
            for col, info in metrics['invalid_values']['numeric_out_of_range'].items():
                html_content += f"""
                    <tr>
                        <td>{col}</td>
                        <td>{info['count']}</td>
                        <td>{info['percentage']:.2f}%</td>
                        <td>{info['expected_range']}</td>
                        <td>[{info['actual_min']:.0f}, {info['actual_max']:.0f}]</td>
                    </tr>
                """
            html_content += """
                </table>
                </div>
            """

        html_content += """
            </div>
        </body>
        </html>
        """

        # Save HTML report
        report_path = self.reports_dir / f'{dataset_name}_quality_report.html'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

    def _generate_visualizations(self, df: pd.DataFrame, dataset_name: str, target_col: Optional[str]):
        """Generate visualization for the quality report"""
        if not MATPLOTLIB_AVAILABLE:
            return

        try:
            # Missing values heatmap
            if df.isnull().any().any():
                fig, ax = plt.subplots(figsize=(12, 8))
                sns.heatmap(df.isnull(), yticklabels=False, cbar=True, ax=ax, cmap='viridis')
                ax.set_title(f'Missing Values Heatmap - {dataset_name}')
                plt.tight_layout()
                plt.savefig(self.reports_dir / f'{dataset_name}_missing_heatmap.png', dpi=100, bbox_inches='tight')
                plt.close()

            # Correlation matrix for numeric columns
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 1:
                fig, ax = plt.subplots(figsize=(14, 12))
                corr = df[numeric_cols].corr()
                mask = np.triu(np.ones_like(corr, dtype=bool))
                sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                           center=0, square=True, ax=ax, annot_kws={'size': 8})
                ax.set_title(f'Correlation Matrix - {dataset_name}')
                plt.tight_layout()
                plt.savefig(self.reports_dir / f'{dataset_name}_correlation_matrix.png', dpi=100, bbox_inches='tight')
                plt.close()

        except Exception as e:
            print(f"Warning: Could not generate visualizations: {e}")