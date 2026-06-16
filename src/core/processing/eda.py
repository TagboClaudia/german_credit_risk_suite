# src/core/processing/eda.py (updated version with better error handling)

"""
Exploratory Data Analysis (EDA) for German Credit Risk Suite
Provides comprehensive analysis for Classification, Regression, and Time Series datasets
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Try to import matplotlib with error handling
try:
    import matplotlib
    # Use Agg backend for non-interactive environments
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except Exception as e:
    print(f"⚠️ Warning: matplotlib/seaborn not available: {e}")
    print("   EDA will run in text-only mode")
    MATPLOTLIB_AVAILABLE = False

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.processing.loader import DataLoader
from src.core.utils.paths import path_lab



class CreditDataEDA:
    """
    Exploratory Data Analysis for Credit Risk Datasets
    Supports Classification, Regression, and Time Series analysis
    """

    def __init__(self, random_seed: int = 42, show_plots: bool = True):
        """
        Initialize EDA analyzer

        Parameters:
        -----------
        random_seed : int
            Random seed for reproducibility
        show_plots : bool
            Whether to display plots interactively
        """
        self.random_seed = random_seed
        self.show_plots = show_plots and MATPLOTLIB_AVAILABLE
        self.loader = DataLoader(random_seed=random_seed)
        self.figures_dir = path_lab.output_figures / 'eda'
        self.figures_dir.mkdir(parents=True, exist_ok=True)

        print("="*80)
        print("📊 CREDIT DATA EDA ANALYZER")
        print("="*80)
        print(f"Figures will be saved to: {self.figures_dir}")
        print(f"Show plots: {self.show_plots}")
        print(f"Matplotlib available: {MATPLOTLIB_AVAILABLE}")
        print("="*80)

        if not MATPLOTLIB_AVAILABLE:
            print("\n⚠️ Running in text-only mode. Install matplotlib and seaborn for visualizations:")
            print("   pip install matplotlib seaborn")

    def _save_and_show(self, fig, save_path):
        """Save figure and optionally show it"""
        if not MATPLOTLIB_AVAILABLE:
            return

        try:
            # Save figure
            fig.savefig(save_path, dpi=100, bbox_inches='tight')
            print(f"   📁 Saved: {save_path}")

            # Show plot if enabled
            if self.show_plots:
                plt.show()
            else:
                plt.close(fig)
        except Exception as e:
            print(f"   ⚠️ Could not save figure: {e}")
            plt.close(fig)

    # ============================================================
    # CLASSIFICATION EDA
    # ============================================================

    def analyze_classification(self, n_samples: int = 1000, force_generate: bool = False):
        """
        Perform comprehensive EDA for Classification dataset
        """
        print("\n" + "="*80)
        print("📊 CLASSIFICATION DATASET EDA")
        print("="*80)

        try:
            # Load data
            X, y = self.loader.load_classification_data(
                n_samples=n_samples,
                force_generate=force_generate,
                split='all'
            )

            # Create full dataframe
            df = X.copy()
            df['Credit_Approved'] = y

            # Create subdirectory for classification
            clf_dir = self.figures_dir / 'classification'
            clf_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n📈 Generating Classification Visualizations...")

            # Print summary statistics
            self._print_classification_summary(df)

            if MATPLOTLIB_AVAILABLE:
                # 1. Target Distribution
                self._plot_target_distribution(df, 'Credit_Approved', clf_dir)

                # 2. Data Quality Report
                self._generate_data_quality_report(df, clf_dir, 'classification')

                # 3. Numeric Feature Distributions
                self._plot_numeric_distributions(df, clf_dir, 'classification')

                # 4. Categorical Feature Analysis
                self._plot_categorical_analysis(df, clf_dir, 'classification')

                # 5. Correlation Analysis
                self._plot_correlation_matrix(df, clf_dir, 'classification')

                # 6. Feature Importance by Target
                self._plot_feature_by_target(df, 'Credit_Approved', clf_dir)

                # 7. Box Plots for Outlier Detection
                self._plot_boxplots(df, clf_dir, 'classification')

                # 8. Missing Values Analysis
                self._plot_missing_values(df, clf_dir, 'classification')

            print(f"\n✅ Classification EDA complete! Figures saved to: {clf_dir}")
            return df

        except Exception as e:
            print(f"\n❌ Error in Classification EDA: {e}")
            return None

    def _print_classification_summary(self, df):
        """Print text summary of classification data"""
        print("\n📊 CLASSIFICATION DATA SUMMARY")
        print("-" * 60)

        # Target distribution
        target_counts = df['Credit_Approved'].value_counts()
        print(f"\nTarget Distribution:")
        print(f"   Approved (1): {target_counts.get(1, 0)} ({target_counts.get(1, 0)/len(df)*100:.1f}%)")
        print(f"   Rejected (0): {target_counts.get(0, 0)} ({target_counts.get(0, 0)/len(df)*100:.1f}%)")

        # Feature info
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        print(f"\nFeature Information:")
        print(f"   Total Features: {len(df.columns)}")
        print(f"   Numeric Features: {len(numeric_cols)}")
        print(f"   Categorical Features: {len(categorical_cols)}")

        # Missing values
        missing_total = df.isnull().sum().sum()
        print(f"\nMissing Values:")
        print(f"   Total Missing: {missing_total} ({missing_total/(len(df)*len(df.columns))*100:.2f}%)")

        # Sample data
        print(f"\nFirst 5 rows:")
        print(df.head())

        # Data types
        print(f"\nData Types:")
        for dtype, count in df.dtypes.value_counts().items():
            print(f"   {dtype}: {count} columns")

    # ============================================================
    # REGRESSION EDA
    # ============================================================

    def analyze_regression(self, target_type: str = 'loan_amount',
                          n_samples: int = 1000,
                          force_generate: bool = False):
        """
        Perform comprehensive EDA for Regression dataset
        """
        print("\n" + "="*80)
        print(f"📈 REGRESSION DATASET EDA ({target_type})")
        print("="*80)

        try:
            # Load data
            X, y = self.loader.load_regression_data(
                target_type=target_type,
                n_samples=n_samples,
                force_generate=force_generate,
                split='train'
            )

            # Create full dataframe
            df = X.copy()
            target_names = {
                'loan_amount': 'Approved_Loan_Amount_EUR',
                'interest_rate': 'Final_Interest_Rate_pct',
                'score_change': 'Predicted_Score_Change'
            }
            target_col = target_names[target_type]
            df[target_col] = y

            # Create subdirectory for regression
            reg_dir = self.figures_dir / f'regression_{target_type}'
            reg_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n📈 Generating Regression Visualizations...")

            # Print summary statistics
            self._print_regression_summary(df, target_col)

            if MATPLOTLIB_AVAILABLE:
                # 1. Target Distribution
                self._plot_regression_target(df, target_col, reg_dir)

                # 2. Data Quality Report
                self._generate_data_quality_report(df, reg_dir, f'regression_{target_type}')

                # 3. Numeric Feature Distributions
                self._plot_numeric_distributions(df, reg_dir, f'regression_{target_type}')

                # 4. Correlation with Target
                self._plot_correlation_with_target(df, target_col, reg_dir)

                # 5. Feature vs Target Scatter Plots
                self._plot_feature_vs_target(df, target_col, reg_dir)

                # 6. Box Plots for Outlier Detection
                self._plot_boxplots(df, reg_dir, f'regression_{target_type}')

                # 7. Missing Values Analysis
                self._plot_missing_values(df, reg_dir, f'regression_{target_type}')

            print(f"\n✅ Regression EDA complete! Figures saved to: {reg_dir}")
            return df

        except Exception as e:
            print(f"\n⚠️  Could not analyze regression for '{target_type}': {e}")
            print(f"   This target may not be available in the current dataset.")
            return None

    def _print_regression_summary(self, df, target_col):
        """Print text summary of regression data"""
        print("\n📊 REGRESSION DATA SUMMARY")
        print("-" * 60)

        # Target statistics
        print(f"\nTarget Statistics ({target_col}):")
        print(f"   Min: {df[target_col].min():.2f}")
        print(f"   Max: {df[target_col].max():.2f}")
        print(f"   Mean: {df[target_col].mean():.2f}")
        print(f"   Median: {df[target_col].median():.2f}")
        print(f"   Std Dev: {df[target_col].std():.2f}")

        # Feature info
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=['object']).columns

        print(f"\nFeature Information:")
        print(f"   Total Features: {len(df.columns)}")
        print(f"   Numeric Features: {len(numeric_cols)}")
        print(f"   Categorical Features: {len(categorical_cols)}")

        # Missing values
        missing_total = df.isnull().sum().sum()
        print(f"\nMissing Values:")
        print(f"   Total Missing: {missing_total} ({missing_total/(len(df)*len(df.columns))*100:.2f}%)")

    # ============================================================
    # TIME SERIES EDA
    # ============================================================

    def analyze_timeseries(self, n_samples: int = 1000,
                          force_generate: bool = False,
                          target_col: str = 'Credit_Approved'):
        """
        Perform comprehensive EDA for Time Series dataset
        """
        print("\n" + "="*80)
        print("⏰ TIME SERIES DATASET EDA")
        print("="*80)

        try:
            # Load data
            result = self.loader.load_timeseries_data(
                n_samples=n_samples,
                force_generate=force_generate,
                target_col=target_col
            )

            if target_col:
                features, target, dates = result
                df = features.copy()
                df[target_col] = target
                df['Date'] = dates
            else:
                df = result
                df['Date'] = pd.date_range(start='2020-01-01', periods=len(df), freq='D')

            # Create subdirectory for time series
            ts_dir = self.figures_dir / 'timeseries'
            ts_dir.mkdir(parents=True, exist_ok=True)

            print(f"\n⏰ Generating Time Series Visualizations...")

            # Print summary
            self._print_timeseries_summary(df, target_col if target_col in df.columns else None)

            if MATPLOTLIB_AVAILABLE:
                # 1. Time Series Plot
                if target_col in df.columns:
                    self._plot_time_series(df, 'Date', target_col, ts_dir)

                # 2. Temporal Patterns
                self._plot_temporal_patterns(df, ts_dir)

                # 3. Rolling Statistics
                if target_col in df.columns:
                    self._plot_rolling_statistics(df, 'Date', target_col, ts_dir)

                # 4. Distribution by Time Periods
                self._plot_distribution_by_time(df, ts_dir)

                # 5. Data Quality Over Time
                self._plot_quality_over_time(df, ts_dir)

                # 6. Autocorrelation Analysis
                if target_col in df.columns:
                    try:
                        self._plot_autocorrelation(df, target_col, ts_dir)
                    except:
                        pass

            print(f"\n✅ Time Series EDA complete! Figures saved to: {ts_dir}")
            return df

        except Exception as e:
            print(f"\n❌ Error in Time Series EDA: {e}")
            return None

    def _print_timeseries_summary(self, df, target_col):
        """Print text summary of time series data"""
        print("\n📊 TIME SERIES DATA SUMMARY")
        print("-" * 60)

        # Date range
        if 'Date' in df.columns:
            print(f"\nTemporal Coverage:")
            print(f"   Start Date: {df['Date'].min()}")
            print(f"   End Date: {df['Date'].max()}")
            print(f"   Total Periods: {len(df)}")

        # Target statistics (if available)
        if target_col and target_col in df.columns:
            print(f"\nTarget Statistics ({target_col}):")
            print(f"   Min: {df[target_col].min():.2f}")
            print(f"   Max: {df[target_col].max():.2f}")
            print(f"   Mean: {df[target_col].mean():.2f}")
            print(f"   Std Dev: {df[target_col].std():.2f}")

        # Missing values
        missing_total = df.isnull().sum().sum()
        print(f"\nData Quality:")
        print(f"   Total Missing: {missing_total} ({missing_total/(len(df)*len(df.columns))*100:.2f}%)")

    # ============================================================
    # VISUALIZATION METHODS (Only if matplotlib is available)
    # ============================================================

    if MATPLOTLIB_AVAILABLE:
        def _plot_target_distribution(self, df, target_col, save_dir):
            """Plot target variable distribution"""
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Count plot
            df[target_col].value_counts().plot(kind='bar', ax=axes[0], color=['#ff6b6b', '#4ecdc4'])
            axes[0].set_title(f'Distribution of {target_col}')
            axes[0].set_xlabel(target_col)
            axes[0].set_ylabel('Count')
            axes[0].tick_params(axis='x', rotation=0)

            # Add value labels on bars
            for i, v in enumerate(df[target_col].value_counts().values):
                axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

            # Pie chart
            df[target_col].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=axes[1],
                                               colors=['#ff6b6b', '#4ecdc4'])
            axes[1].set_title(f'Proportion of {target_col}')
            axes[1].set_ylabel('')

            plt.tight_layout()
            self._save_and_show(fig, save_dir / f'{target_col}_distribution.png')

        def _plot_regression_target(self, df, target_col, save_dir):
            """Plot regression target distribution"""
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # Histogram
            axes[0].hist(df[target_col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='#4ecdc4')
            axes[0].set_title(f'Distribution of {target_col}')
            axes[0].set_xlabel(target_col)
            axes[0].set_ylabel('Frequency')

            # Box plot
            axes[1].boxplot(df[target_col].dropna(), patch_artist=True,
                           boxprops=dict(facecolor='#4ecdc4'))
            axes[1].set_title(f'Box Plot of {target_col}')
            axes[1].set_ylabel(target_col)

            # Density plot
            df[target_col].dropna().plot(kind='density', ax=axes[2], color='#4ecdc4', linewidth=2)
            axes[2].set_title(f'Density Plot of {target_col}')
            axes[2].set_xlabel(target_col)

            plt.tight_layout()
            self._save_and_show(fig, save_dir / f'{target_col}_distribution.png')

        def _generate_data_quality_report(self, df, save_dir, prefix):
            """Generate data quality report with visualizations"""
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))

            # Missing values count
            missing = df.isnull().sum()
            missing = missing[missing > 0]
            if len(missing) > 0:
                missing.plot(kind='bar', ax=axes[0], color='#ff6b6b')
                axes[0].set_title('Missing Values by Column')
                axes[0].set_xlabel('Columns')
                axes[0].set_ylabel('Number of Missing Values')
                axes[0].tick_params(axis='x', rotation=45)

                # Add value labels
                for i, v in enumerate(missing.values):
                    axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')

                # Missing values percentage
                missing_pct = (missing / len(df)) * 100
                missing_pct.plot(kind='bar', ax=axes[1], color='#4ecdc4')
                axes[1].set_title('Missing Values Percentage')
                axes[1].set_xlabel('Columns')
                axes[1].set_ylabel('Missing Percentage (%)')
                axes[1].tick_params(axis='x', rotation=45)

                # Add percentage labels
                for i, v in enumerate(missing_pct.values):
                    axes[1].text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
            else:
                axes[0].text(0.5, 0.5, '✅ No Missing Values', ha='center', va='center', fontsize=20, transform=axes[0].transAxes)
                axes[1].text(0.5, 0.5, '✅ No Missing Values', ha='center', va='center', fontsize=20, transform=axes[1].transAxes)
                axes[0].set_title('Missing Values by Column')
                axes[1].set_title('Missing Values Percentage')

            plt.tight_layout()
            self._save_and_show(fig, save_dir / f'{prefix}_missing_values.png')

        def _plot_numeric_distributions(self, df, save_dir, prefix):
            """Plot distributions of numeric features"""
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            numeric_cols = [col for col in numeric_cols if col not in ['Credit_Approved', 'Approved_Loan_Amount_EUR']]

            if len(numeric_cols) > 0:
                n_cols = min(len(numeric_cols), 6)
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                axes = axes.flatten()

                for i, col in enumerate(numeric_cols[:6]):
                    axes[i].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='#4ecdc4')
                    axes[i].set_title(f'Distribution of {col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('Frequency')
                    axes[i].axvline(df[col].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[col].mean():.2f}')
                    axes[i].legend()

                for i in range(len(numeric_cols[:6]), 6):
                    axes[i].set_visible(False)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'{prefix}_numeric_distributions.png')

        def _plot_categorical_analysis(self, df, save_dir, prefix):
            """Analyze categorical features"""
            categorical_cols = df.select_dtypes(include=['object']).columns

            if len(categorical_cols) > 0:
                n_cols = min(len(categorical_cols), 4)
                fig, axes = plt.subplots(2, 2, figsize=(15, 12))
                axes = axes.flatten()

                for i, col in enumerate(categorical_cols[:4]):
                    counts = df[col].value_counts().head(10)
                    counts.plot(kind='bar', ax=axes[i], color='#4ecdc4')
                    axes[i].set_title(f'Top Categories in {col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('Count')
                    axes[i].tick_params(axis='x', rotation=45)

                    # Add value labels
                    for j, v in enumerate(counts.values):
                        axes[i].text(j, v + 5, str(v), ha='center', fontweight='bold', fontsize=9)

                for i in range(len(categorical_cols[:4]), 4):
                    axes[i].set_visible(False)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'{prefix}_categorical_analysis.png')

        def _plot_correlation_matrix(self, df, save_dir, prefix):
            """Plot correlation matrix"""
            numeric_cols = df.select_dtypes(include=[np.number]).columns

            if len(numeric_cols) > 1:
                corr = df[numeric_cols].corr()

                fig, ax = plt.subplots(figsize=(12, 10))
                mask = np.triu(np.ones_like(corr, dtype=bool))
                sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                           center=0, square=True, linewidths=0.5, ax=ax)
                ax.set_title(f'Feature Correlation Matrix - {prefix}')

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'{prefix}_correlation_matrix.png')

        def _plot_feature_by_target(self, df, target_col, save_dir):
            """Plot feature distributions by target"""
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            numeric_cols = [col for col in numeric_cols if col != target_col]

            if len(numeric_cols) > 0:
                n_cols = min(len(numeric_cols), 6)
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                axes = axes.flatten()

                for i, col in enumerate(numeric_cols[:6]):
                    for label in [0, 1]:
                        data = df[df[target_col] == label][col].dropna()
                        axes[i].hist(data, bins=20, alpha=0.5, label=f'{target_col}={label}')
                    axes[i].set_title(f'{col} by {target_col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel('Frequency')
                    axes[i].legend()

                for i in range(len(numeric_cols[:6]), 6):
                    axes[i].set_visible(False)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'features_by_target.png')

        def _plot_boxplots(self, df, save_dir, prefix):
            """Plot boxplots for outlier detection"""
            numeric_cols = df.select_dtypes(include=[np.number]).columns

            if len(numeric_cols) > 0:
                n_cols = min(len(numeric_cols), 6)
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                axes = axes.flatten()

                for i, col in enumerate(numeric_cols[:6]):
                    df.boxplot(column=col, ax=axes[i], patch_artist=True,
                              boxprops=dict(facecolor='#4ecdc4'))
                    axes[i].set_title(f'Boxplot of {col}')
                    axes[i].set_ylabel(col)

                for i in range(len(numeric_cols[:6]), 6):
                    axes[i].set_visible(False)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'{prefix}_boxplots.png')

        def _plot_correlation_with_target(self, df, target_col, save_dir):
            """Plot correlation of features with target"""
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            numeric_cols = [col for col in numeric_cols if col != target_col]

            if len(numeric_cols) > 0:
                correlations = df[numeric_cols].corrwith(df[target_col]).sort_values()

                fig, ax = plt.subplots(figsize=(10, 8))
                colors = ['#ff6b6b' if x < 0 else '#4ecdc4' for x in correlations.values]
                correlations.plot(kind='barh', ax=ax, color=colors)
                ax.set_title(f'Feature Correlation with {target_col}')
                ax.set_xlabel('Correlation Coefficient')
                ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)

                # Add correlation values
                for i, v in enumerate(correlations.values):
                    ax.text(v + 0.01 if v >= 0 else v - 0.08, i, f'{v:.3f}', va='center', fontweight='bold')

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'correlation_with_target.png')

        def _plot_feature_vs_target(self, df, target_col, save_dir):
            """Plot scatter plots of features vs target"""
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            numeric_cols = [col for col in numeric_cols if col != target_col]

            if len(numeric_cols) > 0:
                n_cols = min(len(numeric_cols), 6)
                fig, axes = plt.subplots(2, 3, figsize=(15, 10))
                axes = axes.flatten()

                for i, col in enumerate(numeric_cols[:6]):
                    axes[i].scatter(df[col], df[target_col], alpha=0.5, c='#4ecdc4')
                    axes[i].set_title(f'{col} vs {target_col}')
                    axes[i].set_xlabel(col)
                    axes[i].set_ylabel(target_col)

                    # Add trend line
                    z = np.polyfit(df[col].dropna(), df[target_col].dropna(), 1)
                    p = np.poly1d(z)
                    axes[i].plot(df[col].sort_values(), p(df[col].sort_values()), "r--", alpha=0.8)

                for i in range(len(numeric_cols[:6]), 6):
                    axes[i].set_visible(False)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'features_vs_target.png')

        def _plot_missing_values(self, df, save_dir, prefix):
            """Plot missing values pattern"""
            missing = df.isnull().sum()
            missing = missing[missing > 0]

            if len(missing) > 0:
                fig, ax = plt.subplots(figsize=(12, 6))
                missing.plot(kind='bar', ax=ax, color='#ff6b6b')
                ax.set_title(f'Missing Values Distribution - {prefix}')
                ax.set_xlabel('Columns')
                ax.set_ylabel('Number of Missing Values')
                ax.tick_params(axis='x', rotation=45)

                # Add value labels
                for i, v in enumerate(missing.values):
                    ax.text(i, v + 5, str(v), ha='center', fontweight='bold')

                plt.tight_layout()
                self._save_and_show(fig, save_dir / f'{prefix}_missing_distribution.png')

        def _plot_time_series(self, df, date_col, target_col, save_dir):
            """Plot time series"""
            fig, ax = plt.subplots(figsize=(14, 6))
            ax.plot(df[date_col], df[target_col], linewidth=1, color='#4ecdc4')
            ax.set_title(f'Time Series Plot - {target_col}')
            ax.set_xlabel('Date')
            ax.set_ylabel(target_col)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            self._save_and_show(fig, save_dir / f'timeseries_{target_col}.png')

        def _plot_temporal_patterns(self, df, save_dir):
            """Plot patterns by time periods"""
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df['Year'] = df['Date'].dt.year
                df['Month'] = df['Date'].dt.month
                df['Quarter'] = df['Date'].dt.quarter
                df['DayOfWeek'] = df['Date'].dt.dayofweek
                df['WeekOfYear'] = df['Date'].dt.isocalendar().week

                fig, axes = plt.subplots(2, 3, figsize=(15, 10))

                # By month
                month_counts = df['Month'].value_counts().sort_index()
                month_counts.plot(kind='bar', ax=axes[0, 0], color='#4ecdc4')
                axes[0, 0].set_title('Applications by Month')
                axes[0, 0].set_xlabel('Month')
                axes[0, 0].set_ylabel('Count')
                for i, v in enumerate(month_counts.values):
                    axes[0, 0].text(i, v + 5, str(v), ha='center', fontweight='bold')

                # By quarter
                quarter_counts = df['Quarter'].value_counts().sort_index()
                quarter_counts.plot(kind='bar', ax=axes[0, 1], color='#ff6b6b')
                axes[0, 1].set_title('Applications by Quarter')
                axes[0, 1].set_xlabel('Quarter')
                axes[0, 1].set_ylabel('Count')
                for i, v in enumerate(quarter_counts.values):
                    axes[0, 1].text(i, v + 5, str(v), ha='center', fontweight='bold')

                # By day of week
                day_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
                day_counts = df['DayOfWeek'].value_counts().sort_index()
                day_counts.index = day_names[:len(day_counts)]
                day_counts.plot(kind='bar', ax=axes[0, 2], color='#95e77e')
                axes[0, 2].set_title('Applications by Day of Week')
                axes[0, 2].set_xlabel('Day')
                axes[0, 2].set_ylabel('Count')
                for i, v in enumerate(day_counts.values):
                    axes[0, 2].text(i, v + 5, str(v), ha='center', fontweight='bold')

                # By week of year
                week_counts = df['WeekOfYear'].value_counts().sort_index()
                week_counts.plot(kind='line', marker='o', ax=axes[1, 0], color='#f9ca24')
                axes[1, 0].set_title('Applications by Week of Year')
                axes[1, 0].set_xlabel('Week Number')
                axes[1, 0].set_ylabel('Count')

                # By year (if multiple years)
                if len(df['Year'].unique()) > 1:
                    year_counts = df['Year'].value_counts().sort_index()
                    year_counts.plot(kind='bar', ax=axes[1, 1], color='#e056fd')
                    axes[1, 1].set_title('Applications by Year')
                    axes[1, 1].set_xlabel('Year')
                    axes[1, 1].set_ylabel('Count')
                    for i, v in enumerate(year_counts.values):
                        axes[1, 1].text(i, v + 5, str(v), ha='center', fontweight='bold')
                else:
                    axes[1, 1].text(0.5, 0.5, 'Single Year Data', ha='center', va='center', fontsize=16, transform=axes[1, 1].transAxes)
                    axes[1, 1].set_title('Applications by Year')

                # Cumulative applications over time
                df_sorted = df.sort_values('Date')
                cumulative = range(1, len(df_sorted) + 1)
                axes[1, 2].plot(df_sorted['Date'], cumulative, color='#badc58', linewidth=2)
                axes[1, 2].set_title('Cumulative Applications Over Time')
                axes[1, 2].set_xlabel('Date')
                axes[1, 2].set_ylabel('Cumulative Count')
                axes[1, 2].tick_params(axis='x', rotation=45)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / 'temporal_patterns.png')

        def _plot_rolling_statistics(self, df, date_col, target_col, save_dir):
            """Plot rolling statistics"""
            df_indexed = df.set_index(date_col).sort_index()

            fig, ax = plt.subplots(figsize=(14, 8))

            # Original
            ax.plot(df_indexed.index, df_indexed[target_col], label='Original', alpha=0.5, color='#7f8c8d')

            # Rolling mean (7 days)
            rolling_mean = df_indexed[target_col].rolling(window=7).mean()
            ax.plot(rolling_mean.index, rolling_mean, label='7-day Rolling Mean', linewidth=2, color='#4ecdc4')

            # Rolling std (7 days)
            rolling_std = df_indexed[target_col].rolling(window=7).std()
            ax.plot(rolling_std.index, rolling_std, label='7-day Rolling Std', linewidth=2, color='#ff6b6b')

            ax.set_title(f'Rolling Statistics - {target_col}')
            ax.set_xlabel('Date')
            ax.set_ylabel(target_col)
            ax.legend()
            ax.grid(True, alpha=0.3)

            plt.tight_layout()
            self._save_and_show(fig, save_dir / 'rolling_statistics.png')

        def _plot_distribution_by_time(self, df, save_dir):
            """Plot distributions by time periods"""
            if 'Credit_Approved' in df.columns and 'Month' in df.columns:
                monthly_approval = df.groupby('Month')['Credit_Approved'].mean()

                fig, ax = plt.subplots(figsize=(12, 6))
                monthly_approval.plot(kind='bar', ax=ax, color='#4ecdc4')
                ax.set_title('Approval Rate by Month')
                ax.set_xlabel('Month')
                ax.set_ylabel('Approval Rate')
                ax.set_ylim(0, 1)
                ax.tick_params(axis='x', rotation=0)

                # Add percentage labels
                for i, v in enumerate(monthly_approval.values):
                    ax.text(i, v + 0.02, f'{v:.1%}', ha='center', fontweight='bold')

                plt.tight_layout()
                self._save_and_show(fig, save_dir / 'approval_by_month.png')

        def _plot_quality_over_time(self, df, save_dir):
            """Plot data quality metrics over time"""
            if 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df['YearMonth'] = df['Date'].dt.to_period('M')

                # Missing values over time
                missing_by_month = df.groupby('YearMonth').apply(
                    lambda x: x.isnull().sum().sum()
                )

                fig, ax = plt.subplots(figsize=(12, 6))
                missing_by_month.plot(kind='line', marker='o', ax=ax, color='#ff6b6b', linewidth=2, markersize=8)
                ax.set_title('Missing Values Over Time')
                ax.set_xlabel('Year-Month')
                ax.set_ylabel('Number of Missing Values')
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3)

                # Add value labels
                for i, (idx, val) in enumerate(missing_by_month.items()):
                    ax.text(i, val + 5, str(val), ha='center', fontweight='bold', fontsize=9)

                plt.tight_layout()
                self._save_and_show(fig, save_dir / 'quality_over_time.png')

        def _plot_autocorrelation(self, df, target_col, save_dir):
            """Plot autocorrelation"""
            try:
                from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

                fig, axes = plt.subplots(1, 2, figsize=(15, 5))

                # ACF plot
                plot_acf(df[target_col].dropna(), lags=30, ax=axes[0], alpha=0.05)
                axes[0].set_title('Autocorrelation Function (ACF)')
                axes[0].set_xlabel('Lags')
                axes[0].set_ylabel('Autocorrelation')

                # PACF plot
                plot_pacf(df[target_col].dropna(), lags=30, ax=axes[1], alpha=0.05)
                axes[1].set_title('Partial Autocorrelation Function (PACF)')
                axes[1].set_xlabel('Lags')
                axes[1].set_ylabel('Partial Autocorrelation')

                plt.tight_layout()
                self._save_and_show(fig, save_dir / 'autocorrelation.png')
            except ImportError:
                print("   ⚠️  statsmodels not installed. Install with: pip install statsmodels")
            except Exception as e:
                print(f"   ⚠️  Could not plot autocorrelation: {e}")

    # ============================================================
    # COMPREHENSIVE ANALYSIS
    # ============================================================

    def run_full_analysis(self, n_samples: int = 1000, force_generate: bool = False):
        """
        Run complete EDA for all dataset types
        """
        print("\n" + "="*80)
        print("🚀 RUNNING FULL EDA ANALYSIS")
        print("="*80)

        # Classification Analysis
        self.analyze_classification(n_samples, force_generate)

        # Regression Analysis (only loan_amount is available in existing data)
        regression_targets = ['loan_amount']  # Add more as data becomes available
        for target in regression_targets:
            self.analyze_regression(target, n_samples, force_generate)

        # Time Series Analysis
        self.analyze_timeseries(n_samples, force_generate, target_col='Credit_Approved')

        print("\n" + "="*80)
        print("✅ FULL EDA ANALYSIS COMPLETE!")
        print(f"📁 All figures saved to: {self.figures_dir}")
        print("="*80)


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Initialize EDA analyzer
    eda = CreditDataEDA(random_seed=42, show_plots=False)

    # Run complete analysis (only available targets)
    eda.run_full_analysis(n_samples=1000, force_generate=False)