# src/core/processing/loader.py
"""
Dataset Loader for German Credit Risk Suite
Automatically loads existing datasets or generates them if not found
Supports Classification, Regression, and Time Series tasks
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
from typing import Tuple, Optional, Union, Dict, Any
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

# With:
from src.core.data_generate.data_generator import GermanCreditDataFactory  # type: ignore  # noqa: E402
from src.core.utils.paths import path_lab  # type: ignore  # noqa: E402  # type: ignore  # noqa: E402


class DataLoader:
    """
    Universal Data Loader for German Credit Risk Suite
    Automatically loads existing datasets or generates new ones
    """

    def __init__(self, random_seed: int = 42, nan_ratio: float = 0.05):
        """
        Initialize the DataLoader

        Parameters:
        -----------
        random_seed : int
            Random seed for reproducibility
        nan_ratio : float
            Ratio of missing values (0-1)
        """
        self.random_seed = random_seed
        self.nan_ratio = nan_ratio
        self.generator = None
        self.df = None
        self.data_info = {}

        print("📂 DataLoader Initialized")
        print(f"   ├── Random Seed: {random_seed}")
        print(f"   ├── NaN Ratio: {nan_ratio:.1%}")
        print(f"   └── Data Path: {path_lab.data_raw}")

    # ============================================================
    # CLASSIFICATION DATA LOADERS
    # ============================================================

    def load_classification_data(self,
                                 n_samples: int = 1000,
                                 force_generate: bool = False,
                                 split: str = 'all') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load classification dataset (Credit Approval Prediction)

        Parameters:
        -----------
        n_samples : int
            Number of samples (used only if generating new data)
        force_generate : bool
            Force generation even if data exists
        split : str
            'all', 'train', 'validation', or 'test'

        Returns:
        --------
        Tuple[pd.DataFrame, pd.Series]
            Features and target (Credit_Approved)
        """
        print("\n" + "="*60)
        print("📊 LOADING CLASSIFICATION DATA")
        print("="*60)

        # Define file paths
        if split == 'all':
            data_file = path_lab.data_raw / 'german_credit_ml.csv'
        else:
            data_file = path_lab.data_raw / f'german_credit_classification_{split}.csv'

        # Check if data exists
        if not force_generate and data_file.exists():
            print(f"✅ Loading existing data: {data_file.name}")
            df = pd.read_csv(data_file)

            if split == 'all':
                # For full dataset, identify target column
                target_col = 'Credit_Approved'
                if target_col in df.columns:
                    X = df.drop(columns=[target_col, 'Data_Split'], errors='ignore')
                    y = df[target_col]
                else:
                    raise ValueError(f"Target column '{target_col}' not found in dataset")
            else:
                # For split files, target is already included
                target_col = 'Credit_Approved'
                X = df.drop(columns=[target_col], errors='ignore')
                y = df[target_col]

            print(f"   ├── Samples: {len(X)}")
            print(f"   ├── Features: {len(X.columns)}")
            print(f"   └── Target distribution: 0={sum(y==0)}, 1={sum(y==1)} ({y.mean():.1%} approved)")

            return X, y

        # Generate new data
        print(f"🔄 Generating new classification data ({n_samples} samples)...")
        return self._generate_and_load_classification(n_samples, split)

    def _generate_and_load_classification(self, n_samples: int, split: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Generate new classification data"""

        # Initialize generator
        self.generator = GermanCreditDataFactory(
            n_samples=n_samples,
            random_seed=self.random_seed,
            nan_ratio=self.nan_ratio,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15
        )

        # Generate data without time series
        self.df = self.generator.generate(include_time_series=False)

        # Save full dataset
        self.generator.save('german_credit_ml.csv')

        # Save splits
        self.generator.save_splits('german_credit')

        # Load the requested split
        if split == 'all':
            X, y = self.generator.get_classification_data(split='all')
        else:
            X, y = self.generator.get_classification_data(split=split)

        print(f"   ✅ Generated {len(X)} samples")
        return X, y

    # ============================================================
    # REGRESSION DATA LOADERS
    # ============================================================

    def load_regression_data(self,
                            target_type: str = 'loan_amount',
                            n_samples: int = 1000,
                            force_generate: bool = False,
                            split: str = 'train') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load regression dataset

        Parameters:
        -----------
        target_type : str
            'loan_amount', 'interest_rate', or 'score_change'
        n_samples : int
            Number of samples (used only if generating new data)
        force_generate : bool
            Force generation even if data exists
        split : str
            'train', 'test', or 'all'

        Returns:
        --------
        Tuple[pd.DataFrame, pd.Series]
            Features and target
        """
        print("\n" + "="*60)
        print(f"📈 LOADING REGRESSION DATA ({target_type})")
        print("="*60)

        # Define file path based on split
        if split in ['train', 'test']:
            data_file = path_lab.data_raw / f'german_credit_regression_loan_{split}.csv'
        else:
            data_file = path_lab.data_raw / 'german_credit_ml.csv'

        # Check if data exists
        if not force_generate and data_file.exists():
            print(f"✅ Loading existing data: {data_file.name}")
            df = pd.read_csv(data_file)

            # Identify target column
            target_map = {
                'loan_amount': 'Approved_Loan_Amount_EUR',
                'interest_rate': 'Final_Interest_Rate_pct',
                'score_change': 'Predicted_Score_Change'
            }
            target_col = target_map[target_type]

            if target_col in df.columns:
                X = df.drop(columns=[target_col, 'Data_Split'], errors='ignore')
                y = df[target_col]
                # Remove rows with NaN targets
                mask = y.notna()
                X = X[mask]
                y = y[mask]
            else:
                raise ValueError(f"Target column '{target_col}' not found in dataset")

            print(f"   ├── Samples: {len(X)}")
            print(f"   ├── Features: {len(X.columns)}")
            print(f"   └── Target range: [{y.min():.2f}, {y.max():.2f}]")

            return X, y

        # Generate new data
        print(f"🔄 Generating new regression data ({n_samples} samples)...")
        return self._generate_and_load_regression(target_type, n_samples, split)

    def _generate_and_load_regression(self, target_type: str, n_samples: int, split: str) -> Tuple[pd.DataFrame, pd.Series]:
        """Generate new regression data"""

        # Initialize generator
        self.generator = GermanCreditDataFactory(
            n_samples=n_samples,
            random_seed=self.random_seed,
            nan_ratio=self.nan_ratio,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15
        )

        # Generate data
        self.df = self.generator.generate(include_time_series=False)

        # Save datasets
        self.generator.save('german_credit_ml.csv')
        self.generator.save_splits('german_credit')

        # Load regression data
        X, y = self.generator.get_regression_data(target_type=target_type, split=split)

        print(f"   ✅ Generated {len(X)} samples")
        return X, y

    # ============================================================
    # TIME SERIES DATA LOADERS
    # ============================================================

    def load_timeseries_data(self,
                            n_samples: int = 1000,
                            force_generate: bool = False,
                            target_col: Optional[str] = None) -> Union[
                                Tuple[pd.DataFrame, pd.Series, pd.Series],
                                pd.DataFrame
                            ]:
        """
        Load time series dataset

        Parameters:
        -----------
        n_samples : int
            Number of samples (used only if generating new data)
        force_generate : bool
            Force generation even if data exists
        target_col : str, optional
            Target column for prediction (e.g., 'Credit_Approved', 'Loan_Amount_Requested_EUR')

        Returns:
        --------
        If target_col is provided:
            Tuple[pd.DataFrame, pd.Series, pd.Series]
                Features, target, dates
        Otherwise:
            pd.DataFrame
                Time series identifiers only
        """
        print("\n" + "="*60)
        print("⏰ LOADING TIME SERIES DATA")
        print("="*60)

        # Define file path
        data_file = path_lab.data_raw / 'german_credit_timeseries.csv'

        # Check if data exists
        if not force_generate and data_file.exists():
            print(f"✅ Loading existing data: {data_file.name}")
            df = pd.read_csv(data_file)

            # Convert date column
            if 'Application_Date' in df.columns:
                df['Application_Date'] = pd.to_datetime(df['Application_Date'])
                df = df.sort_values('Application_Date')

            print(f"   ├── Samples: {len(df)}")
            print(f"   ├── Date Range: {df['Application_Date'].min()} to {df['Application_Date'].max()}")
            print(f"   └── Features: {len(df.columns)}")

            if target_col:
                if target_col in df.columns:
                    # Prepare features (exclude target and time identifiers for modeling)
                    exclude_cols = [target_col, 'Application_Date', 'Year', 'Month', 'Quarter', 'Season', 'Data_Split']
                    features = df.drop(columns=[col for col in exclude_cols if col in df.columns], errors='ignore')
                    target = df[target_col]
                    dates = df['Application_Date']

                    print(f"\n   🎯 Target: {target_col}")
                    print(f"   ├── Features shape: {features.shape}")
                    print(f"   └── Target range: [{target.min()}, {target.max()}]")

                    return features, target, dates
                else:
                    raise ValueError(f"Target column '{target_col}' not found in dataset")
            else:
                # Return time series identifiers
                ts_columns = ['Application_Date', 'Year', 'Month', 'Quarter', 'Season']
                ts_data = df[[col for col in ts_columns if col in df.columns]]
                print(f"\n   📅 Time Series Identifiers: {list(ts_data.columns)}")
                return ts_data

        # Generate new data
        print(f"🔄 Generating new time series data ({n_samples} samples)...")
        return self._generate_and_load_timeseries(n_samples, target_col)

    def _generate_and_load_timeseries(self, n_samples: int, target_col: Optional[str]) -> Union[
        Tuple[pd.DataFrame, pd.Series, pd.Series],
        pd.DataFrame
    ]:
        """Generate new time series data"""

        # Initialize generator
        self.generator = GermanCreditDataFactory(
            n_samples=n_samples,
            random_seed=self.random_seed,
            nan_ratio=self.nan_ratio,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15
        )

        # Generate data WITH time series
        self.df = self.generator.generate(include_time_series=True)

        # Save dataset
        self.generator.save('german_credit_timeseries.csv')

        # Return requested data
        if target_col:
            features, target, dates = self.generator.get_time_series_data(target_col=target_col, split='all')
            print(f"   ✅ Generated {len(features)} samples")
            return features, target, dates
        else:
            ts_data = self.generator.get_time_series_data(split='all')
            print(f"   ✅ Generated time series identifiers")
            return ts_data

    # ============================================================
    # UTILITY METHODS
    # ============================================================

    def check_data_availability(self) -> Dict[str, bool]:
        """
        Check which datasets are already available

        Returns:
        --------
        Dict[str, bool]
            Dictionary with dataset names and availability status
        """
        print("\n" + "="*60)
        print("🔍 CHECKING DATA AVAILABILITY")
        print("="*60)

        datasets = {
            'ML Full Dataset': path_lab.data_raw / 'german_credit_ml.csv',
            'Time Series Dataset': path_lab.data_raw / 'german_credit_timeseries.csv',
            'Classification Train': path_lab.data_raw / 'german_credit_classification_train.csv',
            'Classification Validation': path_lab.data_raw / 'german_credit_classification_validation.csv',
            'Classification Test': path_lab.data_raw / 'german_credit_classification_test.csv',
            'Regression Train': path_lab.data_raw / 'german_credit_regression_loan_train.csv',
            'Regression Test': path_lab.data_raw / 'german_credit_regression_loan_test.csv'
        }

        availability = {}
        for name, path in datasets.items():
            exists = path.exists()
            availability[name] = exists
            status = "✅" if exists else "❌"
            if exists:
                size = path.stat().st_size / 1024
                print(f"   {status} {name:<25} ({size:.2f} KB)")
            else:
                print(f"   {status} {name:<25}")

        return availability

    def get_data_summary(self) -> pd.DataFrame:
        """
        Get summary of all available datasets

        Returns:
        --------
        pd.DataFrame
            Summary dataframe with dataset information
        """
        summary_data = []

        for file_path in path_lab.data_raw.glob('*.csv'):
            try:
                df = pd.read_csv(file_path, nrows=5)
                summary_data.append({
                    'Dataset': file_path.name,
                    'Size_KB': file_path.stat().st_size / 1024,
                    'Columns': len(df.columns),
                    'Has_Missing': df.isnull().any().any(),
                    'Modified': datetime.fromtimestamp(file_path.stat().st_mtime).strftime('%Y-%m-%d %H:%M')
                })
            except Exception as e:
                summary_data.append({
                    'Dataset': file_path.name,
                    'Size_KB': file_path.stat().st_size / 1024,
                    'Columns': 'Error',
                    'Has_Missing': 'Error',
                    'Modified': 'Error'
                })

        return pd.DataFrame(summary_data)

    def get_data_info(self, dataset_name: str = 'german_credit_ml.csv') -> Dict[str, Any]:
        """
        Get detailed information about a specific dataset

        Parameters:
        -----------
        dataset_name : str
            Name of the dataset file

        Returns:
        --------
        Dict[str, Any]
            Dictionary with dataset information
        """
        file_path = path_lab.data_raw / dataset_name

        if not file_path.exists():
            return {'error': f'Dataset {dataset_name} not found'}

        df = pd.read_csv(file_path)

        info = {
            'name': dataset_name,
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'missing_total': df.isnull().sum().sum(),
            'memory_mb': df.memory_usage(deep=True).sum() / 1024**2
        }

        # Add numeric column statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            info['numeric_stats'] = df[numeric_cols].describe().to_dict()

        return info


# ============================================================
# CONVENIENCE FUNCTIONS
# ============================================================

def load_classification(n_samples: int = 1000,
                       force_generate: bool = False,
                       split: str = 'all') -> Tuple[pd.DataFrame, pd.Series]:
    """Convenience function to load classification data"""
    loader = DataLoader()
    return loader.load_classification_data(n_samples, force_generate, split)


def load_regression(target_type: str = 'loan_amount',
                   n_samples: int = 1000,
                   force_generate: bool = False,
                   split: str = 'train') -> Tuple[pd.DataFrame, pd.Series]:
    """Convenience function to load regression data"""
    loader = DataLoader()
    return loader.load_regression_data(target_type, n_samples, force_generate, split)


def load_timeseries(n_samples: int = 1000,
                   force_generate: bool = False,
                   target_col: Optional[str] = None):
    """Convenience function to load time series data"""
    loader = DataLoader()
    return loader.load_timeseries_data(n_samples, force_generate, target_col)


def check_data() -> Dict[str, bool]:
    """Convenience function to check data availability"""
    loader = DataLoader()
    return loader.check_data_availability()


# ============================================================
# TEST AND EXAMPLES
# ============================================================

if __name__ == "__main__":
    # Test the DataLoader
    print("\n" + "="*80)
    print("🧪 TESTING DATALOADER")
    print("="*80)

    # Initialize loader
    loader = DataLoader(random_seed=42, nan_ratio=0.05)

    # Check available data
    availability = loader.check_data_availability()

    # Load classification data (will generate if not exists)
    print("\n" + "="*60)
    X_clf, y_clf = loader.load_classification_data(n_samples=500, split='train')

    # Load regression data
    X_reg, y_reg = loader.load_regression_data(target_type='loan_amount', split='train')

    # Load time series data
    ts_data = loader.load_timeseries_data(n_samples=500)

    # Get data summary
    print("\n" + "="*60)
    print("📊 DATA SUMMARY")
    print("="*60)
    summary = loader.get_data_summary()
    print(summary.to_string())

    print("\n✅ DataLoader test complete!")