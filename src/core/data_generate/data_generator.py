# src/core/data_generate/data_generator.py
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from sklearn.model_selection import train_test_split
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# Import PathLab from utils
import sys

sys.path.append(str(Path(__file__).parent.parent.parent))
from src.core.utils.paths import PathLab


class GermanCreditDataFactory:
    """
    German Credit Data Factory - Synthetic Banking Dataset Generator
    for Credit Risk Assessment (Classification, Regression & Time Series)
    """

    def __init__(self, n_samples=1000, random_seed=42, nan_ratio=0.05,
                 train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Initialize the data generator

        Parameters:
        -----------
        n_samples : int
            Number of samples to generate
        random_seed : int
            Seed for reproducibility
        nan_ratio : float
            Ratio of missing values to introduce (0 to 1)
        train_ratio : float
            Proportion of data for training (default: 0.7)
        val_ratio : float
            Proportion of data for validation (default: 0.15)
        test_ratio : float
            Proportion of data for testing (default: 0.15)
        """
        self.n_samples = n_samples
        self.random_seed = random_seed
        self.nan_ratio = nan_ratio
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.df = None
        self.paths = PathLab()

        # Time series identifiers (optional, only for time series tasks)
        self.time_series_columns = ['Application_Date', 'Year', 'Month', 'Quarter', 'Season']

        # Split indices
        self.train_idx = None
        self.val_idx = None
        self.test_idx = None

        np.random.seed(random_seed)
        random.seed(random_seed)

        print(f"✅ German Credit Data Factory Initialized")
        print(f"   ├── Samples: {n_samples}")
        print(f"   ├── Random Seed: {random_seed}")
        print(f"   ├── NaN Ratio: {nan_ratio:.1%}")
        print(f"   ├── Split Ratio: {train_ratio:.0%}/{val_ratio:.0%}/{test_ratio:.0%}")
        print(f"   └── Time Series Columns: {', '.join(self.time_series_columns)}")

    def generate(self, include_time_series=False):
        """
        Generate complete dataset

        Parameters:
        -----------
        include_time_series : bool
            If True, includes time series identifiers (date columns)
            If False, excludes time series columns for standard ML tasks
        """
        print("\n🏦 Generating German Credit Dataset...")

        self._generate_base_data(include_time_series)
        self._add_correlations()
        self._add_target_variables()
        self._introduce_missing_values()
        self._format_data()

        # Split data into train/val/test
        self._split_data()

        print(f"\n✅ Dataset Generated Successfully!")
        print(f"   ├── Shape: {self.df.shape}")
        print(f"   ├── Features: {len(self.df.columns)}")
        print(f"   ├── Missing Values: {self.df.isnull().sum().sum()}")
        print(f"   ├── Time Series Enabled: {include_time_series}")
        print(f"   └── Split Sizes: Train={len(self.train_idx)}, Val={len(self.val_idx)}, Test={len(self.test_idx)}")

        return self.df

    def _generate_base_data(self, include_time_series=False):
        """Generate base synthetic data"""
        data = {
            # Customer Identifiers
            'Customer_ID': [f'CUST{str(i).zfill(5)}' for i in range(1, self.n_samples + 1)],

            # Demographic Information
            'Age': np.random.randint(18, 75, self.n_samples),
            'Gender': np.random.choice(['Male', 'Female'], self.n_samples, p=[0.7, 0.3]),
            'Marital_Status': np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'],
                                               self.n_samples, p=[0.45, 0.4, 0.1, 0.05]),
            'Dependents': np.random.choice([0, 1, 2, 3, 4], self.n_samples, p=[0.3, 0.3, 0.25, 0.1, 0.05]),

            # Employment & Financial
            'Employment_Years': self._generate_employment_years(),
            'Job_Type': np.random.choice(['Unskilled', 'Skilled', 'Management', 'Self-Employed', 'Retired', 'Student'],
                                         self.n_samples, p=[0.2, 0.35, 0.2, 0.1, 0.1, 0.05]),
            'Monthly_Income_EUR': self._generate_monthly_income(),

            # Housing & Assets
            'Housing_Type': np.random.choice(['Own', 'Rent', 'Free', 'Mortgage'],
                                             self.n_samples, p=[0.55, 0.35, 0.07, 0.03]),
            'Property_Value_EUR': self._generate_property_value(),
            'Years_At_Current_Address': np.random.randint(1, 30, self.n_samples),

            # Banking & Credit History
            'Has_Existing_Loan': np.random.choice([0, 1], self.n_samples, p=[0.6, 0.4]),
            'Credit_Card_Utilization_pct': np.random.uniform(0, 95, self.n_samples).round(1),
            'Num_Closed_Accounts_Last_Year': np.random.choice([0, 1, 2, 3, 4, 5],
                                                              self.n_samples, p=[0.6, 0.2, 0.1, 0.05, 0.03, 0.02]),
            'Num_Late_Payments_Last_2Y': np.random.choice([0, 1, 2, 3, 4, 5, 6],
                                                          self.n_samples, p=[0.7, 0.15, 0.07, 0.04, 0.02, 0.01, 0.01]),

            # Savings & Checking
            'Savings_Account_Balance_EUR': self._generate_savings_balance(),
            'Checking_Account_Balance_EUR': self._generate_checking_balance(),
            'Has_Other_Bank_Accounts': np.random.choice([0, 1], self.n_samples, p=[0.4, 0.6]),

            # Loan Application Details
            'Loan_Purpose': np.random.choice(['Car', 'Education', 'Furniture/Equipment', 'Radio/TV',
                                              'Business', 'Repairs', 'Domestic Appliances', 'Vacation/Others'],
                                             self.n_samples, p=[0.25, 0.1, 0.2, 0.15, 0.12, 0.08, 0.05, 0.05]),
            'Loan_Duration_Months': np.random.choice([6, 12, 18, 24, 36, 48, 60, 72],
                                                     self.n_samples, p=[0.1, 0.2, 0.15, 0.2, 0.15, 0.1, 0.07, 0.03]),
            'Interest_Rate_Proposed_pct': np.random.uniform(3.5, 12.5, self.n_samples).round(2),

            # Risk & Scoring
            'Internal_Credit_Score': np.random.randint(300, 850, self.n_samples),
            'Previous_Default_Flag': np.random.choice([0, 1], self.n_samples, p=[0.85, 0.15]),

            # Branch Information
            'Branch_Code': np.random.choice(['BR001', 'BR002', 'BR003', 'BR004', 'BR005',
                                             'BR006', 'BR007', 'BR008', 'BR009', 'BR010'], self.n_samples),
            'Loan_Advisor_ID': np.random.choice([f'LA{str(i).zfill(3)}' for i in range(1, 31)], self.n_samples),
        }

        # Add time series columns only if requested
        if include_time_series:
            # Generate application dates spread over 2 years
            start_date = datetime.now() - timedelta(days=730)
            end_date = datetime.now()
            date_range = (end_date - start_date).days
            random_days = np.random.randint(0, date_range, self.n_samples)
            application_dates = [start_date + timedelta(days=int(d)) for d in random_days]

            time_data = {
                'Application_Date': application_dates,
                'Year': [d.year for d in application_dates],
                'Month': [d.month for d in application_dates],
                'Quarter': [f'Q{(d.month - 1) // 3 + 1}' for d in application_dates],
                'Season': [self._get_season(d.month) for d in application_dates]
            }
            data.update(time_data)

        self.df = pd.DataFrame(data)

    def _get_season(self, month):
        """Get season from month"""
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'

    def _generate_employment_years(self):
        years = list(range(0, 51))
        probs = [0.05] + [0.04] * 4 + [0.03] * 6 + [0.02] * 10 + [0.01] * 30
        probs = probs[:len(years)]
        probs = probs / np.sum(probs)
        return np.random.choice(years, self.n_samples, p=probs)

    def _generate_monthly_income(self):
        incomes = [1200, 1500, 1800, 2000, 2500, 3000, 3500, 4000, 4500,
                   5000, 6000, 7000, 8000, 9000, 10000, 12000, 15000]
        probs = [0.1, 0.12, 0.1, 0.12, 0.12, 0.1, 0.08, 0.06, 0.05,
                 0.04, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01]
        return np.random.choice(incomes, self.n_samples, p=probs)

    def _generate_property_value(self):
        values = [50000, 75000, 100000, 150000, 200000, 250000, 300000, 400000, 500000, 750000, 1000000]
        probs = [0.15, 0.15, 0.2, 0.15, 0.1, 0.08, 0.06, 0.04, 0.03, 0.02, 0.02]
        return np.random.choice(values, self.n_samples, p=probs)

    def _generate_savings_balance(self):
        balances = [0, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
        probs = [0.2, 0.15, 0.15, 0.1, 0.1, 0.1, 0.08, 0.07, 0.05]
        return np.random.choice(balances, self.n_samples, p=probs)

    def _generate_checking_balance(self):
        balances = [-500, 0, 500, 1000, 2500, 5000, 10000, 20000]
        probs = [0.05, 0.25, 0.2, 0.15, 0.15, 0.1, 0.07, 0.03]
        return np.random.choice(balances, self.n_samples, p=probs)

    def _add_correlations(self):
        """Add realistic correlations"""
        self.df['Existing_Loan_Amount_EUR'] = np.where(
            self.df['Has_Existing_Loan'] == 1,
            np.random.randint(1000, 25000, self.n_samples), 0
        )

        self.df['Existing_Loan_Remaining_Months'] = np.where(
            self.df['Has_Existing_Loan'] == 1,
            np.random.randint(1, 60, self.n_samples), 0
        )

        self.df['Total_Debt_EUR'] = [
            random.randint(0, income * 36) for income in self.df['Monthly_Income_EUR']
        ]

        self.df['Debt_to_Income_Ratio'] = (
                (self.df['Total_Debt_EUR'] / self.df['Monthly_Income_EUR']) * 100
        ).round(1)

        income_multiplier = np.random.uniform(0.5, 8, self.n_samples)
        self.df['Loan_Amount_Requested_EUR'] = (
                self.df['Monthly_Income_EUR'] * income_multiplier
        ).astype(int)

        self.df['Loan_to_Income_Ratio'] = (
                (self.df['Loan_Amount_Requested_EUR'] / self.df['Monthly_Income_EUR']) * 100
        ).round(1)

        # Older customers have higher savings
        mask_old = self.df['Age'] > 55
        self.df.loc[mask_old, 'Savings_Account_Balance_EUR'] = (
                self.df.loc[mask_old, 'Savings_Account_Balance_EUR'] * 1.5
        ).astype(int)

    def _add_target_variables(self):
        """Add targets for classification and regression"""
        # Classification Target - Ensure no NaN values
        # Create risk categories based on credit score
        self.df['Risk_Category'] = pd.cut(
            self.df['Internal_Credit_Score'],
            bins=[300, 550, 670, 740, 850],
            labels=['Very High', 'High', 'Medium', 'Low'],
            include_lowest=True  # This ensures the lowest bin includes the left edge
        )

        # Fill any NaN values that might occur (shouldn't happen with include_lowest=True)
        self.df['Risk_Category'] = self.df['Risk_Category'].fillna('Medium')

        # Define approval probabilities by risk category
        risk_approval_map = {'Low': 0.95, 'Medium': 0.75, 'High': 0.45, 'Very High': 0.2}

        # Generate approval decisions based on risk category
        self.df['Credit_Approved'] = [
            np.random.choice([1, 0], p=[risk_approval_map[risk], 1 - risk_approval_map[risk]])
            for risk in self.df['Risk_Category']
        ]

        # Regression Targets
        self.df['Approved_Loan_Amount_EUR'] = self.df.apply(
            lambda row: row['Loan_Amount_Requested_EUR'] if row['Credit_Approved'] == 1 else 0,
            axis=1
        )

        self.df['Final_Interest_Rate_pct'] = self.df.apply(
            lambda row: row['Interest_Rate_Proposed_pct'] * np.random.uniform(0.8, 1.1)
            if row['Credit_Approved'] == 1 else np.nan,
            axis=1
        )

        self.df['Predicted_Score_Change'] = np.random.randint(-50, 100, self.n_samples)

        # Numeric risk score
        risk_mapping = {'Low': 4, 'Medium': 3, 'High': 2, 'Very High': 1}
        self.df['Risk_Score_Numeric'] = self.df['Risk_Category'].map(risk_mapping)

    def _introduce_missing_values(self):
        """Introduce missing values AFTER creating target variables"""
        if self.nan_ratio > 0:
            # These columns can have missing values (excluding target columns)
            nan_columns = [
                'Savings_Account_Balance_EUR', 'Checking_Account_Balance_EUR',
                'Existing_Loan_Amount_EUR', 'Credit_Card_Utilization_pct',
                'Num_Late_Payments_Last_2Y', 'Employment_Years', 'Property_Value_EUR'
            ]

            for col in nan_columns:
                if col in self.df.columns:
                    mask = np.random.random(self.n_samples) < self.nan_ratio
                    self.df.loc[mask, col] = np.nan

            # Categorical columns that can have missing values
            cat_nan_columns = ['Marital_Status', 'Job_Type', 'Housing_Type']
            for col in cat_nan_columns:
                if col in self.df.columns:
                    mask = np.random.random(self.n_samples) < (self.nan_ratio / 2)
                    self.df.loc[mask, col] = np.nan

    def _format_data(self):
        """Format data types"""
        if 'Application_Date' in self.df.columns:
            self.df['Application_Date'] = pd.to_datetime(self.df['Application_Date']).dt.strftime('%Y-%m-%d')

        # Ensure target columns don't have NaN where they shouldn't
        self.df['Credit_Approved'] = self.df['Credit_Approved'].fillna(0).astype(int)
        self.df['Risk_Score_Numeric'] = self.df['Risk_Score_Numeric'].fillna(2).astype(int)

    def _split_data(self):
        """Split data into train/validation/test sets"""
        indices = np.arange(self.n_samples)

        # First split: train vs temp (val + test)
        train_size = int(self.n_samples * self.train_ratio)
        temp_size = self.n_samples - train_size

        self.train_idx, temp_idx = train_test_split(
            indices, train_size=train_size, random_state=self.random_seed
        )

        # Second split: val vs test
        val_prop = self.val_ratio / (self.val_ratio + self.test_ratio) if (
                                                                                      self.val_ratio + self.test_ratio) > 0 else 0.5
        self.val_idx, self.test_idx = train_test_split(
            temp_idx, train_size=int(len(temp_idx) * val_prop), random_state=self.random_seed
        )

        # Add split column to dataframe
        split_labels = np.full(self.n_samples, 'unknown', dtype=object)
        split_labels[self.train_idx] = 'train'
        split_labels[self.val_idx] = 'validation'
        split_labels[self.test_idx] = 'test'
        self.df['Data_Split'] = split_labels

    def save(self, filename='german_credit_enhanced.csv'):
        """Save dataset to raw data folder"""
        filepath = self.paths.get_raw_data_path(filename)
        self.df.to_csv(filepath, index=False)
        print(f"\n💾 Dataset saved: {filepath}")
        return filepath

    def save_splits(self, base_filename='german_credit'):
        """
        Save train/validation/test splits as separate CSV files in raw data folder

        Parameters:
        -----------
        base_filename : str
            Base name for the split files
        """
        # Classification splits
        X_train, y_train = self.get_classification_data(split='train')
        X_val, y_val = self.get_classification_data(split='validation')
        X_test, y_test = self.get_classification_data(split='test')

        # Combine features and target for each split
        train_clf = X_train.copy()
        train_clf['Credit_Approved'] = y_train
        train_clf['Data_Split'] = 'train'

        val_clf = X_val.copy()
        val_clf['Credit_Approved'] = y_val
        val_clf['Data_Split'] = 'validation'

        test_clf = X_test.copy()
        test_clf['Credit_Approved'] = y_test
        test_clf['Data_Split'] = 'test'

        # Save classification splits to raw data folder
        train_clf_path = self.paths.get_raw_data_path(f'{base_filename}_classification_train.csv')
        val_clf_path = self.paths.get_raw_data_path(f'{base_filename}_classification_validation.csv')
        test_clf_path = self.paths.get_raw_data_path(f'{base_filename}_classification_test.csv')

        train_clf.to_csv(train_clf_path, index=False)
        val_clf.to_csv(val_clf_path, index=False)
        test_clf.to_csv(test_clf_path, index=False)

        print(f"\n💾 Classification splits saved to raw data folder:")
        print(f"   ├── {train_clf_path.name} ({len(train_clf)} samples)")
        print(f"   ├── {val_clf_path.name} ({len(val_clf)} samples)")
        print(f"   └── {test_clf_path.name} ({len(test_clf)} samples)")

        # Regression splits (loan amount)
        X_train_reg, y_train_reg = self.get_regression_data(target_type='loan_amount', split='train')
        X_test_reg, y_test_reg = self.get_regression_data(target_type='loan_amount', split='test')

        if len(X_train_reg) > 0:
            train_reg = X_train_reg.copy()
            train_reg['Approved_Loan_Amount_EUR'] = y_train_reg
            train_reg['Data_Split'] = 'train'

            test_reg = X_test_reg.copy()
            test_reg['Approved_Loan_Amount_EUR'] = y_test_reg
            test_reg['Data_Split'] = 'test'

            train_reg_path = self.paths.get_raw_data_path(f'{base_filename}_regression_loan_train.csv')
            test_reg_path = self.paths.get_raw_data_path(f'{base_filename}_regression_loan_test.csv')

            train_reg.to_csv(train_reg_path, index=False)
            test_reg.to_csv(test_reg_path, index=False)

            print(f"\n💾 Regression splits saved to raw data folder:")
            print(f"   ├── {train_reg_path.name} ({len(train_reg)} samples)")
            print(f"   └── {test_reg_path.name} ({len(test_reg)} samples)")

        return {
            'classification_train': train_clf_path,
            'classification_validation': val_clf_path,
            'classification_test': test_clf_path,
            'regression_train': train_reg_path if len(X_train_reg) > 0 else None,
            'regression_test': test_reg_path if len(X_test_reg) > 0 else None
        }

    def get_classification_data(self, split='all'):
        """
        Get data for classification

        Parameters:
        -----------
        split : str
            'all', 'train', 'validation', or 'test'
        """
        if split == 'all':
            data = self.df
        else:
            data = self.df[self.df['Data_Split'] == split]

        # Drop target columns and non-feature columns
        exclude_cols = ['Credit_Approved', 'Approved_Loan_Amount_EUR',
                        'Final_Interest_Rate_pct', 'Predicted_Score_Change',
                        'Risk_Score_Numeric', 'Data_Split', 'Risk_Category']

        features = data.drop([col for col in exclude_cols if col in data.columns], axis=1)
        target = data['Credit_Approved']

        print(f"\n📊 Classification Data Ready ({split.upper()})")
        print(f"   ├── Samples: {len(features)}")
        print(f"   ├── Features: {len(features.columns)}")
        print(f"   └── Target distribution: 0={sum(target == 0)}, 1={sum(target == 1)}")

        return features, target

    def get_regression_data(self, target_type='loan_amount', split='all'):
        """
        Get data for regression

        Parameters:
        -----------
        target_type : str
            'loan_amount', 'interest_rate', or 'score_change'
        split : str
            'all', 'train', 'validation', or 'test'
        """
        target_map = {
            'loan_amount': 'Approved_Loan_Amount_EUR',
            'interest_rate': 'Final_Interest_Rate_pct',
            'score_change': 'Predicted_Score_Change'
        }

        if target_type not in target_map:
            raise ValueError(f"target_type must be one of {list(target_map.keys())}")

        target_col = target_map[target_type]

        if split == 'all':
            data = self.df
        else:
            data = self.df[self.df['Data_Split'] == split]

        # For loan amount and interest rate, only use approved loans
        if target_type in ['loan_amount', 'interest_rate']:
            data = data[data['Credit_Approved'] == 1].copy()

        # Drop target columns and non-feature columns
        exclude_cols = ['Credit_Approved', 'Approved_Loan_Amount_EUR',
                        'Final_Interest_Rate_pct', 'Predicted_Score_Change',
                        'Risk_Score_Numeric', 'Data_Split', 'Risk_Category']

        features = data.drop([col for col in exclude_cols if col in data.columns], axis=1)
        target = data[target_col]

        print(f"\n📈 Regression Data Ready ({split.upper()})")
        print(f"   ├── Target: {target_type}")
        print(f"   ├── Samples: {len(features)}")
        print(f"   ├── Features: {len(features.columns)}")
        print(f"   └── Target range: [{target.min():.2f}, {target.max():.2f}]")

        return features, target

    def get_time_series_data(self, target_col=None, split='all'):
        """
        Get data for time series analysis

        Parameters:
        -----------
        target_col : str
            The column to use as target for time series
        split : str
            'all', 'train', 'validation', or 'test'
        """
        if 'Application_Date' not in self.df.columns:
            raise ValueError("Time series data not available. Generate with include_time_series=True")

        if split == 'all':
            data = self.df
        else:
            data = self.df[self.df['Data_Split'] == split]

        # Sort by date for time series
        data = data.sort_values('Application_Date')

        # Time series identifiers
        time_cols = ['Application_Date', 'Year', 'Month', 'Quarter', 'Season']

        if target_col:
            # Return features (excluding target and non-feature columns)
            exclude_cols = ['Credit_Approved', 'Approved_Loan_Amount_EUR',
                            'Final_Interest_Rate_pct', 'Predicted_Score_Change',
                            'Risk_Score_Numeric', 'Data_Split', 'Risk_Category', target_col]
            features = data.drop([col for col in exclude_cols if col in data.columns], axis=1)
            target = data[target_col]

            print(f"\n⏰ Time Series Data Ready ({split.upper()})")
            print(f"   ├── Date Range: {data['Application_Date'].min()} to {data['Application_Date'].max()}")
            print(f"   ├── Target: {target_col}")
            print(f"   ├── Samples: {len(features)}")
            print(f"   └── Time Features: {', '.join(time_cols)}")

            return features, target, data['Application_Date']
        else:
            print(f"\n⏰ Time Series Identifiers Ready ({split.upper()})")
            print(f"   ├── Date Range: {data['Application_Date'].min()} to {data['Application_Date'].max()}")
            print(f"   ├── Samples: {len(data)}")
            print(f"   └── Time Features: {', '.join(time_cols)}")

            return data[time_cols]

    def get_split_info(self):
        """Get information about data splits"""
        info = {
            'total_samples': self.n_samples,
            'train_samples': len(self.train_idx),
            'validation_samples': len(self.val_idx),
            'test_samples': len(self.test_idx),
            'train_ratio': len(self.train_idx) / self.n_samples,
            'val_ratio': len(self.val_idx) / self.n_samples,
            'test_ratio': len(self.test_idx) / self.n_samples
        }

        print("\n📊 Data Split Information:")
        for key, value in info.items():
            if 'ratio' in key:
                print(f"   ├── {key}: {value:.1%}")
            else:
                print(f"   ├── {key}: {value}")

        return info