# src/core/features/feature_engineering.py
"""
Feature Engineering Module - Create new features from existing data
"""

import sys
import pandas as pd
import numpy as np
from typing import Any, List
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab  # noqa: E402
from src.core.preprocessing.utils import setup_logger  # noqa: E402


class FeatureEngineer:
    """
    Create new features from existing data for credit risk modeling
    """

    def __init__(self, config: Any = None, random_seed: int = 42):
        """
        Initialize feature engineer

        Parameters:
        -----------
        config : Configuration object
        random_seed : int
            Random seed for reproducibility
        """
        self.config = config
        self.random_seed = random_seed
        np.random.seed(random_seed)

        self.created_features = []
        self.features_dir = path_lab.output / 'reports' / 'features'
        self.features_dir.mkdir(parents=True, exist_ok=True)

    def create_all_features(self, df: pd.DataFrame, dataset_name: str = 'train') -> pd.DataFrame:
        """
        Create all engineered features

        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        dataset_name : str
            Name of dataset (for logging)

        Returns:
        --------
        DataFrame with new features added
        """
        logger = setup_logger('feature_engineering', dataset_name)
        logger.info(f"Creating engineered features for {dataset_name}")

        df_result = df.copy()

        # Track original columns count
        original_cols = len(df_result.columns)

        # 1. Create ratio features
        df_result = self._create_ratio_features(df_result, logger)

        # 2. Create interaction features
        df_result = self._create_interaction_features(df_result, logger)

        # 3. Create polynomial features
        df_result = self._create_polynomial_features(df_result, logger)

        # 4. Create binning features
        df_result = self._create_binning_features(df_result, logger)

        # 5. Create aggregated features
        df_result = self._create_aggregated_features(df_result, logger)

        # 6. Create risk score features
        df_result = self._create_risk_score_features(df_result, logger)

        # 7. Create temporal features (if date column exists)
        if 'Application_Date' in df_result.columns:
            df_result = self._create_temporal_features(df_result, logger)

        # Handle NaN values - fill with median for numeric, mode for categorical
        numeric_cols = df_result.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_result[col].isnull().any():
                df_result[col] = df_result[col].fillna(df_result[col].median())

        categorical_cols = df_result.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            if df_result[col].isnull().any():
                mode_val = df_result[col].mode()
                if len(mode_val) > 0:
                    df_result[col] = df_result[col].fillna(mode_val[0])
                else:
                    df_result[col] = df_result[col].fillna('Unknown')

        new_cols = len(df_result.columns) - original_cols
        logger.info(f"Created {new_cols} new features")

        return df_result

    def _create_ratio_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create ratio-based features with safe division"""

        # Debt to Income ratio variants
        if 'Total_Debt_EUR' in df.columns and 'Monthly_Income_EUR' in df.columns:
            # Add small epsilon to avoid division by zero
            income_safe = df['Monthly_Income_EUR'].replace(0, 1)
            df['Debt_to_Income_Ratio_Scaled'] = df['Total_Debt_EUR'] / income_safe
            df['Debt_to_Income_Log'] = np.log1p(df['Debt_to_Income_Ratio_Scaled'].clip(lower=0))
            self.created_features.extend(['Debt_to_Income_Ratio_Scaled', 'Debt_to_Income_Log'])
            logger.info("Created Debt-to-Income ratio variants")

        # Loan to Income ratio variants
        if 'Loan_Amount_Requested_EUR' in df.columns and 'Monthly_Income_EUR' in df.columns:
            income_safe = df['Monthly_Income_EUR'].replace(0, 1)
            df['Loan_to_Income_Scaled'] = df['Loan_Amount_Requested_EUR'] / income_safe
            self.created_features.append('Loan_to_Income_Scaled')
            logger.info("Created Loan-to-Income scaled feature")

        # Payment to Income ratio
        if 'Existing_Loan_Amount_EUR' in df.columns and 'Monthly_Income_EUR' in df.columns:
            income_safe = df['Monthly_Income_EUR'].replace(0, 1)
            df['Existing_Loan_to_Income'] = df['Existing_Loan_Amount_EUR'] / income_safe
            self.created_features.append('Existing_Loan_to_Income')
            logger.info("Created Existing Loan-to-Income ratio")

        # Credit utilization squared
        if 'Credit_Card_Utilization_pct' in df.columns:
            df['Credit_Utilization_Squared'] = (df['Credit_Card_Utilization_pct'].clip(0, 100) / 100) ** 2
            self.created_features.append('Credit_Utilization_Squared')
            logger.info("Created Credit Utilization squared feature")

        # Age to Income ratio
        if 'Age' in df.columns and 'Monthly_Income_EUR' in df.columns:
            income_safe = df['Monthly_Income_EUR'].replace(0, 1)
            df['Age_to_Income'] = df['Age'] / (income_safe / 1000)
            df['Age_to_Income'] = df['Age_to_Income'].clip(0, 100)  # Cap extreme values
            self.created_features.append('Age_to_Income')
            logger.info("Created Age-to-Income ratio")

        return df

    def _create_interaction_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create interaction features between important variables"""

        # Age × Employment Years interaction
        if 'Age' in df.columns and 'Employment_Years' in df.columns:
            df['Age_Employment_Interaction'] = df['Age'] * df['Employment_Years']
            self.created_features.append('Age_Employment_Interaction')
            logger.info("Created Age × Employment Years interaction")

        # Income × Credit Score interaction
        if 'Monthly_Income_EUR' in df.columns and 'Internal_Credit_Score' in df.columns:
            income_norm = df['Monthly_Income_EUR'] / 1000
            credit_norm = df['Internal_Credit_Score'] / 100
            df['Income_CreditScore_Interaction'] = income_norm * credit_norm
            self.created_features.append('Income_CreditScore_Interaction')
            logger.info("Created Income × Credit Score interaction")

        # Late Payments × Existing Loan interaction
        if 'Num_Late_Payments_Last_2Y' in df.columns and 'Has_Existing_Loan' in df.columns:
            df['Late_Payment_Loan_Interaction'] = df['Num_Late_Payments_Last_2Y'] * df['Has_Existing_Loan']
            self.created_features.append('Late_Payment_Loan_Interaction')
            logger.info("Created Late Payments × Existing Loan interaction")

        # Dependents × Income interaction
        if 'Dependents' in df.columns and 'Monthly_Income_EUR' in df.columns:
            income_safe = df['Monthly_Income_EUR'].replace(0, 1) / 1000
            df['Dependents_Income_Ratio'] = df['Dependents'] / (income_safe + 1)
            df['Dependents_Income_Ratio'] = df['Dependents_Income_Ratio'].clip(0, 10)
            self.created_features.append('Dependents_Income_Ratio')
            logger.info("Created Dependents-to-Income ratio")

        return df

    def _create_polynomial_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create polynomial features for key variables"""

        # Polynomial features for Age
        if 'Age' in df.columns:
            df['Age_Squared'] = df['Age'] ** 2
            df['Age_Cubed'] = df['Age'] ** 3
            self.created_features.extend(['Age_Squared', 'Age_Cubed'])
            logger.info("Created Age polynomial features")

        # Polynomial features for Credit Score
        if 'Internal_Credit_Score' in df.columns:
            df['Credit_Score_Squared'] = df['Internal_Credit_Score'] ** 2
            self.created_features.append('Credit_Score_Squared')
            logger.info("Created Credit Score squared feature")

        # Polynomial features for Loan Amount
        if 'Loan_Amount_Requested_EUR' in df.columns:
            loan_safe = df['Loan_Amount_Requested_EUR'].clip(lower=0)
            df['Loan_Amount_Log'] = np.log1p(loan_safe)
            df['Loan_Amount_Sqrt'] = np.sqrt(loan_safe)
            self.created_features.extend(['Loan_Amount_Log', 'Loan_Amount_Sqrt'])
            logger.info("Created Loan Amount transformed features")

        return df

    def _create_binning_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create binned/categorical features from continuous variables"""

        # Age bins
        if 'Age' in df.columns:
            df['Age_Group'] = pd.cut(
                df['Age'],
                bins=[0, 25, 35, 45, 55, 65, 100],
                labels=['18-25', '26-35', '36-45', '46-55', '56-65', '65+']
            )
            self.created_features.append('Age_Group')
            logger.info("Created Age Group bins")

        # Income bins
        if 'Monthly_Income_EUR' in df.columns:
            df['Income_Group'] = pd.cut(
                df['Monthly_Income_EUR'],
                bins=[0, 2000, 3000, 4000, 5000, 10000, 20000],
                labels=['Low', 'Lower-Mid', 'Mid', 'Upper-Mid', 'High', 'Very-High']
            )
            self.created_features.append('Income_Group')
            logger.info("Created Income Group bins")

        # Credit Score bins
        if 'Internal_Credit_Score' in df.columns:
            df['Credit_Score_Group'] = pd.cut(
                df['Internal_Credit_Score'],
                bins=[300, 580, 670, 740, 800, 850],
                labels=['Poor', 'Fair', 'Good', 'Very Good', 'Excellent']
            )
            self.created_features.append('Credit_Score_Group')
            logger.info("Created Credit Score Group bins")

        # Debt-to-Income bins
        if 'Debt_to_Income_Ratio' in df.columns:
            dti_safe = df['Debt_to_Income_Ratio'].fillna(0).clip(0, 200)
            df['DTI_Group'] = pd.cut(
                dti_safe,
                bins=[0, 20, 40, 60, 80, 200],
                labels=['Excellent', 'Good', 'Fair', 'High', 'Very-High']
            )
            self.created_features.append('DTI_Group')
            logger.info("Created DTI Group bins")

        return df

    def _create_aggregated_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create aggregated features (e.g., total accounts, average balances)"""

        # Total accounts
        if all(col in df.columns for col in ['Has_Other_Bank_Accounts', 'Has_Existing_Loan']):
            df['Total_Accounts'] = (
                df['Has_Other_Bank_Accounts'].fillna(0) +
                df['Has_Existing_Loan'].fillna(0) + 1
            )
            self.created_features.append('Total_Accounts')
            logger.info("Created Total Accounts feature")

        # Financial burden score
        if all(col in df.columns for col in ['Debt_to_Income_Ratio', 'Num_Late_Payments_Last_2Y']):
            dti_norm = df['Debt_to_Income_Ratio'].fillna(0).clip(0, 100) / 100
            late_norm = df['Num_Late_Payments_Last_2Y'].fillna(0).clip(0, 6) / 6
            df['Financial_Burden_Score'] = (dti_norm + late_norm) / 2
            self.created_features.append('Financial_Burden_Score')
            logger.info("Created Financial Burden Score")

        # Credit worthiness score
        if 'Internal_Credit_Score' in df.columns:
            df['Credit_Worthiness'] = (df['Internal_Credit_Score'].clip(300, 850) - 300) / 550
            self.created_features.append('Credit_Worthiness')
            logger.info("Created Credit Worthiness score")

        return df

    def _create_risk_score_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create composite risk scores"""

        # Combined risk score
        risk_components = []

        if 'Debt_to_Income_Ratio' in df.columns:
            risk_components.append(df['Debt_to_Income_Ratio'].fillna(0).clip(0, 100) / 100)

        if 'Num_Late_Payments_Last_2Y' in df.columns:
            risk_components.append(df['Num_Late_Payments_Last_2Y'].fillna(0).clip(0, 6) / 6)

        if 'Credit_Card_Utilization_pct' in df.columns:
            risk_components.append(df['Credit_Card_Utilization_pct'].fillna(0).clip(0, 100) / 100)

        if 'Previous_Default_Flag' in df.columns:
            risk_components.append(df['Previous_Default_Flag'].fillna(0))

        if risk_components:
            df['Combined_Risk_Score'] = np.mean(risk_components, axis=0)
            self.created_features.append('Combined_Risk_Score')
            logger.info("Created Combined Risk Score")

        # Payment history score
        if 'Num_Late_Payments_Last_2Y' in df.columns:
            df['Payment_History_Score'] = 1 - (df['Num_Late_Payments_Last_2Y'].fillna(0).clip(0, 6) / 6)
            df['Payment_History_Score'] = df['Payment_History_Score'].clip(0, 1)
            self.created_features.append('Payment_History_Score')
            logger.info("Created Payment History Score")

        return df

    def _create_temporal_features(self, df: pd.DataFrame, logger) -> pd.DataFrame:
        """Create features from date columns"""

        if 'Application_Date' in df.columns:
            # Ensure datetime type
            df['Application_Date'] = pd.to_datetime(df['Application_Date'])

            # Day of week (0=Monday, 6=Sunday)
            df['Application_DayOfWeek'] = df['Application_Date'].dt.dayofweek
            self.created_features.append('Application_DayOfWeek')

            # Week of year
            df['Application_WeekOfYear'] = df['Application_Date'].dt.isocalendar().week
            self.created_features.append('Application_WeekOfYear')

            # Day of month
            df['Application_DayOfMonth'] = df['Application_Date'].dt.day
            self.created_features.append('Application_DayOfMonth')

            # Is weekend
            df['Is_Weekend'] = (df['Application_DayOfWeek'] >= 5).astype(int)
            self.created_features.append('Is_Weekend')

            # Is month end
            df['Is_Month_End'] = (df['Application_DayOfMonth'] >= 25).astype(int)
            self.created_features.append('Is_Month_End')

            logger.info(f"Created {len(self.created_features[-5:])} temporal features")

        return df

    def get_created_features(self) -> List[str]:
        """Get list of created features"""
        return self.created_features

    def save_features_report(self, df: pd.DataFrame, dataset_name: str):
        """Generate report of created features"""

        report = {
            'dataset': dataset_name,
            'original_columns': len(df.columns) - len(self.created_features),
            'new_columns': len(self.created_features),
            'total_columns': len(df.columns),
            'created_features': self.created_features,
            'feature_stats': {}
        }

        # Get statistics for each new feature
        for col in self.created_features:
            if col in df.columns:
                report['feature_stats'][col] = {
                    'dtype': str(df[col].dtype),
                    'null_count': int(df[col].isnull().sum()),
                    'unique_count': int(df[col].nunique()),
                }

                if pd.api.types.is_numeric_dtype(df[col]):
                    report['feature_stats'][col].update({
                        'min': float(df[col].min()) if df[col].notna().any() else None,
                        'max': float(df[col].max()) if df[col].notna().any() else None,
                        'mean': float(df[col].mean()) if df[col].notna().any() else None,
                        'std': float(df[col].std()) if df[col].notna().any() else None,
                    })

        # Save as JSON
        import json
        report_path = self.features_dir / f'{dataset_name}_feature_engineering_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        return report