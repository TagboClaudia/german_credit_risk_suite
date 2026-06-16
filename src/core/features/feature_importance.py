# src/core/features/feature_importance.py
"""
Feature Importance Analysis Module - Matplotlib Free Version
"""

import sys
from pathlib import Path
import os
import warnings

warnings.filterwarnings('ignore')

# Prevent matplotlib from being imported by setting environment variable
os.environ['MPLBACKEND'] = 'Agg'

# Completely block matplotlib import by redirecting
import builtins  # noqa: E402

original_import = builtins.__import__


def blocked_import(name, *args, **kwargs):
    if name in ['matplotlib', 'matplotlib.pyplot', 'matplotlib.style',
                'matplotlib.figure', 'matplotlib.axes', 'matplotlib.backends',
                'seaborn', 'shap', 'shap.plots']:
        print(f"⚠️ Skipping import of {name} (disabled for feature importance)")
        return None
    return original_import(name, *args, **kwargs)


builtins.__import__ = blocked_import

import pandas as pd
import numpy as np
from typing import Any, List, Optional

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab  # noqa: E402
from src.core.preprocessing.utils import setup_logger  # noqa: E402

# Restore original import
builtins.__import__ = original_import

# Now try safe imports
MATPLOTLIB_AVAILABLE = False
SEABORN_AVAILABLE = False
SHAP_AVAILABLE = False


class FeatureImportanceAnalyzer:
    """
    Analyze feature importance using multiple methods (no visualizations)
    """

    def __init__(self, config: Any = None, random_seed: int = 42):
        """
        Initialize feature importance analyzer

        Parameters:
        -----------
        config : Configuration object
        random_seed : int
            Random seed for reproducibility
        """
        self.config = config
        self.random_seed = random_seed
        np.random.seed(random_seed)

        self.importance_results = {}
        self.features_dir = path_lab.output / 'reports' / 'features'
        self.features_dir.mkdir(parents=True, exist_ok=True)

    def analyze(self, X: pd.DataFrame, y: pd.Series,
                task_type: str = 'classification',
                model: Any = None,
                model_name: str = 'default') -> pd.DataFrame:
        """
        Analyze feature importance using multiple methods

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target variable
        task_type : str
            'classification' or 'regression'
        model : trained model, optional
            If provided, uses model-specific importance
        model_name : str
            Name of the model for reporting

        Returns:
        --------
        DataFrame with feature importance scores
        """
        logger = setup_logger('feature_importance', model_name)
        logger.info(f"Analyzing feature importance for {model_name}")

        importance_dict = {}

        # 1. Model-based importance (if model provided)
        if model is not None:
            model_importance = self._get_model_importance(model, X.columns, task_type)
            if model_importance is not None and len(model_importance) > 0:
                importance_dict['model_importance'] = model_importance
                logger.info("Calculated model-based importance")

        # 2. Permutation importance
        perm_importance = self._permutation_importance(X, y, task_type, model)
        if perm_importance is not None and len(perm_importance) > 0:
            importance_dict['permutation_importance'] = perm_importance
            logger.info("Calculated permutation importance")

        # 3. Correlation with target
        corr_importance = self._correlation_importance(X, y)
        if corr_importance is not None and len(corr_importance) > 0:
            importance_dict['correlation'] = corr_importance
            logger.info("Calculated correlation importance")

        if not importance_dict:
            logger.warning("No importance methods succeeded. Returning empty DataFrame.")
            return pd.DataFrame()

        # Combine into DataFrame
        importance_df = pd.DataFrame(importance_dict)

        # Add rank columns
        for col in importance_df.columns:
            if importance_df[col].notna().all():
                importance_df[f'{col}_rank'] = importance_df[col].rank(ascending=False)

        # Calculate combined score (average rank)
        rank_cols = [c for c in importance_df.columns if c.endswith('_rank')]
        if rank_cols:
            importance_df['combined_rank'] = importance_df[rank_cols].mean(axis=1)
            importance_df['combined_importance'] = 1 / (importance_df['combined_rank'] + 1e-6)

        # Sort by combined importance
        if 'combined_importance' in importance_df.columns:
            importance_df = importance_df.sort_values('combined_importance', ascending=False)

        self.importance_results[model_name] = importance_df

        # Save results (no plots to avoid matplotlib)
        importance_df.to_csv(self.features_dir / f'{model_name}_feature_importance.csv')

        # Print top features to console
        logger.info(f"\nTop 10 features for {model_name}:")
        for idx, (feature, row) in enumerate(importance_df.head(10).iterrows()):
            if 'combined_importance' in row:
                logger.info(f"   {idx + 1}. {feature}: {row['combined_importance']:.4f}")

        return importance_df

    def _get_model_importance(self, model, feature_names: List[str],
                              task_type: str) -> Optional[pd.Series]:
        """Extract importance from trained model"""

        importance = None

        try:
            # XGBoost
            if hasattr(model, 'feature_importances_'):
                importance = pd.Series(model.feature_importances_, index=feature_names)

            # LightGBM
            elif hasattr(model, 'booster_') and hasattr(model.booster_, 'feature_importance'):
                try:
                    importance = pd.Series(model.booster_.feature_importance(), index=feature_names)
                except Exception:
                    pass

            # CatBoost
            elif hasattr(model, 'get_feature_importance'):
                try:
                    importance = pd.Series(model.get_feature_importance(), index=feature_names)
                except Exception:
                    pass

            # Random Forest / sklearn models
            elif hasattr(model, 'feature_importances_'):
                importance = pd.Series(model.feature_importances_, index=feature_names)

            # Linear models (coefficients)
            elif hasattr(model, 'coef_'):
                try:
                    coef = model.coef_
                    if coef.ndim > 1:
                        coef = coef.flatten()
                    importance = pd.Series(np.abs(coef), index=feature_names)
                except Exception:
                    pass
        except Exception as e:
            print(f"Error extracting model importance: {e}")

        return importance

    def _permutation_importance(self, X: pd.DataFrame, y: pd.Series,
                                task_type: str, model: Any) -> Optional[pd.Series]:
        """Calculate permutation importance"""

        if model is None:
            # Train a quick random forest if no model provided
            try:
                from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

                if task_type == 'classification':
                    rf = RandomForestClassifier(n_estimators=50, random_state=self.random_seed, n_jobs=-1)
                else:
                    rf = RandomForestRegressor(n_estimators=50, random_state=self.random_seed, n_jobs=-1)

                rf.fit(X, y)
                model = rf
            except Exception as e:
                print(f"Error training random forest: {e}")
                return None

        try:
            from sklearn.inspection import permutation_importance
            result = permutation_importance(model, X, y, n_repeats=5,
                                            random_state=self.random_seed, n_jobs=-1)
            importance = pd.Series(result.importances_mean, index=X.columns)
            return importance
        except Exception as e:
            print(f"Error calculating permutation importance: {e}")
            return None

    def _correlation_importance(self, X: pd.DataFrame, y: pd.Series) -> Optional[pd.Series]:
        """Calculate absolute correlation with target"""

        try:
            # Only calculate for numeric columns
            X_numeric = X.select_dtypes(include=[np.number])
            correlations = X_numeric.corrwith(y).abs()
            return correlations
        except Exception as e:
            print(f"Error calculating correlation importance: {e}")
            return None

    def get_feature_ranking(self, model_name: str = 'default', top_n: int = 20) -> pd.DataFrame:
        """Get feature ranking for a specific model"""
        if model_name not in self.importance_results:
            return pd.DataFrame()

        importance_df = self.importance_results[model_name]
        if 'combined_importance' in importance_df.columns:
            return importance_df[['combined_importance']].head(top_n)
        return importance_df.head(top_n)