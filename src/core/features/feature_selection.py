# src/core/features/feature_selection.py
"""
Feature Selection Module - Select best features for modeling
"""

import sys
from pathlib import Path

import pandas as pd
import numpy as np
from typing import Any, List, Optional
from sklearn.feature_selection import (
    SelectKBest, f_classif, f_regression, mutual_info_classif,
    mutual_info_regression, RFE
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import Lasso
import warnings
warnings.filterwarnings('ignore')


sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab  # noqa: E402
from src.core.preprocessing.utils import setup_logger  # noqa: E402


class FeatureSelector:
    """
    Select best features for machine learning models
    """

    def __init__(self, config: Any = None, random_seed: int = 42):
        """
        Initialize feature selector

        Parameters:
        -----------
        config : Configuration object
        random_seed : int
            Random seed for reproducibility
        """
        self.config = config
        self.random_seed = random_seed
        np.random.seed(random_seed)

        self.selected_features = {}
        self.feature_scores = {}
        self.features_dir = path_lab.output / 'reports' / 'features'
        self.features_dir.mkdir(parents=True, exist_ok=True)

    def select_features(self, X: pd.DataFrame, y: pd.Series,
                        task_type: str = 'classification',
                        method: str = 'mutual_info',
                        n_features: Optional[int] = None) -> List[str]:
        """
        Select best features using specified method

        Parameters:
        -----------
        X : pd.DataFrame
            Feature matrix
        y : pd.Series
            Target variable
        task_type : str
            'classification' or 'regression'
        method : str
            'mutual_info', 'f_score', 'rfe', 'lasso', 'random_forest'
        n_features : int, optional
            Number of features to select (default: sqrt(n_features) or 50)

        Returns:
        --------
        List of selected feature names
        """
        logger = setup_logger('feature_selection', 'selector')
        logger.info(f"Selecting features using {method} method")

        # Remove non-numeric columns
        X_numeric = X.select_dtypes(include=[np.number])

        if n_features is None:
            n_features = min(50, int(np.sqrt(X_numeric.shape[1])) * 2)

        if method == 'mutual_info':
            selected = self._mutual_info_selection(X_numeric, y, task_type, n_features)
        elif method == 'f_score':
            selected = self._f_score_selection(X_numeric, y, task_type, n_features)
        elif method == 'rfe':
            selected = self._rfe_selection(X_numeric, y, task_type, n_features)
        elif method == 'lasso':
            selected = self._lasso_selection(X_numeric, y, task_type)
        elif method == 'random_forest':
            selected = self._random_forest_selection(X_numeric, y, task_type, n_features)
        else:
            raise ValueError(f"Unknown selection method: {method}")

        self.selected_features[method] = selected
        logger.info(f"Selected {len(selected)} features: {selected[:10]}...")

        return selected

    def _mutual_info_selection(self, X: pd.DataFrame, y: pd.Series,
                               task_type: str, n_features: int) -> List[str]:
        """Select features using mutual information"""

        if task_type == 'classification':
            mi = mutual_info_classif(X, y, random_state=self.random_seed)
        else:
            mi = mutual_info_regression(X, y, random_state=self.random_seed)

        # Store scores
        self.feature_scores['mutual_info'] = dict(zip(X.columns, mi))

        # Select top k features
        mi_series = pd.Series(mi, index=X.columns)
        selected = mi_series.nlargest(n_features).index.tolist()

        return selected

    def _f_score_selection(self, X: pd.DataFrame, y: pd.Series,
                           task_type: str, n_features: int) -> List[str]:
        """Select features using F-score (ANOVA for classification)"""

        if task_type == 'classification':
            selector = SelectKBest(f_classif, k=n_features)
        else:
            selector = SelectKBest(f_regression, k=n_features)

        selector.fit(X, y)

        # Store scores
        self.feature_scores['f_score'] = dict(zip(X.columns, selector.scores_))

        # Get selected features
        selected = X.columns[selector.get_support()].tolist()

        return selected

    def _rfe_selection(self, X: pd.DataFrame, y: pd.Series,
                       task_type: str, n_features: int) -> List[str]:
        """Select features using Recursive Feature Elimination"""

        if task_type == 'classification':
            estimator = RandomForestClassifier(n_estimators=100, random_state=self.random_seed, n_jobs=-1)
        else:
            estimator = RandomForestRegressor(n_estimators=100, random_state=self.random_seed, n_jobs=-1)

        rfe = RFE(estimator, n_features_to_select=n_features, step=5)
        rfe.fit(X, y)

        # Store rankings
        self.feature_scores['rfe_ranking'] = dict(zip(X.columns, rfe.ranking_))

        # Get selected features
        selected = X.columns[rfe.support_].tolist()

        return selected

    def _lasso_selection(self, X: pd.DataFrame, y: pd.Series,
                         task_type: str) -> List[str]:
        """Select features using Lasso regularization"""

        # Standardize features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Apply Lasso
        if task_type == 'classification':
            lasso = Lasso(alpha=0.01, random_state=self.random_seed)
        else:
            lasso = Lasso(alpha=0.01, random_state=self.random_seed)

        lasso.fit(X_scaled, y)

        # Get non-zero coefficients
        coef = pd.Series(lasso.coef_, index=X.columns)
        non_zero = coef[coef != 0]

        # Store coefficients
        self.feature_scores['lasso'] = non_zero.to_dict()

        selected = non_zero.index.tolist()

        return selected

    def _random_forest_selection(self, X: pd.DataFrame, y: pd.Series,
                                 task_type: str, n_features: int) -> List[str]:
        """Select features using Random Forest feature importance"""

        if task_type == 'classification':
            rf = RandomForestClassifier(n_estimators=100, random_state=self.random_seed, n_jobs=-1)
        else:
            rf = RandomForestRegressor(n_estimators=100, random_state=self.random_seed, n_jobs=-1)

        rf.fit(X, y)

        # Store importance
        importance = pd.Series(rf.feature_importances_, index=X.columns)
        self.feature_scores['random_forest'] = importance.to_dict()

        # Select top k features
        selected = importance.nlargest(n_features).index.tolist()

        return selected

    def get_consensus_features(self, methods: List[str] = None,
                               min_methods: int = 2) -> List[str]:
        """
        Get features that are selected by multiple methods

        Parameters:
        -----------
        methods : List[str], optional
            Methods to consider (default: all available)
        min_methods : int
            Minimum number of methods that must select a feature

        Returns:
        --------
        List of consensus features
        """
        if methods is None:
            methods = list(self.selected_features.keys())

        # Count selections per feature
        selection_counts = {}
        for method in methods:
            if method in self.selected_features:
                for feature in self.selected_features[method]:
                    selection_counts[feature] = selection_counts.get(feature, 0) + 1

        # Get features selected by at least min_methods
        consensus = [f for f, count in selection_counts.items() if count >= min_methods]

        return consensus

    def save_selection_report(self, X: pd.DataFrame, task_type: str, dataset_name: str):
        """Generate feature selection report"""
        import json

        report = {
            'dataset': dataset_name,
            'task_type': task_type,
            'total_features': X.shape[1],
            'selected_features_by_method': self.selected_features,
            'consensus_features': self.get_consensus_features(),
            'feature_scores': {k: {str(f): float(v) for f, v in scores.items()}
                              for k, scores in self.feature_scores.items()}
        }

        report_path = self.features_dir / f'{dataset_name}_feature_selection_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)

        # Also save as CSV for easier viewing
        if self.feature_scores:
            scores_df = pd.DataFrame(self.feature_scores).sort_values('mutual_info', ascending=False)
            scores_df.to_csv(self.features_dir / f'{dataset_name}_feature_scores.csv')

        return report