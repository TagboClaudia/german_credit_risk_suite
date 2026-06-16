# src/core/ml_pipeline/catboost_model.py
"""
CatBoost Model Implementation
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.ml_pipeline.base_model import BaseModel
from src.core.preprocessing.utils import setup_logger

try:
    import catboost as cb

    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False
    print("⚠️ CatBoost not available. Install with: pip install catboost")


class CatBoostModel(BaseModel):
    """
    CatBoost Model for Classification and Regression
    """

    def __init__(self, config: Any, task_type: str = 'classification', random_seed: int = 42):
        super().__init__(config, task_type, random_seed)
        self.model_name = "catboost"
        self.logger = setup_logger('catboost_model', 'train')

        if not CATBOOST_AVAILABLE:
            raise ImportError("CatBoost is not installed")

        self.params = self._get_default_params()
        self.early_stopping_rounds = self.params.pop('early_stopping_rounds', 50)
        self.use_best_model = self.params.pop('use_best_model', True)

    def _get_default_params(self) -> Dict[str, Any]:
        if self.task_type == 'classification':
            return {
                'iterations': 300,
                'depth': 6,
                'learning_rate': 0.05,
                'l2_leaf_reg': 3.0,
                'border_count': 128,
                'loss_function': 'Logloss',
                'eval_metric': 'AUC',
                'boosting_type': 'Ordered',
                'subsample': 0.8,
                'bagging_temperature': 1.0,
                'random_strength': 1.0,
                'one_hot_max_size': 2,
                'early_stopping_rounds': 50,
                'use_best_model': True,
                'random_seed': self.random_seed,
                'verbose': False,
                'allow_writing_files': False
            }
        else:
            return {
                'iterations': 300,
                'depth': 6,
                'learning_rate': 0.05,
                'l2_leaf_reg': 3.0,
                'border_count': 128,
                'loss_function': 'RMSE',
                'eval_metric': 'RMSE',
                'boosting_type': 'Ordered',
                'subsample': 0.8,
                'bagging_temperature': 1.0,
                'random_strength': 1.0,
                'one_hot_max_size': 2,
                'early_stopping_rounds': 50,
                'use_best_model': True,
                'random_seed': self.random_seed,
                'verbose': False,
                'allow_writing_files': False
            }

    def build_model(self, **kwargs) -> Any:
        params = self.params.copy()
        params.update(kwargs)

        # Remove early stopping params for model creation
        self.early_stopping_rounds = params.pop('early_stopping_rounds', 50)
        self.use_best_model = params.pop('use_best_model', True)

        if self.task_type == 'classification':
            self.model = cb.CatBoostClassifier(**params)
        else:
            self.model = cb.CatBoostRegressor(**params)

        return self.model

    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict[str, Any]:

        self.logger.info("=" * 60)
        self.logger.info(f"CATBOOST {self.task_type.upper()} TRAINING")
        self.logger.info("=" * 60)
        self.logger.info(f"Training data shape: {X_train.shape}")

        self.feature_names = list(X_train.columns)

        if self.model is None:
            self.build_model()

        # Identify categorical features
        categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()

        # Training parameters
        fit_params = {
            'X': X_train,
            'y': y_train,
            'cat_features': categorical_features if categorical_features else None,
            'verbose': False,
            'plot': False
        }

        # Add evaluation set only if provided
        if X_val is not None and y_val is not None:
            fit_params['eval_set'] = (X_val, y_val)
            fit_params['early_stopping_rounds'] = self.early_stopping_rounds
            fit_params['use_best_model'] = self.use_best_model

        self.model.fit(**fit_params)

        self._calculate_feature_importance(X_train.columns)

        y_pred_train = self.predict(X_train)
        self.metrics = self._calculate_metrics(y_train, y_pred_train, 'train')

        if X_val is not None and y_val is not None:
            y_pred_val = self.predict(X_val)
            val_metrics = self._calculate_metrics(y_val, y_pred_val, 'validation')
            self.metrics.update(val_metrics)

        self.logger.info(f"✅ CatBoost training completed!")  # noqa: F541
        self.logger.info(f"   Train Score: {self.metrics.get('train_score', 'N/A'):.4f}")
        if 'validation_score' in self.metrics:
            self.logger.info(f"   Validation Score: {self.metrics.get('validation_score', 'N/A'):.4f}")

        return self.metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained yet")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model not trained yet")
        if self.task_type == 'classification':
            return self.model.predict_proba(X)
        raise ValueError("predict_proba not available for regression")

    def _calculate_feature_importance(self, feature_names: List[str]):
        if hasattr(self.model, 'get_feature_importance'):
            importance = self.model.get_feature_importance()
            if importance.sum() > 0:
                self.feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importance,
                    'importance_normalized': importance / importance.sum()
                }).sort_values('importance', ascending=False)
            else:
                self.feature_importance = pd.DataFrame({
                    'feature': feature_names,
                    'importance': importance
                }).sort_values('importance', ascending=False)

    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray,
                           set_name: str) -> Dict[str, float]:
        metrics = {}

        if self.task_type == 'classification':
            from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

            metrics[f'{set_name}_accuracy'] = accuracy_score(y_true, y_pred)
            metrics[f'{set_name}_precision'] = precision_score(y_true, y_pred, average='binary')
            metrics[f'{set_name}_recall'] = recall_score(y_true, y_pred, average='binary')
            metrics[f'{set_name}_f1'] = f1_score(y_true, y_pred, average='binary')
            metrics[f'{set_name}_score'] = metrics[f'{set_name}_accuracy']

            try:
                if len(y_true) > 0:
                    y_pred_proba = self.predict_proba(pd.DataFrame(index=range(len(y_true))))
                    metrics[f'{set_name}_roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
            except Exception as e:
                self.logger.warning(f"Could not calculate ROC AUC for {set_name}: {e}")

        else:
            from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

            metrics[f'{set_name}_r2'] = r2_score(y_true, y_pred)
            metrics[f'{set_name}_rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics[f'{set_name}_mae'] = mean_absolute_error(y_true, y_pred)
            metrics[f'{set_name}_score'] = metrics[f'{set_name}_r2']

        return metrics