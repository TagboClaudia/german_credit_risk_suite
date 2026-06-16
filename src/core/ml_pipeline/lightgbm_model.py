# src/core/ml_pipeline/lightgbm_model.py
"""
LightGBM Model Implementation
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
    import lightgbm as lgb

    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    print("⚠️ LightGBM not available. Install with: pip install lightgbm")


class LightGBMModel(BaseModel):
    """
    LightGBM Model for Classification and Regression
    """

    def __init__(self, config: Any, task_type: str = 'classification', random_seed: int = 42):
        super().__init__(config, task_type, random_seed)
        self.model_name = "lightgbm"
        self.logger = setup_logger('lightgbm_model', 'train')

        if not LGB_AVAILABLE:
            raise ImportError("LightGBM is not installed")

        self.params = self._get_default_params()

    def _get_default_params(self) -> Dict[str, Any]:
        base_params = {
            'n_estimators': 300,
            'max_depth': 7,
            'learning_rate': 0.05,
            'num_leaves': 31,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': self.random_seed,
            'n_jobs': -1,
            'verbosity': -1
        }

        if self.task_type == 'classification':
            base_params.update({
                'objective': 'binary',
                'metric': 'auc'
            })
        else:
            base_params.update({
                'objective': 'regression',
                'metric': 'rmse'
            })

        return base_params

    def build_model(self, **kwargs) -> Any:
        params = self.params.copy()
        params.update(kwargs)

        if self.task_type == 'classification':
            self.model = lgb.LGBMClassifier(**params)
        else:
            self.model = lgb.LGBMRegressor(**params)

        return self.model

    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict[str, Any]:

        self.logger.info("=" * 60)
        self.logger.info(f"LIGHTGBM {self.task_type.upper()} TRAINING")
        self.logger.info("=" * 60)
        self.logger.info(f"Training data shape: {X_train.shape}")

        self.feature_names = list(X_train.columns)

        if self.model is None:
            self.build_model()

        # Training parameters
        fit_params = {'X': X_train, 'y': y_train}

        # Add early stopping if validation set is provided
        if X_val is not None and y_val is not None:
            fit_params['eval_set'] = [(X_val, y_val)]
            fit_params['eval_metric'] = self.params.get('metric',
                                                        'auc' if self.task_type == 'classification' else 'rmse')
            fit_params['callbacks'] = [lgb.early_stopping(50)]

        self.model.fit(**fit_params)

        self._calculate_feature_importance(X_train.columns)

        y_pred_train = self.predict(X_train)
        self.metrics = self._calculate_metrics(y_train, y_pred_train, 'train')

        if X_val is not None and y_val is not None:
            y_pred_val = self.predict(X_val)
            val_metrics = self._calculate_metrics(y_val, y_pred_val, 'validation')
            self.metrics.update(val_metrics)

        self.logger.info(f"✅ LightGBM training completed!")  # noqa: F541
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
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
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
                proba = self.predict_proba(pd.DataFrame(index=range(len(y_true))))
                if proba is not None and len(proba) > 0:
                    metrics[f'{set_name}_roc_auc'] = roc_auc_score(y_true, proba[:, 1])
            except Exception as e:
                self.logger.debug(f"ROC AUC calculation skipped: {e}")

        else:
            from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

            metrics[f'{set_name}_r2'] = r2_score(y_true, y_pred)
            metrics[f'{set_name}_rmse'] = np.sqrt(mean_squared_error(y_true, y_pred))
            metrics[f'{set_name}_mae'] = mean_absolute_error(y_true, y_pred)
            metrics[f'{set_name}_score'] = metrics[f'{set_name}_r2']

        return metrics