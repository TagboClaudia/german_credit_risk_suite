# src/core/ml_pipeline/base_model.py
"""
Base Model Class for all ML models with metadata support
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from datetime import datetime
import sys

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab


class BaseModel(ABC):
    """
    Abstract base class for all ML models with metadata persistence
    """

    def __init__(self, config: Any, task_type: str = 'classification', random_seed: int = 42):
        """
        Initialize base model

        Parameters:
        -----------
        config : Configuration object
        task_type : str
            'classification' or 'regression'
        random_seed : int
            Random seed for reproducibility
        """
        self.config = config
        self.task_type = task_type
        self.random_seed = random_seed
        self.model = None
        self.model_name = None
        self.feature_importance = None
        self.training_history = None
        self.metadata = {}
        self.metrics = {}
        self.feature_names = None
        self.logger = None

    @abstractmethod
    def build_model(self, **kwargs) -> Any:
        """Build the model with specific parameters"""
        pass

    @abstractmethod
    def train(self, X_train: pd.DataFrame, y_train: pd.Series,
              X_val: Optional[pd.DataFrame] = None,
              y_val: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Train the model"""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions"""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Make probability predictions (for classification)"""
        pass

    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance"""
        if self.feature_importance is not None:
            return self.feature_importance
        return pd.DataFrame()

    def _get_model_dir(self) -> Path:
        """Get model directory path"""
        model_dir = path_lab.output_models / f"{self.model_name}_{self.task_type}"
        model_dir.mkdir(parents=True, exist_ok=True)
        return model_dir

    def save_model(self) -> Dict[str, Path]:
        """
        Save model, metadata, feature importance, and metrics
        Uses clean filenames without timestamps
        """
        model_dir = self._get_model_dir()

        saved_paths = {}

        # 1. Save model as joblib (primary format)
        model_path = model_dir / f"{self.model_name}_{self.task_type}.joblib"
        joblib.dump(self.model, model_path)
        saved_paths['model'] = model_path
        print(f"💾 Model saved to: {model_path}")

        # 2. Save model as pickle (alternative format)
        pickle_path = model_dir / f"{self.model_name}_{self.task_type}.pkl"
        joblib.dump(self.model, pickle_path)
        saved_paths['pickle'] = pickle_path

        # 3. Save metadata
        self.metadata = {
            'model_name': self.model_name,
            'task_type': self.task_type,
            'training_completed': datetime.now().isoformat(),
            'random_seed': self.random_seed,
            'feature_names': self.feature_names if self.feature_names else None,
            'n_features': len(self.feature_names) if self.feature_names else None,
            'model_parameters': self._get_model_parameters(),
            'training_history': self.training_history
        }

        metadata_path = model_dir / f"{self.model_name}_{self.task_type}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2, default=str)
        saved_paths['metadata'] = metadata_path
        print(f"📋 Metadata saved to: {metadata_path}")

        # 4. Save feature importance
        if self.feature_importance is not None and len(self.feature_importance) > 0:
            importance_path = model_dir / f"{self.model_name}_{self.task_type}_feature_importance.csv"
            self.feature_importance.to_csv(importance_path, index=False)
            saved_paths['feature_importance'] = importance_path
            print(f"📊 Feature importance saved to: {importance_path}")

            # Save top features as JSON
            top_features = self.feature_importance.head(20).to_dict('records')
            top_features_path = model_dir / f"{self.model_name}_{self.task_type}_top_features.json"
            with open(top_features_path, 'w') as f:
                json.dump(top_features, f, indent=2)
            saved_paths['top_features'] = top_features_path

        # 5. Save metrics
        if self.metrics:
            metrics_path = model_dir / f"{self.model_name}_{self.task_type}_metrics.json"
            with open(metrics_path, 'w') as f:
                json.dump(self.metrics, f, indent=2, default=str)
            saved_paths['metrics'] = metrics_path
            print(f"📈 Metrics saved to: {metrics_path}")

        # 6. Save configuration
        if self.config:
            config_path = model_dir / f"{self.model_name}_{self.task_type}_config.json"
            config_dict = self._get_config_dict()
            with open(config_path, 'w') as f:
                json.dump(config_dict, f, indent=2, default=str)
            saved_paths['config'] = config_path

        # 7. Save model summary
        summary_path = model_dir / f"{self.model_name}_{self.task_type}_summary.json"
        summary = {
            'model_name': self.model_name,
            'task_type': self.task_type,
            'model_type': self.model_name,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'metrics': self.metrics,
            'top_features': self.feature_importance.head(10).to_dict('records') if self.feature_importance is not None else []
        }
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        saved_paths['summary'] = summary_path
        print(f"📄 Model summary saved to: {summary_path}")

        return saved_paths

    def load_model(self, model_name: str = None) -> Any:
        """
        Load model and its associated files

        Parameters:
        -----------
        model_name : str
            Specific model name to load (default: uses self.model_name)
        """
        if model_name is None:
            model_name = f"{self.model_name}_{self.task_type}"

        model_dir = self._get_model_dir()
        model_path = model_dir / f"{model_name}.joblib"

        if model_path.exists():
            self.model = joblib.load(model_path)
            print(f"✅ Model loaded from: {model_path}")

            # Load metadata if exists
            metadata_path = model_dir / f"{model_name}_metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                print(f"📋 Metadata loaded from: {metadata_path}")

            return self.model

        raise FileNotFoundError(f"Model not found at {model_path}")

    def _get_model_parameters(self) -> Dict[str, Any]:
        """Get model parameters for metadata"""
        if hasattr(self.model, 'get_params'):
            params = self.model.get_params()
            # Convert non-serializable objects
            return {k: str(v) if not isinstance(v, (int, float, str, bool, list, dict, type(None))) else v
                    for k, v in params.items()}
        return {}

    def _get_config_dict(self) -> Dict[str, Any]:
        """Get configuration as dictionary"""
        if hasattr(self.config, 'to_dict'):
            return self.config.to_dict()
        return {}