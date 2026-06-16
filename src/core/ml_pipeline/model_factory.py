# src/core/ml_pipeline/model_factory.py
"""
Model Factory - Creates and manages ML models with proper naming
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
from pathlib import Path
import sys
from datetime import datetime
import json

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab
from src.core.preprocessing.utils import setup_logger
from src.core.ml_pipeline.xgboost_model import XGBoostModel
from src.core.ml_pipeline.lightgbm_model import LightGBMModel
from src.core.ml_pipeline.catboost_model import CatBoostModel


class ModelFactory:
    """
    Factory class for creating and managing ML models
    """

    def __init__(self, config: Any, random_seed: int = 42):
        self.config = config
        self.random_seed = random_seed
        self.logger = setup_logger('model_factory', 'factory')
        self.models = {}
        self.results = {}

    def create_model(self, model_type: str, task_type: str = 'classification') -> Any:
        """
        Create a model instance with proper naming

        Parameters:
        -----------
        model_type : str
            'xgboost', 'lightgbm', or 'catboost'
        task_type : str
            'classification' or 'regression'
        """
        model_type = model_type.lower()

        if model_type == 'xgboost':
            model = XGBoostModel(self.config, task_type, self.random_seed)
        elif model_type == 'lightgbm':
            model = LightGBMModel(self.config, task_type, self.random_seed)
        elif model_type == 'catboost':
            model = CatBoostModel(self.config, task_type, self.random_seed)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        self.logger.info(f"Created {model_type}_{task_type} model")
        return model

    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                         X_val: Optional[pd.DataFrame] = None,
                         y_val: Optional[pd.Series] = None,
                         task_type: str = 'classification') -> Dict[str, Any]:

        self.logger.info("=" * 70)
        self.logger.info("TRAINING ALL MODELS")
        self.logger.info("=" * 70)

        model_types = ['xgboost', 'lightgbm', 'catboost']
        results = {}

        for model_type in model_types:
            self.logger.info(f"\n{'='*60}")
            self.logger.info(f"Training {model_type.upper()} for {task_type.upper()}")
            self.logger.info(f"{'='*60}")

            try:
                model = self.create_model(model_type, task_type)
                metrics = model.train(X_train, y_train, X_val, y_val)

                # Save model immediately after training
                saved_paths = model.save_model()

                results[model_type] = {
                    'model': model,
                    'metrics': metrics,
                    'feature_importance': model.get_feature_importance(),
                    'saved_paths': saved_paths
                }

                self.logger.info(f"✅ {model_type.upper()} training completed and saved")
                self.logger.info(f"   Train Score: {metrics.get('train_score', 'N/A'):.4f}")
                if 'validation_score' in metrics:
                    self.logger.info(f"   Validation Score: {metrics.get('validation_score', 'N/A'):.4f}")

            except Exception as e:
                self.logger.error(f"❌ Failed to train {model_type}: {e}")
                results[model_type] = {'error': str(e)}

        self.models = results
        self.results = results

        return results

    def get_best_model(self, metric: str = 'validation_score') -> Tuple[str, Any, float, Dict]:
        """
        Get the best model based on specified metric

        Returns:
        --------
        Tuple of (model_name, model_instance, best_score, saved_paths)
        """
        best_model = None
        best_score = -np.inf
        best_name = None
        best_paths = None

        for name, result in self.models.items():
            if 'error' in result:
                continue

            metrics = result['metrics']
            score = metrics.get(metric, metrics.get('train_score', -np.inf))

            if isinstance(score, (int, float)) and score > best_score:
                best_score = score
                best_model = result['model']
                best_name = name
                best_paths = result.get('saved_paths', {})

        return best_name, best_model, best_score, best_paths

    def generate_model_report(self, task_type: str = 'classification') -> str:
        """Generate comprehensive model comparison report"""

        report_lines = []
        report_lines.append("=" * 100)
        report_lines.append(f"MODEL COMPARISON REPORT - {task_type.upper()}")
        report_lines.append("=" * 100)
        report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"Random Seed: {self.random_seed}")
        report_lines.append("=" * 100)
        report_lines.append("")

        report_lines.append("1. MODEL PERFORMANCE SUMMARY")
        report_lines.append("-" * 70)
        report_lines.append(f"{'Model':<20} {'Train Score':<15} {'Validation Score':<15} {'Best Metric'}")
        report_lines.append("-" * 70)

        for name, result in self.models.items():
            if 'error' in result:
                report_lines.append(f"{name.upper():<20} {'ERROR':<15} {'ERROR':<15} {result['error']}")
            else:
                metrics = result['metrics']
                train_score = f"{metrics.get('train_score', 'N/A'):.4f}" if isinstance(metrics.get('train_score'), (int, float)) else str(metrics.get('train_score', 'N/A'))
                val_score = f"{metrics.get('validation_score', 'N/A'):.4f}" if isinstance(metrics.get('validation_score'), (int, float)) else str(metrics.get('validation_score', 'N/A'))

                report_lines.append(f"{name.upper():<20} {train_score:<15} {val_score:<15} {metrics.get('validation_roc_auc', metrics.get('validation_r2', 'N/A'))}")

        report_lines.append("")
        report_lines.append("2. BEST MODEL")
        report_lines.append("-" * 70)
        best_name, _, best_score, best_paths = self.get_best_model()
        report_lines.append(f"✓ Best Model: {best_name.upper()}_{task_type}")
        report_lines.append(f"✓ Best Score: {best_score:.4f}")

        if best_paths:
            report_lines.append(f"\n✓ Model Files:")  # noqa: F541
            for key, path in best_paths.items():
                report_lines.append(f"   - {key}: {path}")

        report_lines.append("")
        report_lines.append("3. FEATURE IMPORTANCE - TOP 10 FEATURES")
        report_lines.append("-" * 70)

        for name, result in self.models.items():
            if 'error' in result:
                continue

            report_lines.append(f"\n{name.upper()}:")
            if result['feature_importance'] is not None and len(result['feature_importance']) > 0:
                for idx, row in result['feature_importance'].head(10).iterrows():
                    report_lines.append(f"   {idx+1:2d}. {row['feature']:<45} {row['importance']:.6f}")
            else:
                report_lines.append("   No feature importance available")

        report_lines.append("")
        report_lines.append("4. SAVED MODEL LOCATIONS")
        report_lines.append("-" * 70)

        for name, result in self.models.items():
            if 'error' in result:
                continue

            report_lines.append(f"\n{name.upper()}_{task_type}:")
            report_lines.append(f"   Directory: {path_lab.output_models / f'{name}_{task_type}'}")
            if 'saved_paths' in result:
                for key, path in result['saved_paths'].items():
                    report_lines.append(f"   - {key}: {path.name}")

        report_lines.append("")
        report_lines.append("5. RECOMMENDATIONS")
        report_lines.append("-" * 70)

        if task_type == 'classification':
            report_lines.append("✓ Recommended evaluation metrics: Accuracy, Precision, Recall, F1-Score, ROC-AUC")
            report_lines.append("✓ For production, use the best model for inference")
            report_lines.append("✓ Models are saved in both .joblib and .pkl formats")
        else:
            report_lines.append("✓ Recommended evaluation metrics: R², RMSE, MAE, MAPE")
            report_lines.append("✓ Consider log transformation for skewed targets")

        report_lines.append("")
        report_lines.append("=" * 100)
        report_lines.append("END OF REPORT")
        report_lines.append("=" * 100)

        report_text = "\n".join(report_lines)

        # Save report
        report_dir = path_lab.output / 'reports' / 'models'
        report_dir.mkdir(parents=True, exist_ok=True)
        report_path = report_dir / f'model_comparison_report_{task_type}.txt'

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        self.logger.info(f"📄 Model report saved to: {report_path}")

        return report_text

    def list_saved_models(self) -> pd.DataFrame:
        """List all saved models with their metadata"""
        models_info = []

        for model_dir in path_lab.output_models.glob('*'):
            if model_dir.is_dir():
                # Skip macOS resource fork files (starting with ._)
                for meta_file in model_dir.glob('*_metadata.json'):
                    if meta_file.name.startswith('._'):
                        continue
                    try:
                        with open(meta_file, 'r', encoding='utf-8') as f:
                            metadata = json.load(f)
                        models_info.append({
                            'model_name': metadata.get('model_name', 'N/A'),
                            'task_type': metadata.get('task_type', 'N/A'),
                            'training_completed': metadata.get('training_completed', 'N/A'),
                            'n_features': metadata.get('n_features', 0),
                            'model_dir': str(model_dir)
                        })
                    except Exception as e:
                        self.logger.debug(f"Skipping {meta_file}: {e}")

        return pd.DataFrame(models_info)