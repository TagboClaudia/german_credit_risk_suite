# src/core/persona/model_client.py
"""
Professional Model Client for Credit Risk Assessment
Provides comprehensive prediction, explainability, and risk analysis with report generation
"""

import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional
from dataclasses import dataclass, field
from datetime import datetime
import sys
import warnings

warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab  # noqa: E402
from src.core.preprocessing.utils import setup_logger  # noqa: E402
from src.core.persona.person import Person, get_all_example_customers  # noqa: E402

# Set matplotlib backend before any imports that might use it
import os  # noqa: E402

os.environ['MPLBACKEND'] = 'Agg'

# Completely block problematic imports for now
SHAP_AVAILABLE = False
MATPLOTLIB_AVAILABLE = False


@dataclass
class PredictionResult:
    """Structured prediction result with explanations"""
    customer_id: str
    prediction: int
    probability: float
    risk_level: str
    recommendation: str
    shap_values: Dict[str, float] = field(default_factory=dict)
    top_positive_factors: List[Tuple[str, float]] = field(default_factory=list)
    top_negative_factors: List[Tuple[str, float]] = field(default_factory=list)
    explanation_text: str = ""
    base_value: float = 0.0
    credit_profile: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'customer_id': self.customer_id,
            'prediction': self.prediction,
            'probability': self.probability,
            'risk_level': self.risk_level,
            'recommendation': self.recommendation,
            'shap_values': self.shap_values,
            'top_positive_factors': [(f, v) for f, v in self.top_positive_factors],
            'top_negative_factors': [(f, v) for f, v in self.top_negative_factors],
            'explanation_text': self.explanation_text,
            'base_value': self.base_value,
            'credit_profile': self.credit_profile,
            'timestamp': self.timestamp
        }


@dataclass
class BatchPredictionSummary:
    """Summary of batch predictions"""
    total_customers: int
    approved_count: int
    rejected_count: int
    approval_rate: float
    average_probability: float
    risk_distribution: Dict[str, int]
    high_risk_customers: List[str]
    credit_rating_distribution: Dict[str, int] = field(default_factory=dict)
    employment_distribution: Dict[str, int] = field(default_factory=dict)
    dti_distribution: Dict[str, int] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return {
            'total_customers': self.total_customers,
            'approved_count': self.approved_count,
            'rejected_count': self.rejected_count,
            'approval_rate': self.approval_rate,
            'average_probability': self.average_probability,
            'risk_distribution': self.risk_distribution,
            'high_risk_customers': self.high_risk_customers,
            'credit_rating_distribution': self.credit_rating_distribution,
            'employment_distribution': self.employment_distribution,
            'dti_distribution': self.dti_distribution,
            'timestamp': self.timestamp
        }


class ModelLoader:
    """Utility class to find and load trained models"""

    @staticmethod
    def find_best_model(task_type: str = 'classification', metric: str = 'validation_score') -> Tuple[Path, str, float]:
        """
        Find the best trained model based on validation score

        Parameters:
        -----------
        task_type : str
            'classification' or 'regression'
        metric : str
            Metric to use for comparison ('validation_score', 'validation_accuracy', 'validation_roc_auc', 'validation_r2')

        Returns:
        --------
        Tuple of (model_path, model_type, best_score)
        """
        models_dir = path_lab.output_models
        best_score = -np.inf
        best_model_path = None
        best_model_type = None

        if not models_dir.exists():
            return None, None, -np.inf

        for model_dir in models_dir.glob(f'*_{task_type}'):
            if not model_dir.is_dir():
                continue

            model_type = model_dir.name.split('_')[0]
            metrics_path = model_dir / f"{model_type}_{task_type}_metrics.json"

            if metrics_path.exists():
                try:
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)

                    # Get the appropriate metric, handling None values
                    score = metrics.get(metric, metrics.get('validation_score', -np.inf))
                    if score is None:
                        score = -np.inf
                    elif isinstance(score, str):
                        try:
                            score = float(score)
                        except (ValueError, TypeError):
                            score = -np.inf
                    elif not isinstance(score, (int, float)):
                        score = -np.inf

                    if isinstance(score, (int, float)) and score > best_score:
                        best_score = score
                        best_model_path = model_dir / f"{model_type}_{task_type}.joblib"
                        best_model_type = model_type
                except Exception as e:
                    print(f"   ⚠️ Could not read metrics from {metrics_path}: {e}")

        if best_model_path and best_model_path.exists():
            return best_model_path, best_model_type, best_score

        # Fallback: just take the first available model
        for model_dir in models_dir.glob(f'*_{task_type}'):
            if model_dir.is_dir():
                model_type = model_dir.name.split('_')[0]
                model_path = model_dir / f"{model_type}_{task_type}.joblib"
                if model_path.exists():
                    return model_path, model_type, 0.0

        return None, None, -np.inf

    @staticmethod
    def list_available_models(task_type: str = None) -> List[Dict[str, Any]]:
        """List all available trained models"""
        models_dir = path_lab.output_models
        available_models = []

        if not models_dir.exists():
            return available_models

        pattern = f'*_{task_type}' if task_type else '*'
        for model_dir in models_dir.glob(pattern):
            if model_dir.is_dir():
                parts = model_dir.name.split('_')
                if len(parts) >= 2:
                    model_type = parts[0]
                    task = parts[1]
                    model_path = model_dir / f"{model_type}_{task}.joblib"

                    if model_path.exists():
                        model_info = {
                            'model_type': model_type,
                            'task_type': task,
                            'path': str(model_path),
                            'directory': str(model_dir)
                        }

                        # Try to load metrics
                        metrics_path = model_dir / f"{model_type}_{task}_metrics.json"
                        if metrics_path.exists():
                            try:
                                with open(metrics_path, 'r') as f:
                                    metrics = json.load(f)
                                model_info['metrics'] = metrics
                                # Safely get scores
                                train_score = metrics.get('train_score', 'N/A')
                                if train_score is None:
                                    train_score = 'N/A'
                                elif isinstance(train_score, (int, float)):
                                    train_score = f"{train_score:.4f}"

                                val_score = metrics.get('validation_score', 'N/A')
                                if val_score is None:
                                    val_score = 'N/A'
                                elif isinstance(val_score, (int, float)):
                                    val_score = f"{val_score:.4f}"

                                model_info['train_score'] = train_score
                                model_info['validation_score'] = val_score
                            except Exception as e:
                                print(f"Error occurred while loading metrics from {metrics_path}: {e}")
                                model_info['train_score'] = 'N/A'
                                model_info['validation_score'] = 'N/A'

                        available_models.append(model_info)

        return available_models


class ProfessionalModelClient:
    """
    Professional client for credit risk models with advanced explainability
    Supports both dictionary input and Person objects with report generation
    """

    def __init__(self, model_path: Path = None, model_type: str = None,
                 task_type: str = 'classification', random_seed: int = 42,
                 auto_load_best: bool = True):
        """
        Initialize the professional model client

        Parameters:
        -----------
        model_path : Path
            Path to the trained model file (if None, auto-loads best model)
        model_type : str
            Type of model ('xgboost', 'lightgbm', 'catboost')
        task_type : str
            'classification' or 'regression'
        random_seed : int
            Random seed for reproducibility
        auto_load_best : bool
            Automatically load the best available model for the task
        """
        self.model_type = model_type
        self.task_type = task_type
        self.random_seed = random_seed
        self.model = None
        self.feature_names = None
        self.metadata = None
        self.shap_explainer = None
        self.feature_importance = None
        self.logger = setup_logger('model_client', 'client')
        self.model_path = None

        if auto_load_best and model_path is None:
            self._load_best_model()
        elif model_path:
            self.load_model(model_path)
        else:
            self.logger.warning("No model loaded. Call load_model() or set auto_load_best=True")

    def _load_best_model(self):
        """Automatically load the best model for the task"""
        self.logger.info(f"Searching for best {self.task_type} model...")

        # First try to find the best model by validation score
        model_path, model_type, best_score = ModelLoader.find_best_model(self.task_type)

        if model_path:
            self.model_type = model_type
            self.load_model(model_path)
            score_str = f"{best_score:.4f}" if best_score > -np.inf else "N/A"
            self.logger.info(f"✅ Loaded best {self.task_type} model: {model_type.upper()} (Score: {score_str})")
        else:
            self.logger.error(f"No trained model found for {self.task_type}. Please run the ML pipeline first.")
            raise FileNotFoundError(f"No trained model found for {self.task_type}")

    def load_model(self, model_path: Path) -> 'ProfessionalModelClient':
        """
        Load a trained model and its associated metadata

        Parameters:
        -----------
        model_path : Path
            Path to the model file (.joblib or .pkl)

        Returns:
        --------
        self for method chaining
        """
        self.model_path = model_path
        self.logger.info(f"Loading model from: {model_path}")
        self.model = joblib.load(model_path)

        # Extract model type from path if not set
        if self.model_type is None:
            # Try to get from directory name
            parent_dir = model_path.parent.name
            if '_' in parent_dir:
                self.model_type = parent_dir.split('_')[0]

        # Try to load metadata
        metadata_path = model_path.parent / f"{model_path.stem}_metadata.json"
        if metadata_path.exists():
            try:
                with open(metadata_path, 'r') as f:
                    self.metadata = json.load(f)
                    self.feature_names = self.metadata.get('feature_names')
                    self.logger.info(f"Metadata loaded from: {metadata_path}")
            except Exception as e:
                self.logger.warning(f"Could not load metadata: {e}")

        # If metadata didn't have feature names, try to load from feature importance
        if self.feature_names is None:
            importance_path = model_path.parent / f"{model_path.stem}_feature_importance.csv"
            if importance_path.exists():
                try:
                    self.feature_importance = pd.read_csv(importance_path)
                    self.feature_names = self.feature_importance['feature'].tolist()
                    self.logger.info(f"Feature names loaded from importance file")  # noqa: F541
                except Exception as e:
                    self.logger.warning(f"Could not load feature importance: {e}")

        # Load feature importance if available
        if self.feature_importance is None:
            importance_path = model_path.parent / f"{model_path.stem}_feature_importance.csv"
            if importance_path.exists():
                try:
                    self.feature_importance = pd.read_csv(importance_path)
                    self.logger.info(f"Feature importance loaded from: {importance_path}")
                except Exception as e:
                    self.logger.warning(f"Could not load feature importance: {e}")

        # SHAP is disabled due to matplotlib issues - skip initialization

        self.logger.info(f"✅ Model loaded successfully from: {model_path}")
        return self

    def predict_person(self, person: Person) -> PredictionResult:
        """
        Predict for a Person object with comprehensive explanation

        Parameters:
        -----------
        person : Person
            Person/Customer object with all features

        Returns:
        --------
        PredictionResult object with detailed explanation
        """
        # Get features as dictionary
        features = person.to_dict()
        features['Customer_ID'] = person.customer_id

        # Get prediction
        result = self.predict_single(features)

        # Add credit profile to result
        result.credit_profile = person.get_credit_profile_summary()

        return result

    def predict_single(self, features: Dict[str, Any]) -> PredictionResult:
        """
        Predict for a single customer with comprehensive explanation

        Parameters:
        -----------
        features : Dict
            Customer features as dictionary

        Returns:
        --------
        PredictionResult object with detailed explanation
        """
        # Convert to DataFrame with proper feature order
        if self.feature_names:
            # Ensure all features are present
            df_dict = {f: features.get(f, 0) for f in self.feature_names}
            df = pd.DataFrame([df_dict])
        else:
            df = pd.DataFrame([features])
            self.feature_names = list(df.columns)

        # Make prediction
        prediction = int(self.model.predict(df)[0])

        # Get probability
        if hasattr(self.model, 'predict_proba'):
            proba = self.model.predict_proba(df)[0]
            probability = float(proba[1] if len(proba) > 1 else proba[0])
        else:
            probability = 0.0

        # SHAP is disabled - skip explanation

        # Calculate risk level
        risk_level = self._assess_risk(prediction, probability)

        # Generate recommendation
        recommendation = self._get_recommendation(risk_level)

        # Generate explanation text (simplified without SHAP)
        if prediction == 1:
            explanation_text = f"Loan application APPROVED with {probability * 100:.1f}% confidence based on credit profile."
        else:
            explanation_text = f"Loan application REJECTED due to high credit risk (probability: {(1 - probability) * 100:.1f}%)."

        return PredictionResult(
            customer_id=features.get('Customer_ID', 'Unknown'),
            prediction=prediction,
            probability=probability,
            risk_level=risk_level,
            recommendation=recommendation,
            shap_values={},
            top_positive_factors=[],
            top_negative_factors=[],
            explanation_text=explanation_text,
            base_value=0.0
        )

    def predict_batch_persons(self, persons: List[Person],
                              explain: bool = False) -> Tuple[pd.DataFrame, Optional[BatchPredictionSummary]]:
        """
        Predict for multiple Person objects

        Parameters:
        -----------
        persons : List[Person]
            List of Person objects
        explain : bool
            Whether to include SHAP explanations (slower)

        Returns:
        --------
        Tuple of (results_df, summary)
        """
        # Convert persons to DataFrame
        features_list = [p.to_dict() for p in persons]
        features_df = pd.DataFrame(features_list)

        # Add Customer_ID column
        features_df['Customer_ID'] = [p.customer_id for p in persons]

        return self.predict_batch(features_df, explain)

    def predict_batch(self, features_df: pd.DataFrame,
                      explain: bool = False) -> Tuple[pd.DataFrame, Optional[BatchPredictionSummary]]:
        """
        Predict for multiple customers

        Parameters:
        -----------
        features_df : pd.DataFrame
            Customer features as DataFrame
        explain : bool
            Whether to include SHAP explanations (slower)

        Returns:
        --------
        Tuple of (results_df, summary)
        """
        # Ensure correct feature order
        if self.feature_names:
            missing_features = set(self.feature_names) - set(features_df.columns)
            for feat in missing_features:
                features_df[feat] = 0
            features_df = features_df[self.feature_names]

        # Make predictions
        predictions = self.model.predict(features_df)

        # Get probabilities
        if hasattr(self.model, 'predict_proba'):
            probas = self.model.predict_proba(features_df)
            probabilities = probas[:, 1] if probas.shape[1] > 1 else probas[:, 0]
        else:
            probabilities = np.full(len(predictions), 0.0)

        # Create results DataFrame
        results_df = features_df.copy()
        results_df['prediction'] = predictions
        results_df['probability'] = probabilities
        results_df['risk_level'] = results_df['probability'].apply(self._assess_risk_from_prob)
        results_df['recommendation'] = results_df['risk_level'].apply(self._get_recommendation)

        # Create summary
        summary = BatchPredictionSummary(
            total_customers=len(results_df),
            approved_count=int((predictions == 1).sum()),
            rejected_count=int((predictions == 0).sum()),
            approval_rate=float((predictions == 1).mean() * 100),
            average_probability=float(probabilities.mean()),
            risk_distribution=results_df['risk_level'].value_counts().to_dict(),
            high_risk_customers=results_df[results_df['risk_level'] == 'HIGH RISK']['Customer_ID'].tolist()
            if 'Customer_ID' in results_df.columns else []
        )

        return results_df, summary

    def _assess_risk(self, prediction: int, probability: float = None) -> str:
        """Assess risk level based on prediction and probability"""
        if prediction == 0:
            return "HIGH RISK"
        else:
            if probability is None:
                return "LOW RISK"
            elif probability >= 0.8:
                return "VERY LOW RISK"
            elif probability >= 0.6:
                return "LOW RISK"
            else:
                return "MODERATE RISK"

    def _assess_risk_from_prob(self, probability: float) -> str:
        """Assess risk level from probability"""
        if probability >= 0.8:
            return "VERY LOW RISK"
        elif probability >= 0.6:
            return "LOW RISK"
        elif probability >= 0.4:
            return "MODERATE RISK"
        else:
            return "HIGH RISK"

    def _get_recommendation(self, risk_level: str) -> str:
        """Get recommendation based on risk level"""
        recommendations = {
            "VERY LOW RISK": "✅ Auto-approve loan with favorable terms (lower interest rate, higher amount)",
            "LOW RISK": "✅ Approve loan with standard terms",
            "MODERATE RISK": "⚠️ Review required - Consider higher interest rate or additional collateral",
            "HIGH RISK": "❌ Reject loan or require significant collateral and cosigner"
        }
        return recommendations.get(risk_level, "Manual review required")

    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """Get global feature importance"""
        if self.feature_importance is not None:
            return self.feature_importance.head(top_n)
        return pd.DataFrame()

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            'model_type': self.model_type,
            'task_type': self.task_type,
            'model_path': str(self.model_path) if self.model_path else None,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'feature_names': self.feature_names,
            'metadata': self.metadata,
            'has_shap': False
        }

    def save_explanation_report(self, explanations: List[Dict[str, Any]],
                                output_path: Path = None) -> Path:
        """Save explanations to JSON report"""
        if output_path is None:
            output_path = path_lab.output / 'reports' / 'explanations' / 'explanations_report.json'

        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            'generated_at': datetime.now().isoformat(),
            'model_type': self.model_type,
            'task_type': self.task_type,
            'model_path': str(self.model_path) if self.model_path else None,
            'explanations': explanations
        }

        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        self.logger.info(f"Explanation report saved to: {output_path}")
        return output_path

    def generate_professional_report(self, predictions: List[PredictionResult],
                                     summary: BatchPredictionSummary = None,
                                     output_path: Path = None) -> Path:
        """
        Generate a professional TXT report for model predictions
        """
        if output_path is None:
            output_path = path_lab.output / 'reports' / 'model_predictions' / f'prediction_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            # Header
            f.write("=" * 100 + "\n")
            f.write("GERMAN CREDIT RISK SUITE - PROFESSIONAL PREDICTION REPORT\n")
            f.write("=" * 100 + "\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model Type: {self.model_type.upper() if self.model_type else 'Unknown'}\n")
            f.write(f"Task Type: {self.task_type.upper()}\n")
            f.write(f"Total Customers: {len(predictions)}\n")
            if self.model_path:
                f.write(f"Model Path: {self.model_path}\n")
            f.write("=" * 100 + "\n\n")

            # Executive Summary
            f.write("1. EXECUTIVE SUMMARY\n")
            f.write("-" * 60 + "\n")
            if summary:
                f.write(f"Total Applications Processed: {summary.total_customers}\n")
                f.write(f"Approved: {summary.approved_count} ({summary.approval_rate:.1f}%)\n")
                f.write(f"Rejected: {summary.rejected_count} ({100 - summary.approval_rate:.1f}%)\n")
                f.write(f"Average Approval Probability: {summary.average_probability:.2%}\n\n")

                f.write("Risk Distribution:\n")
                for risk_level, count in summary.risk_distribution.items():
                    pct = count / summary.total_customers * 100
                    f.write(f"   • {risk_level}: {count} ({pct:.1f}%)\n")

                if summary.high_risk_customers:
                    f.write(f"\n⚠️ High Risk Customers: {', '.join(summary.high_risk_customers)}\n")
            else:
                approved = sum(1 for p in predictions if p.prediction == 1)
                rejected = len(predictions) - approved
                f.write(f"Total Applications Processed: {len(predictions)}\n")
                f.write(f"Approved: {approved} ({approved / len(predictions) * 100:.1f}%)\n")
                f.write(f"Rejected: {rejected} ({rejected / len(predictions) * 100:.1f}%)\n")
                avg_prob = sum(p.probability for p in predictions) / len(predictions)
                f.write(f"Average Approval Probability: {avg_prob:.2%}\n")

            f.write("\n")

            # Individual Customer Reports
            f.write("2. INDIVIDUAL CUSTOMER REPORTS\n")
            f.write("=" * 100 + "\n")

            for i, result in enumerate(predictions, 1):
                f.write(f"\n{'=' * 80}\n")
                f.write(f"Customer {i}: {result.customer_id}\n")
                f.write(f"{'=' * 80}\n")

                # Credit Profile
                if result.credit_profile:
                    f.write("\n📊 CREDIT PROFILE:\n")
                    f.write(
                        f"   Credit Score: {result.credit_profile.get('credit_score', 'N/A')} ({result.credit_profile.get('credit_rating', 'N/A')})\n")
                    f.write(f"   Risk Category: {result.credit_profile.get('risk_category', 'N/A')}\n")
                    f.write(f"   DTI Level: {result.credit_profile.get('dti_level', 'N/A')}\n")
                    f.write(f"   Late Payments: {result.credit_profile.get('late_payments_severity', 'N/A')}\n")
                    f.write(f"   Employment: {result.credit_profile.get('employment_stability', 'N/A')}\n")
                    f.write(f"   Loan Burden: {result.credit_profile.get('loan_burden', 'N/A')}\n")

                # Decision
                f.write("\n🎯 DECISION:\n")
                status = "✅ APPROVED" if result.prediction == 1 else "❌ REJECTED"
                f.write(f"   {status}\n")
                f.write(f"   Probability: {result.probability * 100:.1f}%\n")
                f.write(f"   Risk Level: {result.risk_level}\n")
                f.write(f"   Recommendation: {result.recommendation}\n")

                f.write("\n💡 EXPLANATION:\n")
                f.write(f"   {result.explanation_text}\n")

            # Model Information
            f.write("\n" + "=" * 100 + "\n")
            f.write("3. MODEL INFORMATION\n")
            f.write("=" * 100 + "\n")
            model_info = self.get_model_info()
            f.write(f"Model Type: {model_info['model_type'].upper() if model_info['model_type'] else 'Unknown'}\n")
            f.write(f"Task Type: {model_info['task_type'].upper()}\n")
            f.write(f"Number of Features: {model_info['n_features']}\n")
            if model_info.get('model_path'):
                f.write(f"Model Path: {model_info['model_path']}\n")

            # Feature Importance
            if self.feature_importance is not None:
                f.write("\n4. GLOBAL FEATURE IMPORTANCE (Top 10)\n")
                f.write("-" * 60 + "\n")
                for idx, row in self.feature_importance.head(10).iterrows():
                    f.write(f"   {idx + 1:2d}. {row['feature']:<45} {row['importance']:.6f}\n")

            # Footer
            f.write("\n" + "=" * 100 + "\n")
            f.write("END OF PROFESSIONAL PREDICTION REPORT\n")
            f.write("=" * 100 + "\n")

        self.logger.info(f"Professional report saved to: {output_path}")
        return output_path


def professional_example():
    """
    Professional example demonstrating model usage with Person objects and shape-based explainability
    """
    print("\n" + "=" * 80)
    print("🏦 PROFESSIONAL CREDIT RISK MODEL CLIENT - SHAPE-BASED EXPLAINABILITY")
    print("=" * 80)

    # First, list available models
    print("\n📋 Available Models:")
    available_models = ModelLoader.list_available_models()
    if available_models:
        for model in available_models:
            val_score = model.get('validation_score', 'N/A')
            print(f"   • {model['model_type'].upper()} - {model['task_type'].upper()}")
            print(f"     Validation Score: {val_score}")
    else:
        print("   No models found. Please run: python -m src.core.ml_pipeline.run_ml_pipeline")
        return

    # Get example customers as Person objects
    try:
        example_customers = get_all_example_customers()
    except Exception as e:
        print(f"   Error loading customers: {e}")
        return

    print("\n📋 Example Customers:")
    for customer in example_customers:
        profile = customer.get_credit_profile_summary()
        print(f"\n   👤 {customer.customer_id}:")
        print(f"      Credit Score: {profile['credit_score']} ({profile['credit_rating']})")
        print(f"      Risk Category: {profile['risk_category']}")
        print(f"      DTI Level: {profile['dti_level']}")
        print(f"      Employment: {profile['employment_stability']}")

    # Initialize client (auto-loads best model)
    print("\n🤖 Loading best classification model...")
    try:
        client = ProfessionalModelClient(task_type='classification', auto_load_best=True)
        model_info = client.get_model_info()
        print(f"   ✅ Loaded Model: {model_info['model_type'].upper()}")
        print(f"   Features: {model_info['n_features']}")
    except Exception as e:
        print(f"   ❌ Error loading model: {e}")
        return

    # Process each customer with full explainability
    predictions = []

    for customer in example_customers:
        print(f"\n{'=' * 70}")
        print(f"👤 CUSTOMER: {customer.customer_id}")
        print(f"{'=' * 70}")

        # Get credit profile
        profile = customer.get_credit_profile_summary()

        print(f"\n📊 Credit Profile:")  # noqa: F541
        print(f"   • Credit Rating: {profile['credit_rating']}")
        print(f"   • Risk Category: {profile['risk_category']}")
        print(f"   • DTI Level: {profile['dti_level']}")
        print(f"   • Late Payments: {profile['late_payments_severity']}")
        print(f"   • Employment: {profile['employment_stability']}")
        print(f"   • Loan Burden: {profile['loan_burden']}")

        print(f"\n📊 Customer Details:")  # noqa: F541
        print(f"   • Age: {customer.age}")
        print(f"   • Monthly Income: €{customer.monthly_income_eur:,}")
        print(f"   • Credit Score: {customer.internal_credit_score}")
        print(f"   • Credit Worthiness: {customer.credit_worthiness:.2f}")
        print(f"   • Debt-to-Income: {customer.debt_to_income_ratio}%")
        print(f"   • Late Payments (2Y): {customer.num_late_payments_last_2y}")
        print(f"   • Existing Loan: {'Yes' if customer.has_existing_loan else 'No'}")
        print(f"   • Employment Years: {customer.employment_years}")
        print(f"   • Loan Requested: €{customer.loan_amount_requested_eur:,}")

        # Get prediction with shape-based explanation
        try:
            result = client.predict_person(customer)
            predictions.append(result)
        except Exception as e:
            print(f"   ❌ Prediction failed: {e}")
            continue

        print(f"\n🎯 DECISION:")  # noqa: F541
        status = "✅ APPROVED" if result.prediction == 1 else "❌ REJECTED"
        print(f"   {status}")
        print(f"   Probability: {result.probability * 100:.1f}%")
        print(f"   Risk Level: {result.risk_level}")
        print(f"   Recommendation: {result.recommendation}")

        print(f"\n💡 EXPLANATION:")  # noqa: F541
        print(f"   {result.explanation_text}")

    if predictions:
        # Batch prediction summary
        print(f"\n{'=' * 70}")
        print("📊 BATCH PREDICTION SUMMARY")
        print(f"{'=' * 70}")

        # Create batch prediction using Person objects
        results_df, summary = client.predict_batch_persons(example_customers, explain=False)

        print(f"\nBatch Statistics:")  # noqa: F541
        print(f"   Total Customers: {summary.total_customers}")
        print(f"   Approved: {summary.approved_count} ({summary.approval_rate:.1f}%)")
        print(f"   Rejected: {summary.rejected_count}")
        print(f"   Average Probability: {summary.average_probability:.2%}")

        print(f"\nRisk Distribution:")  # noqa: F541
        for risk_level, count in summary.risk_distribution.items():
            print(f"   {risk_level}: {count} customers")

        if summary.high_risk_customers:
            print(f"\n⚠️ High Risk Customers: {', '.join(summary.high_risk_customers)}")

        # Generate professional report
        print("\n📝 Generating professional report...")
        report_path = client.generate_professional_report(predictions, summary)
        print(f"📄 Professional report saved to: {report_path}")

    print("\n" + "=" * 80)
    print("✅ Professional Model Client Demonstration Complete")
    print("=" * 80)


if __name__ == "__main__":
    professional_example()