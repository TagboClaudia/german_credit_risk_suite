# src/core/ml_pipeline/run_ml_pipeline.py
"""
Complete ML Pipeline Runner - Trains and evaluates all models
Runs both Classification and Regression tasks by default
Includes comprehensive visualizations: ROC curves, Confusion Matrices, Feature Importance, etc.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
import argparse
from typing import Dict, Any, Tuple
import time
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab
from src.core.ml_pipeline.model_factory import ModelFactory
from src.core.config.config import get_classification_config, get_regression_config

# Set matplotlib backend before any import
import os

os.environ['MPLBACKEND'] = 'Agg'

# Import sklearn metrics regardless of matplotlib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    roc_curve, auc, confusion_matrix, classification_report,
    precision_recall_curve, average_precision_score,
    r2_score, mean_squared_error, mean_absolute_error
)

# Safe import for visualization libraries
MATPLOTLIB_AVAILABLE = False
try:
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    MATPLOTLIB_AVAILABLE = True
    print("✅ Visualization libraries loaded successfully")
except Exception as e:
    print(f"⚠️ Visualization libraries not available: {e}")
    print("   Continuing without plots...")


def load_processed_data(task_type: str = 'classification') -> Tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load processed or engineered data for training"""

    processed_dir = path_lab.data_processed

    if task_type == 'classification':
        # Try to load reduced/engineered datasets first
        reduced_train = processed_dir / 'train_reduced.csv'
        reduced_val = processed_dir / 'validation_reduced.csv'
        reduced_test = processed_dir / 'test_reduced.csv'

        if reduced_train.exists():
            print("   ✅ Loading reduced classification dataset...")
            X_train = pd.read_csv(reduced_train)
            X_val = pd.read_csv(reduced_val) if reduced_val.exists() else None
            X_test = pd.read_csv(reduced_test) if reduced_test.exists() else None

            y_train = pd.read_csv(processed_dir / 'train_target.csv').iloc[:, 0]
            y_val = pd.read_csv(processed_dir / 'validation_target.csv').iloc[:, 0] if reduced_val.exists() else None
            y_test = pd.read_csv(processed_dir / 'test_target.csv').iloc[:, 0] if reduced_test.exists() else None

            print(f"   Using reduced features: {X_train.shape[1]} columns")

        else:
            train_path = processed_dir / 'train_after_preprocessing.csv'
            val_path = processed_dir / 'validation_after_preprocessing.csv'
            test_path = processed_dir / 'test_after_preprocessing.csv'

            print("   Loading preprocessed classification data...")
            train_df = pd.read_csv(train_path)
            val_df = pd.read_csv(val_path) if val_path.exists() else None
            test_df = pd.read_csv(test_path) if test_path.exists() else None

            X_train = train_df.drop(columns=['Credit_Approved'])
            y_train = train_df['Credit_Approved']

            if val_df is not None:
                X_val = val_df.drop(columns=['Credit_Approved'])
                y_val = val_df['Credit_Approved']
            else:
                X_val, y_val = None, None

            if test_df is not None:
                X_test = test_df.drop(columns=['Credit_Approved'])
                y_test = test_df['Credit_Approved']
            else:
                X_test, y_test = None, None

    elif task_type == 'regression':
        reduced_train = processed_dir / 'train_regression_reduced.csv'
        reduced_test = processed_dir / 'test_regression_reduced.csv'

        if reduced_train.exists():
            print("   ✅ Loading reduced regression dataset...")
            X_train = pd.read_csv(reduced_train)
            X_test = pd.read_csv(reduced_test) if reduced_test.exists() else None

            y_train = pd.read_csv(processed_dir / 'train_regression_target.csv').iloc[:, 0]
            y_test = pd.read_csv(processed_dir / 'test_regression_target.csv').iloc[
                :, 0] if reduced_test.exists() else None

            print(f"   Using reduced features: {X_train.shape[1]} columns")

        else:
            train_path = processed_dir / 'train_after_preprocessing.csv'
            test_path = processed_dir / 'test_after_preprocessing.csv'

            print("   Loading preprocessed regression data...")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path) if test_path.exists() else None

            X_train = train_df.drop(columns=['Approved_Loan_Amount_EUR'])
            y_train = train_df['Approved_Loan_Amount_EUR']

            if test_df is not None:
                X_test = test_df.drop(columns=['Approved_Loan_Amount_EUR'])
                y_test = test_df['Approved_Loan_Amount_EUR']
            else:
                X_test, y_test = None, None

        X_val, y_val = None, None

    else:
        raise ValueError(f"Unknown task type: {task_type}")

    return X_train, X_val, X_test, y_train, y_val, y_test


def plot_roc_curves(models_results: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series,
                    task_type: str, save_dir: Path):
    """Plot ROC curves for all models"""
    if not MATPLOTLIB_AVAILABLE:
        return

    try:
        plt.figure(figsize=(10, 8))

        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
        color_idx = 0

        for name, result in models_results.items():
            if 'error' in result:
                continue

            model = result['model']
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)

                plt.plot(fpr, tpr, color=colors[color_idx % len(colors)],
                         lw=2, label=f'{name.upper()} (AUC = {roc_auc:.4f})')
                color_idx += 1

        plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curves - {task_type.upper()}', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = save_dir / f'roc_curves_{task_type}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📈 ROC curves saved to: {save_path}")
    except Exception as e:
        print(f"   ⚠️ Could not generate ROC curves: {e}")


def plot_confusion_matrices(models_results: Dict[str, Any], X_test: pd.DataFrame,
                            y_test: pd.Series, task_type: str, save_dir: Path):
    """Plot confusion matrices for all models"""
    if not MATPLOTLIB_AVAILABLE:
        return

    try:
        n_models = len([r for r in models_results.values() if 'error' not in r])
        if n_models == 0:
            return

        fig, axes = plt.subplots(1, n_models, figsize=(6 * n_models, 5))
        if n_models == 1:
            axes = [axes]

        for idx, (name, result) in enumerate(models_results.items()):
            if 'error' in result:
                continue

            model = result['model']
            y_pred = model.predict(X_test)
            cm = confusion_matrix(y_test, y_pred)

            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                        xticklabels=['Rejected', 'Approved'],
                        yticklabels=['Rejected', 'Approved'])
            axes[idx].set_title(f'{name.upper()} Confusion Matrix', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel('Predicted')
            axes[idx].set_ylabel('Actual')

        plt.tight_layout()
        save_path = save_dir / f'confusion_matrices_{task_type}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📊 Confusion matrices saved to: {save_path}")
    except Exception as e:
        print(f"   ⚠️ Could not generate confusion matrices: {e}")


def plot_precision_recall_curve(models_results: Dict[str, Any], X_test: pd.DataFrame,
                                y_test: pd.Series, task_type: str, save_dir: Path):
    """Plot Precision-Recall curves for classification models"""
    if not MATPLOTLIB_AVAILABLE:
        return

    try:
        plt.figure(figsize=(10, 8))

        colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12', '#9b59b6']
        color_idx = 0

        for name, result in models_results.items():
            if 'error' in result:
                continue

            model = result['model']
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
                ap_score = average_precision_score(y_test, y_pred_proba)

                plt.plot(recall, precision, color=colors[color_idx % len(colors)],
                         lw=2, label=f'{name.upper()} (AP = {ap_score:.4f})')
                color_idx += 1

        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(f'Precision-Recall Curves - {task_type.upper()}', fontsize=14, fontweight='bold')
        plt.legend(loc="best", fontsize=10)
        plt.grid(True, alpha=0.3)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])

        plt.tight_layout()
        save_path = save_dir / f'precision_recall_curves_{task_type}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📈 Precision-Recall curves saved to: {save_path}")
    except Exception as e:
        print(f"   ⚠️ Could not generate Precision-Recall curves: {e}")


def plot_model_comparison_bar(results: Dict[str, Any], task_type: str, save_dir: Path):
    """Plot model performance comparison bar chart"""
    if not MATPLOTLIB_AVAILABLE:
        return

    try:
        models = []
        scores = []

        for name, result in results.items():
            if 'error' in result:
                continue
            metrics = result['metrics']
            score = metrics.get('validation_score', metrics.get('train_score', 0))
            models.append(name.upper())
            scores.append(score)

        if not models:
            return

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        bars = ax.bar(models, scores, color=colors[:len(models)], alpha=0.8)

        # Add value labels on bars
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{score:.4f}', ha='center', va='bottom', fontweight='bold')

        ax.set_ylim(0, max(scores) * 1.1)
        ax.set_xlabel('Models', fontsize=12)
        ax.set_ylabel('Performance Score', fontsize=12)
        ax.set_title(f'Model Performance Comparison - {task_type.upper()}', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        save_path = save_dir / f'model_comparison_{task_type}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📊 Model comparison bar chart saved to: {save_path}")
    except Exception as e:
        print(f"   ⚠️ Could not generate model comparison bar chart: {e}")


def plot_feature_importance_comparison(models_results: Dict[str, Any], task_type: str, save_dir: Path):
    """Plot feature importance comparison across models"""
    if not MATPLOTLIB_AVAILABLE:
        return

    try:
        # Collect feature importance from all models
        importance_data = {}
        for name, result in models_results.items():
            if 'error' in result or result['feature_importance'] is None:
                continue

            imp_df = result['feature_importance']
            if imp_df is not None and len(imp_df) > 0:
                importance_data[name] = imp_df.head(10).set_index('feature')['importance'].to_dict()

        if not importance_data:
            return

        # Create comparison plot
        fig, ax = plt.subplots(figsize=(14, 8))

        # Get all unique features
        all_features = set()
        for data in importance_data.values():
            all_features.update(data.keys())
        all_features = sorted(list(all_features))[:15]

        # Prepare data for bar chart
        x = np.arange(len(all_features))
        width = 0.8 / len(importance_data)

        for i, (name, data) in enumerate(importance_data.items()):
            values = [data.get(f, 0) for f in all_features]
            offset = (i - len(importance_data) / 2) * width + width / 2
            ax.bar(x + offset, values, width, label=name.upper(), alpha=0.8)

        ax.set_xlabel('Features', fontsize=12)
        ax.set_ylabel('Importance Score', fontsize=12)
        ax.set_title(f'Feature Importance Comparison - {task_type.upper()}', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(all_features, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        save_path = save_dir / f'feature_importance_comparison_{task_type}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📊 Feature importance comparison saved to: {save_path}")
    except Exception as e:
        print(f"   ⚠️ Could not generate feature importance comparison: {e}")


def plot_regression_results(models_results: Dict[str, Any], X_test: pd.DataFrame,
                            y_test: pd.Series, task_type: str, save_dir: Path):
    """Plot regression results: predictions vs actual, residuals, etc."""
    if not MATPLOTLIB_AVAILABLE:
        return

    try:
        n_models = len([r for r in models_results.values() if 'error' not in r])
        if n_models == 0:
            return

        fig, axes = plt.subplots(2, n_models, figsize=(6 * n_models, 10))
        if n_models == 1:
            axes = [[axes[0]], [axes[1]]]

        for idx, (name, result) in enumerate(models_results.items()):
            if 'error' in result:
                continue

            model = result['model']
            y_pred = model.predict(X_test)
            residuals = y_test - y_pred

            # Actual vs Predicted scatter plot
            axes[0][idx].scatter(y_test, y_pred, alpha=0.5, c='#3498db', edgecolors='white', linewidth=0.5)
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            axes[0][idx].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
            axes[0][idx].set_xlabel('Actual Values', fontsize=10)
            axes[0][idx].set_ylabel('Predicted Values', fontsize=10)
            axes[0][idx].set_title(f'{name.upper()} - Actual vs Predicted', fontsize=11, fontweight='bold')
            axes[0][idx].legend()
            axes[0][idx].grid(True, alpha=0.3)

            # Residuals plot
            axes[1][idx].scatter(y_pred, residuals, alpha=0.5, c='#e74c3c', edgecolors='white', linewidth=0.5)
            axes[1][idx].axhline(y=0, color='black', linestyle='-', linewidth=1)
            axes[1][idx].set_xlabel('Predicted Values', fontsize=10)
            axes[1][idx].set_ylabel('Residuals', fontsize=10)
            axes[1][idx].set_title(f'{name.upper()} - Residual Plot', fontsize=11, fontweight='bold')
            axes[1][idx].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = save_dir / f'regression_results_{task_type}.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"   📈 Regression results plots saved to: {save_path}")
    except Exception as e:
        print(f"   ⚠️ Could not generate regression plots: {e}")


def print_classification_results_table(results: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series):
    """Print classification results in a formatted table"""
    print("\n" + "=" * 100)
    print("📊 CLASSIFICATION RESULTS SUMMARY")
    print("=" * 100)

    # Table header
    print(f"{'Model':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'ROC-AUC':<12}")
    print("-" * 75)

    for name, result in results.items():
        if 'error' in result:
            continue

        model = result['model']
        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='binary')
        recall = recall_score(y_test, y_pred, average='binary')
        f1 = f1_score(y_test, y_pred, average='binary')

        try:
            y_pred_proba = model.predict_proba(X_test)
            roc_auc = roc_auc_score(y_test, y_pred_proba[:, 1])
        except Exception:
            roc_auc = 0.0

        print(f"{name.upper():<15} {accuracy:<12.4f} {precision:<12.4f} {recall:<12.4f} {f1:<12.4f} {roc_auc:<12.4f}")

    print("=" * 100)

    # Detailed classification report for best model
    best_name = None
    best_score = -1
    for name, result in results.items():
        if 'error' in result:
            continue
        model = result['model']
        y_pred = model.predict(X_test)
        score = f1_score(y_test, y_pred, average='binary')
        if score > best_score:
            best_score = score
            best_name = name

    if best_name:
        best_model = results[best_name]['model']
        y_pred_best = best_model.predict(X_test)
        print(f"\n📋 Detailed Classification Report for Best Model ({best_name.upper()}):")
        print("-" * 50)
        print(classification_report(y_test, y_pred_best, target_names=['Rejected', 'Approved']))


def print_regression_results_table(results: Dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series):
    """Print regression results in a formatted table"""
    print("\n" + "=" * 100)
    print("📊 REGRESSION RESULTS SUMMARY")
    print("=" * 100)

    # Table header
    print(f"{'Model':<15} {'R²':<12} {'RMSE':<15} {'MAE':<15} {'MAPE (%)':<12}")
    print("-" * 70)

    for name, result in results.items():
        if 'error' in result:
            continue

        model = result['model']
        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

        print(f"{name.upper():<15} {r2:<12.4f} {rmse:<15.2f} {mae:<15.2f} {mape:<12.2f}")

    print("=" * 100)


def run_single_task(
        task_type: str,
        random_seed: int = 42,
        use_processed_data: bool = True
) -> Dict[str, Any]:
    """
    Run ML pipeline for a single task (classification or regression)
    """

    print("\n" + "=" * 80)
    print(f"🤖 RUNNING ML PIPELINE FOR {task_type.upper()}")
    print("=" * 80)

    # Load data
    print("\n📂 Loading data...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_processed_data(task_type)

    print(f"\n📊 Data shapes:")
    print(f"   Train: {X_train.shape}")
    if X_val is not None:
        print(f"   Validation: {X_val.shape}")
    if X_test is not None:
        print(f"   Test: {X_test.shape}")

    print(f"\n🎯 Target distribution:")
    if task_type == 'classification':
        unique, counts = np.unique(y_train, return_counts=True)
        for cls, count in zip(unique, counts):
            label = "Approved" if cls == 1 else "Rejected"
            print(f"   {label}: {count} ({count / len(y_train) * 100:.1f}%)")
    else:
        print(f"   Min: {y_train.min():.2f}, Max: {y_train.max():.2f}, Mean: {y_train.mean():.2f}")

    # Get configuration
    if task_type == 'classification':
        config = get_classification_config()
    else:
        config = get_regression_config()

    # Create model factory and train all models
    print("\n" + "=" * 80)
    print("🚀 TRAINING MODELS")
    print("=" * 80)

    factory = ModelFactory(config, random_seed)

    start_time = time.time()
    results = factory.train_all_models(X_train, y_train, X_val, y_val, task_type)
    training_time = time.time() - start_time

    print(f"\n⏱️ Total training time: {training_time:.2f} seconds")

    # Get best model
    best_name, best_model, best_score, best_paths = factory.get_best_model()

    print("\n" + "=" * 80)
    print("📊 RESULTS SUMMARY")
    print("=" * 80)

    for name, result in results.items():
        if 'error' in result:
            print(f"\n❌ {name.upper()}: Failed - {result['error']}")
        else:
            metrics = result['metrics']
            print(f"\n✅ {name.upper()}_{task_type}:")
            print(f"   Train Score: {metrics.get('train_score', 'N/A'):.4f}")
            if 'validation_score' in metrics:
                print(f"   Validation Score: {metrics.get('validation_score', 'N/A'):.4f}")
            if 'saved_paths' in result:
                print(f"   Saved to: {path_lab.output_models / f'{name}_{task_type}'}")

    print(f"\n🏆 Best Model: {best_name.upper()}_{task_type} (Score: {best_score:.4f})")

    # Create visualizations directory
    viz_dir = path_lab.output_figures / 'model_evaluation' / task_type
    viz_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n📊 Generating visualizations...")
    print(f"   Output directory: {viz_dir}")

    # Test set evaluation
    if X_test is not None and y_test is not None:
        print("\n📈 TEST SET EVALUATION")
        print("-" * 60)

        if task_type == 'classification':
            # Print detailed classification results
            print_classification_results_table(results, X_test, y_test)

            # Generate plots
            if MATPLOTLIB_AVAILABLE:
                plot_roc_curves(results, X_test, y_test, task_type, viz_dir)
                plot_confusion_matrices(results, X_test, y_test, task_type, viz_dir)
                plot_precision_recall_curve(results, X_test, y_test, task_type, viz_dir)
                plot_model_comparison_bar(results, task_type, viz_dir)
                plot_feature_importance_comparison(results, task_type, viz_dir)

        else:  # regression
            # Print detailed regression results
            print_regression_results_table(results, X_test, y_test)

            # Generate plots
            if MATPLOTLIB_AVAILABLE:
                plot_regression_results(results, X_test, y_test, task_type, viz_dir)
                plot_model_comparison_bar(results, task_type, viz_dir)
                plot_feature_importance_comparison(results, task_type, viz_dir)

    # Generate report
    print("\n📝 Generating model report...")
    report = factory.generate_model_report(task_type)

    # List all saved models
    print("\n📋 All Saved Models:")
    models_df = factory.list_saved_models()
    if len(models_df) > 0:
        print(models_df.to_string(index=False))

    print(f"\n📊 Visualizations saved to: {viz_dir}")

    return {
        'factory': factory,
        'results': results,
        'best_model': f"{best_name}_{task_type}",
        'best_score': best_score,
        'best_model_paths': best_paths,
        'training_time': training_time,
        'report': report,
        'visualizations_dir': viz_dir
    }


def run_all_tasks(random_seed: int = 42, use_processed_data: bool = True) -> Dict[str, Any]:
    """
    Run ML pipeline for both classification and regression tasks
    """

    print("\n" + "=" * 80)
    print("🚀 RUNNING ML PIPELINE FOR ALL TASKS (Classification + Regression)")
    print("=" * 80)

    all_results = {}

    # Run classification
    print("\n" + "=" * 80)
    print("📊 TASK 1: CLASSIFICATION")
    print("=" * 80)

    try:
        classification_results = run_single_task('classification', random_seed, use_processed_data)
        all_results['classification'] = classification_results
        print("\n✅ Classification pipeline completed successfully!")
    except Exception as e:
        print(f"\n❌ Classification pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['classification'] = {'error': str(e)}

    # Run regression
    print("\n" + "=" * 80)
    print("📈 TASK 2: REGRESSION")
    print("=" * 80)

    try:
        regression_results = run_single_task('regression', random_seed, use_processed_data)
        all_results['regression'] = regression_results
        print("\n✅ Regression pipeline completed successfully!")
    except Exception as e:
        print(f"\n❌ Regression pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        all_results['regression'] = {'error': str(e)}

    # Print final summary
    print("\n" + "=" * 80)
    print("📊 FINAL SUMMARY - ALL TASKS")
    print("=" * 80)

    for task, results in all_results.items():
        if 'error' in results:
            print(f"\n{task.upper()}: ❌ Failed - {results['error']}")
        else:
            print(f"\n{task.upper()}:")
            print(f"   Best Model: {results.get('best_model', 'N/A')}")
            print(f"   Best Score: {results.get('best_score', 'N/A'):.4f}")
            print(f"   Training Time: {results.get('training_time', 0):.2f} seconds")
            if 'visualizations_dir' in results:
                print(f"   Visualizations: {results['visualizations_dir']}")

    # Generate combined report
    generate_combined_report(all_results, random_seed)

    return all_results


def generate_combined_report(all_results: Dict[str, Any], random_seed: int):
    """Generate a combined report for both tasks"""
    from datetime import datetime

    report_dir = path_lab.output / 'reports' / 'models'
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / 'model_comparison_report_combined.txt'

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("GERMAN CREDIT RISK SUITE - COMBINED MODEL REPORT\n")
        f.write("=" * 100 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Random Seed: {random_seed}\n")
        f.write("=" * 100 + "\n\n")

        f.write("1. CLASSIFICATION RESULTS\n")
        f.write("-" * 60 + "\n")
        if 'classification' in all_results and 'error' not in all_results['classification']:
            results = all_results['classification']
            f.write(f"Best Model: {results.get('best_model', 'N/A')}\n")
            f.write(f"Best Score: {results.get('best_score', 'N/A'):.4f}\n")
            f.write(f"Training Time: {results.get('training_time', 0):.2f} seconds\n")
            f.write(f"Visualizations: {results.get('visualizations_dir', 'N/A')}\n")

            # Add classification metrics
            if 'results' in results:
                for name, result in results['results'].items():
                    if 'error' not in result:
                        metrics = result['metrics']
                        f.write(f"\n   {name.upper()} Metrics:\n")
                        f.write(f"      Train Score: {metrics.get('train_score', 'N/A')}\n")
                        f.write(f"      Validation Score: {metrics.get('validation_score', 'N/A')}\n")
        else:
            f.write("Classification task failed\n")

        f.write("\n2. REGRESSION RESULTS\n")
        f.write("-" * 60 + "\n")
        if 'regression' in all_results and 'error' not in all_results['regression']:
            results = all_results['regression']
            f.write(f"Best Model: {results.get('best_model', 'N/A')}\n")
            f.write(f"Best Score: {results.get('best_score', 'N/A'):.4f}\n")
            f.write(f"Training Time: {results.get('training_time', 0):.2f} seconds\n")
            f.write(f"Visualizations: {results.get('visualizations_dir', 'N/A')}\n")

            # Add regression metrics
            if 'results' in results:
                for name, result in results['results'].items():
                    if 'error' not in result:
                        metrics = result['metrics']
                        f.write(f"\n   {name.upper()} Metrics:\n")
                        f.write(f"      Train Score: {metrics.get('train_score', 'N/A')}\n")
        else:
            f.write("Regression task failed\n")

        f.write("\n3. SAVED MODEL LOCATIONS\n")
        f.write("-" * 60 + "\n")

        for task in ['classification', 'regression']:
            if task in all_results and 'error' not in all_results[task]:
                f.write(f"\n{task.upper()} Models:\n")
                model_dir = path_lab.output_models
                for model_type in ['xgboost', 'lightgbm', 'catboost']:
                    model_path = model_dir / f'{model_type}_{task}'
                    if model_path.exists():
                        f.write(f"   - {model_type}_{task}/ (Directory)\n")

        f.write("\n4. VISUALIZATION FILES\n")
        f.write("-" * 60 + "\n")
        viz_base = path_lab.output_figures / 'model_evaluation'
        if viz_base.exists():
            for task_dir in viz_base.iterdir():
                if task_dir.is_dir():
                    f.write(f"\n{task_dir.name.upper()}:\n")
                    for img in task_dir.glob('*.png'):
                        size = img.stat().st_size / 1024
                        f.write(f"   - {img.name} ({size:.2f} KB)\n")

        f.write("\n" + "=" * 100 + "\n")
        f.write("END OF COMBINED REPORT\n")
        f.write("=" * 100 + "\n")

    print(f"\n📄 Combined report saved to: {report_path}")


# ============================================================================
# MAIN ENTRY POINT FUNCTION (exported for use by other modules)
# ============================================================================

def run_ml_pipeline(task_type: str = 'all', random_seed: int = 42, use_processed_data: bool = True) -> Dict[str, Any]:
    """
    Main entry point for ML pipeline

    Parameters:
    -----------
    task_type : str
        'classification', 'regression', or 'all' (default: 'all')
    random_seed : int
        Random seed for reproducibility (default: 42)
    use_processed_data : bool
        Whether to use preprocessed/engineered data (default: True)

    Returns:
    --------
    Dictionary with results
    """
    if task_type == 'all':
        return run_all_tasks(random_seed, use_processed_data)
    else:
        return run_single_task(task_type, random_seed, use_processed_data)


def main():
    parser = argparse.ArgumentParser(
        description='Run ML pipeline for German Credit Risk Suite',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run both classification and regression (DEFAULT)
  python -m src.core.ml_pipeline.run_ml_pipeline

  # Run only classification
  python -m src.core.ml_pipeline.run_ml_pipeline --task classification

  # Run only regression
  python -m src.core.ml_pipeline.run_ml_pipeline --task regression

  # Run with custom random seed
  python -m src.core.ml_pipeline.run_ml_pipeline --seed 123

  # Run without using processed/engineered data
  python -m src.core.ml_pipeline.run_ml_pipeline --no-processed
        """
    )

    parser.add_argument('--task', type=str, default='all',
                        choices=['classification', 'regression', 'all'],
                        help='Type of ML task to run (default: all)')

    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility (default: 42)')

    parser.add_argument('--no-processed', action='store_true',
                        help='Do not use preprocessed/engineered data')

    args = parser.parse_args()

    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║           GERMAN CREDIT RISK SUITE - ML PIPELINE                ║
    ║                                                                  ║
    ║  This pipeline will:                                             ║
    ║    • Train XGBoost, LightGBM, and CatBoost models               ║
    ║    • Save models as {model_name}_{task_type}.joblib             ║
    ║    • Save metadata, feature importance, and metrics as JSON     ║
    ║    • Generate comprehensive reports                             ║
    ║    • Create ROC curves, confusion matrices, and feature plots   ║
    ║                                                                  ║
    ║  Saved Files per model:                                          ║
    ║    • {model_name}_{task_type}.joblib - Model file               ║
    ║    • {model_name}_{task_type}.pkl - Alternative format          ║
    ║    • {model_name}_{task_type}_metadata.json - Model metadata    ║
    ║    • {model_name}_{task_type}_metrics.json - Performance metrics║
    ║    • {model_name}_{task_type}_feature_importance.csv - Features ║
    ║    • {model_name}_{task_type}_summary.json - Model summary      ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

    # Run based on task selection
    results = run_ml_pipeline(
        task_type=args.task,
        random_seed=args.seed,
        use_processed_data=not args.no_processed
    )

    print("\n" + "=" * 80)
    print("✅ ML PIPELINE COMPLETE!")
    print("=" * 80)

    return results


if __name__ == "__main__":
    main()