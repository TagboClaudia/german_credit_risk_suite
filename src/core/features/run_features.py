# src/core/features/run_features.py
"""
Run feature engineering and selection pipeline
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
import argparse
from typing import Dict, Any, Tuple

sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.processing.loader import DataLoader
from src.core.features.feature_engineering import FeatureEngineer
from src.core.features.feature_selection import FeatureSelector
from src.core.features.feature_importance import FeatureImportanceAnalyzer
from src.core.utils.paths import path_lab


def load_classification_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Load classification data from processed or raw files"""

    # First try to load from processed data
    train_path = path_lab.data_processed / 'train_after_preprocessing.csv'
    val_path = path_lab.data_processed / 'validation_after_preprocessing.csv'
    test_path = path_lab.data_processed / 'test_after_preprocessing.csv'

    if train_path.exists() and val_path.exists() and test_path.exists():
        print("   Loading from preprocessed data...")
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)

        # Check if target column exists
        if 'Credit_Approved' in train_df.columns:
            X_train = train_df.drop(columns=['Credit_Approved'])
            y_train = train_df['Credit_Approved']
            X_val = val_df.drop(columns=['Credit_Approved'])
            y_val = val_df['Credit_Approved']
            X_test = test_df.drop(columns=['Credit_Approved'])
            y_test = test_df['Credit_Approved']
            return X_train, X_val, X_test, y_train, y_val, y_test

    # If not found, load from raw data using DataLoader
    print("   Loading from raw data using DataLoader...")
    loader = DataLoader(random_seed=42)
    X_train, y_train = loader.load_classification_data(split='train')
    X_val, y_val = loader.load_classification_data(split='validation')
    X_test, y_test = loader.load_classification_data(split='test')

    return X_train, X_val, X_test, y_train, y_val, y_test


def load_regression_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load regression data from processed or raw files"""

    # First try to load from processed data
    train_path = path_lab.data_processed / 'train_after_preprocessing.csv'
    test_path = path_lab.data_processed / 'test_after_preprocessing.csv'

    if train_path.exists() and test_path.exists():
        print("   Loading from preprocessed data...")
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        # Check if target column exists
        if 'Approved_Loan_Amount_EUR' in train_df.columns:
            X_train = train_df.drop(columns=['Approved_Loan_Amount_EUR'])
            y_train = train_df['Approved_Loan_Amount_EUR']
            X_test = test_df.drop(columns=['Approved_Loan_Amount_EUR'])
            y_test = test_df['Approved_Loan_Amount_EUR']
            return X_train, X_test, y_train, y_test

    # If not found, load from raw data using DataLoader
    print("   Loading from raw data using DataLoader...")
    loader = DataLoader(random_seed=42)
    X_train, y_train = loader.load_regression_data(target_type='loan_amount', split='train')
    X_test, y_test = loader.load_regression_data(target_type='loan_amount', split='test')

    return X_train, X_test, y_train, y_test


def run_feature_pipeline(random_seed: int = 42) -> Dict[str, Any]:
    """Run feature pipeline for both classification and regression tasks"""
    print("\n" + "=" * 80)
    print("🚀 RUNNING COMPLETE FEATURE PIPELINE")
    print("=" * 80)

    results = {
        'classification': run_classification_features(random_seed),
        'regression': run_regression_features(random_seed)
    }

    return results


def run_classification_features(random_seed: int = 42) -> Dict[str, Any]:
    """Run feature engineering for classification task"""

    print("\n" + "=" * 80)
    print("🏦 FEATURE ENGINEERING - CLASSIFICATION TASK")
    print("=" * 80)

    # Load data
    print("\n📂 Loading classification data...")
    X_train, X_val, X_test, y_train, y_val, y_test = load_classification_data()

    print(f"   Train shape: {X_train.shape}")
    print(f"   Validation shape: {X_val.shape}")
    print(f"   Test shape: {X_test.shape}")
    print(f"   Target distribution: 0={sum(y_train == 0)}, 1={sum(y_train == 1)}")

    # Feature Engineering
    print("\n🔧 Step 1: Feature Engineering...")
    engineer = FeatureEngineer(random_seed=random_seed)

    X_train_engineered = engineer.create_all_features(X_train, 'train_classification')
    X_val_engineered = engineer.create_all_features(X_val, 'val_classification')
    X_test_engineered = engineer.create_all_features(X_test, 'test_classification')

    engineer.save_features_report(X_train_engineered, 'classification')

    print(f"   Created {len(engineer.get_created_features())} new features")
    print(f"   New train shape: {X_train_engineered.shape}")

    # Feature Selection
    print("\n🎯 Step 2: Feature Selection...")
    selector = FeatureSelector(random_seed=random_seed)

    # Select features using multiple methods
    methods = ['mutual_info', 'f_score', 'random_forest']
    for method in methods:
        selected = selector.select_features(
            X_train_engineered, y_train,
            task_type='classification',
            method=method,
            n_features=30
        )
        print(f"   {method}: selected {len(selected)} features")

    # Get consensus features
    consensus = selector.get_consensus_features(min_methods=2)
    print(f"\n   Consensus features (selected by ≥2 methods): {len(consensus)}")
    if consensus:
        print(f"   Features: {consensus[:10]}...")

    selector.save_selection_report(X_train_engineered, 'classification', 'classification')

    # Create reduced datasets
    if consensus:
        X_train_reduced = X_train_engineered[consensus]
        X_val_reduced = X_val_engineered[consensus]
        X_test_reduced = X_test_engineered[consensus]
    else:
        X_train_reduced = X_train_engineered
        X_val_reduced = X_val_engineered
        X_test_reduced = X_test_engineered

    print(f"\n📊 Reduced dataset shapes:")
    print(f"   Train: {X_train_reduced.shape}")
    print(f"   Validation: {X_val_reduced.shape}")
    print(f"   Test: {X_test_reduced.shape}")

    # Feature Importance (using a trained model)
    print("\n📈 Step 3: Feature Importance Analysis...")
    from sklearn.ensemble import RandomForestClassifier

    rf = RandomForestClassifier(n_estimators=100, random_state=random_seed, n_jobs=-1)
    rf.fit(X_train_reduced, y_train)

    analyzer = FeatureImportanceAnalyzer(random_seed=random_seed)
    importance_df = analyzer.analyze(
        X_train_reduced, y_train,
        task_type='classification',
        model=rf,
        model_name='random_forest_classification'
    )

    if len(importance_df) > 0:
        print(f"   Top 5 features by combined importance:")
        for idx, (feature, row) in enumerate(importance_df.head(5).iterrows()):
            if 'combined_importance' in row:
                print(f"      {idx + 1}. {feature}: {row['combined_importance']:.4f}")

    # Save engineered datasets
    print("\n💾 Saving engineered datasets...")
    X_train_engineered.to_csv(path_lab.data_processed / 'train_engineered.csv', index=False)
    X_val_engineered.to_csv(path_lab.data_processed / 'validation_engineered.csv', index=False)
    X_test_engineered.to_csv(path_lab.data_processed / 'test_engineered.csv', index=False)

    # Save reduced datasets
    X_train_reduced.to_csv(path_lab.data_processed / 'train_reduced.csv', index=False)
    X_val_reduced.to_csv(path_lab.data_processed / 'validation_reduced.csv', index=False)
    X_test_reduced.to_csv(path_lab.data_processed / 'test_reduced.csv', index=False)

    # Save target variables
    pd.Series(y_train).to_csv(path_lab.data_processed / 'train_target.csv', index=False)
    pd.Series(y_val).to_csv(path_lab.data_processed / 'validation_target.csv', index=False)
    pd.Series(y_test).to_csv(path_lab.data_processed / 'test_target.csv', index=False)

    # Generate feature engineering report
    generate_feature_report(X_train_engineered, X_train_reduced, y_train,
                            engineer.get_created_features(), consensus, 'classification')

    return {
        'engineered_features': engineer.get_created_features(),
        'selected_features': consensus,
        'train_shape': X_train_reduced.shape,
        'val_shape': X_val_reduced.shape,
        'test_shape': X_test_reduced.shape,
        'train_accuracy': float(rf.score(X_train_reduced, y_train)),
        'val_accuracy': float(rf.score(X_val_reduced, y_val)) if len(X_val_reduced) > 0 else None
    }


def run_regression_features(random_seed: int = 42) -> Dict[str, Any]:
    """Run feature engineering for regression task"""

    print("\n" + "=" * 80)
    print("🏦 FEATURE ENGINEERING - REGRESSION TASK")
    print("=" * 80)

    # Load data
    print("\n📂 Loading regression data...")
    X_train, X_test, y_train, y_test = load_regression_data()

    print(f"   Train shape: {X_train.shape}")
    print(f"   Test shape: {X_test.shape}")

    # Feature Engineering
    print("\n🔧 Step 1: Feature Engineering...")
    engineer = FeatureEngineer(random_seed=random_seed)

    X_train_engineered = engineer.create_all_features(X_train, 'train_regression')
    X_test_engineered = engineer.create_all_features(X_test, 'test_regression')

    engineer.save_features_report(X_train_engineered, 'regression')

    print(f"   Created {len(engineer.get_created_features())} new features")
    print(f"   New train shape: {X_train_engineered.shape}")

    # Feature Selection
    print("\n🎯 Step 2: Feature Selection...")
    selector = FeatureSelector(random_seed=random_seed)

    # Select features using multiple methods
    methods = ['mutual_info', 'f_score', 'random_forest']
    for method in methods:
        selected = selector.select_features(
            X_train_engineered, y_train,
            task_type='regression',
            method=method,
            n_features=30
        )
        print(f"   {method}: selected {len(selected)} features")

    # Get consensus features
    consensus = selector.get_consensus_features(min_methods=2)
    print(f"\n   Consensus features (selected by ≥2 methods): {len(consensus)}")
    if consensus:
        print(f"   Features: {consensus[:10]}...")

    selector.save_selection_report(X_train_engineered, 'regression', 'regression')

    # Create reduced datasets
    if consensus:
        X_train_reduced = X_train_engineered[consensus]
        X_test_reduced = X_test_engineered[consensus]
    else:
        X_train_reduced = X_train_engineered
        X_test_reduced = X_test_engineered

    print(f"\n📊 Reduced dataset shapes:")
    print(f"   Train: {X_train_reduced.shape}")
    print(f"   Test: {X_test_reduced.shape}")

    # Feature Importance (using a trained model)
    print("\n📈 Step 3: Feature Importance Analysis...")
    from sklearn.ensemble import RandomForestRegressor

    rf = RandomForestRegressor(n_estimators=100, random_state=random_seed, n_jobs=-1)
    rf.fit(X_train_reduced, y_train)

    analyzer = FeatureImportanceAnalyzer(random_seed=random_seed)
    importance_df = analyzer.analyze(
        X_train_reduced, y_train,
        task_type='regression',
        model=rf,
        model_name='random_forest_regression'
    )

    if len(importance_df) > 0:
        print(f"   Top 5 features by combined importance:")
        for idx, (feature, row) in enumerate(importance_df.head(5).iterrows()):
            if 'combined_importance' in row:
                print(f"      {idx + 1}. {feature}: {row['combined_importance']:.4f}")

    # Save engineered datasets
    print("\n💾 Saving engineered datasets...")
    X_train_engineered.to_csv(path_lab.data_processed / 'train_regression_engineered.csv', index=False)
    X_test_engineered.to_csv(path_lab.data_processed / 'test_regression_engineered.csv', index=False)

    # Save reduced datasets
    X_train_reduced.to_csv(path_lab.data_processed / 'train_regression_reduced.csv', index=False)
    X_test_reduced.to_csv(path_lab.data_processed / 'test_regression_reduced.csv', index=False)

    # Save target variables
    pd.Series(y_train).to_csv(path_lab.data_processed / 'train_regression_target.csv', index=False)
    pd.Series(y_test).to_csv(path_lab.data_processed / 'test_regression_target.csv', index=False)

    # Generate feature engineering report
    generate_feature_report(X_train_engineered, X_train_reduced, y_train,
                            engineer.get_created_features(), consensus, 'regression')

    return {
        'engineered_features': engineer.get_created_features(),
        'selected_features': consensus,
        'train_shape': X_train_reduced.shape,
        'test_shape': X_test_reduced.shape,
        'train_r2': float(rf.score(X_train_reduced, y_train)),
        'test_r2': float(rf.score(X_test_reduced, y_test)) if len(X_test_reduced) > 0 else None
    }


def generate_feature_report(X_original, X_reduced, y, engineered_features, selected_features, task_type):
    """Generate a comprehensive feature engineering report"""

    from datetime import datetime

    reports_dir = path_lab.output / 'reports' / 'features'
    reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = reports_dir / f'feature_engineering_report_{task_type}.txt'

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write(f"GERMAN CREDIT RISK SUITE - FEATURE ENGINEERING REPORT ({task_type.upper()})\n")
        f.write("=" * 100 + "\n")
        f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Report Version: 1.0\n")
        f.write(f"Status: SUCCESS\n")
        f.write(f"Project Root: {path_lab.base_dir}\n")
        f.write("=" * 100 + "\n\n")

        # 1. Feature Engineering Summary
        f.write("=" * 100 + "\n")
        f.write("1. FEATURE ENGINEERING SUMMARY\n")
        f.write("=" * 100 + "\n")
        f.write(f"Original Features: {X_original.shape[1]}\n")
        f.write(f"Engineered Features Created: {len(engineered_features)}\n")
        f.write(f"Total Features After Engineering: {X_original.shape[1]}\n")
        f.write(f"Selected Features (Consensus): {len(selected_features)}\n")
        f.write(f"Features Removed by Selection: {X_original.shape[1] - len(selected_features)}\n\n")

        # 2. Engineered Features List
        f.write("=" * 100 + "\n")
        f.write("2. ENGINEERED FEATURES CREATED\n")
        f.write("=" * 100 + "\n")
        for i, feat in enumerate(engineered_features, 1):
            f.write(f"   {i:3d}. {feat}\n")

        # 3. Selected Features (Consensus)
        f.write("\n" + "=" * 100 + "\n")
        f.write("3. SELECTED FEATURES (CONSENSUS)\n")
        f.write("=" * 100 + "\n")
        if selected_features:
            for i, feat in enumerate(selected_features, 1):
                f.write(f"   {i:3d}. {feat}\n")
        else:
            f.write("   No consensus features found. Using all features.\n")

        # 4. Dataset Statistics
        f.write("\n" + "=" * 100 + "\n")
        f.write("4. DATASET STATISTICS\n")
        f.write("=" * 100 + "\n")
        f.write(f"Training Samples: {X_original.shape[0]}\n")
        f.write(f"Features Before Selection: {X_original.shape[1]}\n")
        f.write(f"Features After Selection: {X_reduced.shape[1]}\n")

        if task_type == 'classification':
            target_dist = y.value_counts().to_dict()
            f.write(f"\nTarget Distribution:\n")
            for label, count in target_dist.items():
                pct = count / len(y) * 100
                label_name = "Approved" if label == 1 else "Rejected"
                f.write(f"   {label_name} ({label}): {count} ({pct:.1f}%)\n")

        # 5. Recommendations
        f.write("\n" + "=" * 100 + "\n")
        f.write("5. RECOMMENDATIONS\n")
        f.write("=" * 100 + "\n")
        f.write(f"• Use the reduced dataset ({X_reduced.shape[1]} features) for faster training\n")
        f.write(f"• The engineered features capture ratio, interaction, and risk score information\n")
        f.write(f"• Consider further feature selection based on model-specific importance\n")

        f.write("\n" + "=" * 100 + "\n")
        f.write("END OF FEATURE ENGINEERING REPORT\n")
        f.write("=" * 100 + "\n")

    print(f"\n📄 Feature engineering report saved to: {report_path}")
    return report_path


def run_all_features(random_seed: int = 42) -> Dict[str, Any]:
    """Run feature engineering for all ML task types"""

    print("\n" + "=" * 80)
    print("🚀 FEATURE ENGINEERING FOR ALL TASKS")
    print("=" * 80)

    results = {}

    # Classification features
    try:
        results['classification'] = run_classification_features(random_seed)
    except Exception as e:
        print(f"❌ Classification feature engineering failed: {e}")
        results['classification'] = {'error': str(e)}

    # Regression features
    try:
        results['regression'] = run_regression_features(random_seed)
    except Exception as e:
        print(f"❌ Regression feature engineering failed: {e}")
        results['regression'] = {'error': str(e)}

    # Print summary
    print("\n" + "=" * 80)
    print("📊 FEATURE ENGINEERING SUMMARY")
    print("=" * 80)

    for task, result in results.items():
        if result and 'error' not in result:
            print(f"\n{task.upper()}:")
            print(f"   Engineered features: {len(result.get('engineered_features', []))}")
            print(f"   Selected features: {len(result.get('selected_features', []))}")
            if 'train_shape' in result:
                print(f"   Train shape: {result['train_shape']}")
            if 'val_shape' in result:
                print(f"   Validation shape: {result['val_shape']}")
            if 'test_shape' in result:
                print(f"   Test shape: {result['test_shape']}")
        elif result and 'error' in result:
            print(f"\n{task.upper()}: ❌ Failed - {result['error']}")

    return results


def main():
    parser = argparse.ArgumentParser(description='Run feature engineering pipeline')
    parser.add_argument('--task', type=str, default='all',
                        choices=['classification', 'regression', 'all'],
                        help='Type of task for feature engineering (default: all)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')

    args = parser.parse_args()

    print("""
    ╔══════════════════════════════════════════════════════════════════╗
    ║     GERMAN CREDIT RISK SUITE - FEATURE ENGINEERING PIPELINE     ║
    ║                                                                  ║
    ║  This pipeline will:                                             ║
    ║    • Create ratio and interaction features                      ║
    ║    • Generate polynomial and binning features                   ║
    ║    • Create risk score composites                               ║
    ║    • Select best features using multiple methods                ║
    ║    • Analyze feature importance                                 ║
    ║    • Save engineered and reduced datasets                       ║
    ║    • Generate comprehensive reports                             ║
    ╚══════════════════════════════════════════════════════════════════╝
    """)

    if args.task == 'all':
        results = run_all_features(random_seed=args.seed)
    elif args.task == 'classification':
        results = run_classification_features(random_seed=args.seed)
    elif args.task == 'regression':
        results = run_regression_features(random_seed=args.seed)
    else:
        results = {}

    print("\n✅ Feature engineering complete!")

    return results


if __name__ == "__main__":
    main()