# src/cli/commands.py
"""
CLI Commands for German Credit Risk Suite
"""

import click
import pandas as pd
import sys
from pathlib import Path
from datetime import datetime
import json
import numpy as np  # noqa: F401

# Add to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

try:
    from src.core.data_generate.data_generator import GermanCreditDataFactory
    from src.core.utils.paths import path_lab
    from src.core.processing.loader import DataLoader
    from src.core.preprocessing.run_preprocessing import (
        run_classification_preprocessing,
        run_regression_preprocessing,
        run_timeseries_preprocessing,
        run_all_preprocessing
    )
    from src.core.preprocessing.preprocessing_reporter import PreprocessingReporter
except ImportError as e:
    print(f"Error importing modules: {e}", file=sys.stderr)
    print(f"Current path: {sys.path}", file=sys.stderr)
    sys.exit(1)


@click.group()
def cli():
    """German Credit Risk Suite - CLI for Credit Risk Analysis"""
    pass


# ============================================================================
# GENERATE COMMANDS
# ============================================================================

@cli.group()
def generate():
    """Generate synthetic credit data"""
    pass


@generate.command()
@click.option('--samples', '-n', default=1000, help='Number of samples to generate')
@click.option('--seed', '-s', default=42, help='Random seed for reproducibility')
@click.option('--nan-ratio', '-m', default=0.05, help='Ratio of missing values (0-1)')
@click.option('--timeseries/--no-timeseries', default=False, help='Include time series columns')
def data(samples, seed, nan_ratio, timeseries):
    """Generate credit dataset with specified parameters"""

    click.echo("\n" + "="*80)
    click.echo("🏦 GENERATING CREDIT DATASET")
    click.echo("="*80)

    click.echo(f"\n📊 Configuration:")  # noqa: F541
    click.echo(f"   ├── Samples: {samples}")
    click.echo(f"   ├── Random Seed: {seed}")
    click.echo(f"   ├── NaN Ratio: {nan_ratio:.1%}")
    click.echo(f"   └── Time Series: {'Yes' if timeseries else 'No'}")

    try:
        # Initialize generator
        generator = GermanCreditDataFactory(
            n_samples=samples,
            random_seed=seed,
            nan_ratio=nan_ratio,
            train_ratio=0.7,
            val_ratio=0.15,
            test_ratio=0.15
        )

        # Generate data
        df = generator.generate(include_time_series=timeseries)

        # Save full dataset
        filename = f'german_credit_{"timeseries" if timeseries else "ml"}.csv'
        generator.save(filename)

        # Save splits
        generator.save_splits('german_credit')

        click.echo(f"\n✅ Dataset generated successfully!")  # noqa: F541
        click.echo(f"   ├── Shape: {df.shape}")
        click.echo(f"   └── Files saved to: {path_lab.data_raw}")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@generate.command()
@click.argument('dataset_type', type=click.Choice(['ml', 'timeseries', 'both']))
@click.option('--samples', '-n', default=1000, help='Number of samples')
def quick(dataset_type, samples):
    """Quick generation with default settings"""

    click.echo(f"\n⚡ Quick generation: {dataset_type}")

    try:
        if dataset_type in ['ml', 'both']:
            click.echo("\n📊 Generating ML dataset...")
            generator_ml = GermanCreditDataFactory(
                n_samples=samples,
                random_seed=42,
                nan_ratio=0.05
            )
            df_ml = generator_ml.generate(include_time_series=False)
            generator_ml.save('german_credit_ml.csv')
            generator_ml.save_splits('german_credit')
            click.echo(f"   ✅ ML dataset complete: {df_ml.shape}")

        if dataset_type in ['timeseries', 'both']:
            click.echo("\n⏰ Generating Time Series dataset...")
            generator_ts = GermanCreditDataFactory(
                n_samples=samples,
                random_seed=42,
                nan_ratio=0.05
            )
            df_ts = generator_ts.generate(include_time_series=True)
            generator_ts.save('german_credit_timeseries.csv')
            click.echo(f"   ✅ Time Series dataset complete: {df_ts.shape}")

        click.echo("\n✅ Quick generation complete!")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


# ============================================================================
# PREPROCESSING COMMANDS
# ============================================================================

@cli.group()
def preprocess():
    """Run preprocessing pipeline"""
    pass


@preprocess.command()
@click.option('--task', '-t', default='all',
              type=click.Choice(['classification', 'regression', 'timeseries', 'all']),
              help='Type of task to preprocess (default: all)')
@click.option('--seed', '-s', default=42, help='Random seed for reproducibility')
def run(task, seed):
    """Run preprocessing pipeline on datasets"""

    click.echo("\n" + "=" * 80)
    click.echo("🏦 GERMAN CREDIT RISK - PREPROCESSING PIPELINE")
    click.echo("=" * 80)

    click.echo(f"\n📊 Configuration:")  # noqa: F541
    click.echo(f"   ├── Task: {task}")
    click.echo(f"   └── Random Seed: {seed}")

    try:
        if task == 'all':
            results = run_all_preprocessing(random_seed=seed)
            click.echo("\n✅ All preprocessing tasks completed!")
        elif task == 'classification':
            results = run_classification_preprocessing(random_seed=seed)
            click.echo("\n✅ Classification preprocessing completed!")
        elif task == 'regression':
            results = run_regression_preprocessing(random_seed=seed)
            click.echo("\n✅ Regression preprocessing completed!")
        elif task == 'timeseries':
            results = run_timeseries_preprocessing(random_seed=seed)
            click.echo("\n✅ Time series preprocessing completed!")

        # Show report location if available
        if isinstance(results, dict) and 'report_path' in results:
            click.echo(f"\n📄 Report saved to: {results['report_path']}")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@preprocess.command()
@click.option('--task', '-t', default='classification',
              type=click.Choice(['classification', 'regression', 'timeseries']),
              help='Type of task to analyze')
def report(task):
    """Generate preprocessing report without running pipeline"""

    click.echo("\n" + "=" * 80)
    click.echo(f"📝 GENERATING PREPROCESSING REPORT ({task.upper()})")
    click.echo("=" * 80)

    try:
        loader = DataLoader(random_seed=42)
        reporter = PreprocessingReporter()

        if task == 'classification':
            X_train, y_train = loader.load_classification_data(split='train')
            train_df = X_train.copy()
            train_df['Credit_Approved'] = y_train

            report_path = reporter.generate_report(
                task_type='classification',
                train_df_before=train_df,
                train_df_after=train_df,
                val_df_before=None,
                val_df_after=None,
                test_df_before=None,
                test_df_after=None,
                preprocessing_log=None,
                config=None
            )

        elif task == 'regression':
            X_train, y_train = loader.load_regression_data(target_type='loan_amount', split='train')
            train_df = X_train.copy()
            train_df['Approved_Loan_Amount_EUR'] = y_train

            report_path = reporter.generate_report(
                task_type='regression',
                train_df_before=train_df,
                train_df_after=train_df,
                val_df_before=None,
                val_df_after=None,
                test_df_before=None,
                test_df_after=None,
                preprocessing_log=None,
                config=None
            )

        elif task == 'timeseries':
            ts_data = loader.load_timeseries_data()

            class SimpleConfig:
                def __init__(self):
                    self.numerical_imputation = 'median'
                    self.categorical_imputation = 'mode'
                    self.max_missing_percentage = 50.0
                    self.handle_outliers = False
                    self.outlier_method = 'iqr'
                    self.iqr_treatment = 'winsorize'
                    self.iqr_multiplier = 1.5
                    self.remove_constant_features = False
                    self.correlation_threshold = 0.95

            report_path = reporter.generate_report(
                task_type='timeseries',
                train_df_before=ts_data,
                train_df_after=ts_data,
                val_df_before=None,
                val_df_after=None,
                test_df_before=None,
                test_df_after=None,
                preprocessing_log=None,
                config=SimpleConfig()
            )

        click.echo(f"\n✅ Report generated successfully!")  # noqa: F541
        click.echo(f"📄 Report saved to: {report_path}")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


# ============================================================================
# FEATURE ENGINEERING COMMANDS
# ============================================================================

@cli.group()
def features():
    """Feature engineering, selection, and importance analysis"""
    pass


@features.command()
@click.option('--task', '-t', default='all',
              type=click.Choice(['classification', 'regression', 'all']),
              help='Type of task for feature engineering (default: all)')
@click.option('--seed', '-s', default=42, help='Random seed for reproducibility')
@click.option('--n-features', '-n', default=30, help='Number of features to select')
@click.option('--method', '-m', default='consensus',
              type=click.Choice(['mutual_info', 'f_score', 'rfe', 'lasso', 'random_forest', 'consensus']),
              help='Feature selection method (default: consensus)')
def run(task, seed, n_features, method):  # noqa: F811
    """Run complete feature engineering pipeline"""
    click.echo("\n" + "=" * 80)
    click.echo("🏦 GERMAN CREDIT RISK - FEATURE ENGINEERING PIPELINE")
    click.echo("=" * 80)

    click.echo(f"\n📊 Configuration:")  # noqa: F541
    click.echo(f"   ├── Task: {task}")
    click.echo(f"   ├── Random Seed: {seed}")
    click.echo(f"   ├── Feature Selection Method: {method}")
    click.echo(f"   └── Target Features: {n_features}")

    try:
        from src.core.features.run_features import (
            run_classification_features,
            run_regression_features,
            run_all_features
        )

        if task == 'all':
            results = run_all_features(random_seed=seed)
            click.echo("\n✅ All feature engineering tasks completed!")
        elif task == 'classification':
            results = run_classification_features(random_seed=seed)
            click.echo("\n✅ Classification feature engineering completed!")
        elif task == 'regression':
            results = run_regression_features(random_seed=seed)  # noqa: F841
            click.echo("\n✅ Regression feature engineering completed!")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@features.command()
@click.option('--task', '-t', default='classification',
              type=click.Choice(['classification', 'regression']),
              help='Task type for feature importance analysis')
@click.option('--top', '-k', default=20, help='Number of top features to display')
@click.option('--save/--no-save', default=True, help='Save detailed results to file')
def importance(task, top, save):
    """Analyze and display feature importance"""
    click.echo("\n" + "=" * 80)
    click.echo(f"📊 FEATURE IMPORTANCE ANALYSIS ({task.upper()})")
    click.echo("=" * 80)

    try:
        from src.core.features.feature_importance import FeatureImportanceAnalyzer
        from src.core.processing.loader import DataLoader
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        loader = DataLoader(random_seed=42)

        if task == 'classification':
            X_train, y_train = loader.load_classification_data(split='train')
            engineered_path = path_lab.data_processed / 'train_engineered.csv'
            if engineered_path.exists():
                X_train = pd.read_csv(engineered_path)
                click.echo(f"   Using engineered features: {X_train.shape[1]} columns")
            else:
                click.echo(f"   Using raw features: {X_train.shape[1]} columns")

            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            analyzer = FeatureImportanceAnalyzer(random_seed=42)
            importance_df = analyzer.analyze(X_train, y_train, task_type='classification', model=model)

        else:
            X_train, y_train = loader.load_regression_data(target_type='loan_amount', split='train')
            engineered_path = path_lab.data_processed / 'train_regression_engineered.csv'
            if engineered_path.exists():
                X_train = pd.read_csv(engineered_path)
                click.echo(f"   Using engineered features: {X_train.shape[1]} columns")
            else:
                click.echo(f"   Using raw features: {X_train.shape[1]} columns")

            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            analyzer = FeatureImportanceAnalyzer(random_seed=42)
            importance_df = analyzer.analyze(X_train, y_train, task_type='regression', model=model)

        if len(importance_df) > 0:
            click.echo(f"\n📈 Top {min(top, len(importance_df))} Features:")
            click.echo("-" * 80)
            for idx, (feature, row) in enumerate(importance_df.head(top).iterrows(), 1):
                if 'combined_importance' in row:
                    click.echo(f"   {idx:2d}. {feature:<50} {row['combined_importance']:.6f}")

            if save:
                output_path = path_lab.output / 'reports' / 'features' / f'{task}_feature_importance_detailed.csv'
                output_path.parent.mkdir(parents=True, exist_ok=True)
                importance_df.to_csv(output_path)
                click.echo(f"\n💾 Saved to: {output_path}")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@features.command()
def info():
    """Display feature engineering results"""
    click.echo("\n" + "=" * 80)
    click.echo("📊 FEATURE ENGINEERING STATUS")
    click.echo("=" * 80)

    processed_dir = path_lab.data_processed
    reports_dir = path_lab.output / 'reports' / 'features'

    click.echo("\n📁 Engineered Datasets:")
    click.echo("-" * 60)

    engineered_files = {
        'Classification': ['train_engineered.csv', 'train_reduced.csv', 'train_target.csv'],
        'Regression': ['train_regression_engineered.csv', 'train_regression_reduced.csv', 'train_regression_target.csv']
    }

    for task, files in engineered_files.items():
        click.echo(f"\n   {task}:")
        for filename in files:
            file_path = processed_dir / filename
            if file_path.exists():
                df = pd.read_csv(file_path, nrows=1)
                size = file_path.stat().st_size / 1024
                click.echo(f"      ✅ {filename:<35} ({size:.2f} KB, {df.shape[1]} features)")
            else:
                click.echo(f"      ❌ {filename:<35} (Not found)")

    if reports_dir.exists():
        importance_files = list(reports_dir.glob('*feature_importance*.csv'))
        if importance_files:
            click.echo("\n📈 Feature Importance Reports:")
            for file in importance_files:
                size = file.stat().st_size / 1024
                click.echo(f"   ├── {file.name} ({size:.2f} KB)")


# ============================================================================
# PERSONA & PREDICTION COMMANDS
# ============================================================================

@cli.group()
def persona():
    """Persona-based prediction and customer analysis"""
    pass


@persona.command()
def list():
    """List all available persona customers"""
    click.echo("\n" + "=" * 80)
    click.echo("👥 AVAILABLE PERSONA CUSTOMERS")
    click.echo("=" * 80)

    try:
        from src.core.persona.person import get_all_example_customers

        customers = get_all_example_customers()

        click.echo("\n📋 Customer Profiles:")
        click.echo("-" * 70)

        for customer in customers:
            profile = customer.get_credit_profile_summary()
            click.echo(f"\n   👤 {customer.customer_id}:")
            click.echo(f"      ├── Credit Score: {profile['credit_score']} ({profile['credit_rating']})")
            click.echo(f"      ├── Risk Category: {profile['risk_category']}")
            click.echo(f"      ├── DTI Level: {profile['dti_level']}")
            click.echo(f"      ├── Late Payments: {profile['late_payments_severity']}")
            click.echo(f"      ├── Employment: {profile['employment_stability']}")
            click.echo(f"      ├── Monthly Income: €{customer.monthly_income_eur:,}")
            click.echo(f"      └── Loan Requested: €{customer.loan_amount_requested_eur:,}")

    except ImportError:
        click.echo("\n❌ Persona module not available. Please ensure src/core/persona/person.py exists.")
    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)


@persona.command()
@click.argument('customer_id', required=False, default='all')
@click.option('--task', '-t', default='classification',
              type=click.Choice(['classification', 'regression']),
              help='Task type for prediction')
@click.option('--report', '-r', is_flag=True, help='Generate professional report')
@click.option('--output', '-o', default=None, help='Output report filename')
def predict(customer_id, task, report, output):
    """Predict for a persona customer using trained models"""
    click.echo("\n" + "=" * 80)
    click.echo(f"🔮 PERSONA PREDICTION - {task.upper()}")
    click.echo("=" * 80)

    try:
        from src.core.persona.person import get_example_customer, get_all_example_customers
        from src.core.persona.model_client import ProfessionalModelClient

        # Initialize client
        click.echo("\n🤖 Loading best model...")
        client = ProfessionalModelClient(task_type=task, auto_load_best=True)
        model_info = client.get_model_info()
        click.echo(f"   ✅ Loaded: {model_info['model_type'].upper()} model")

        if customer_id.lower() == 'all':
            # Batch prediction for all customers
            customers = get_all_example_customers()
            click.echo(f"\n📊 Processing {len(customers)} customers...")

            predictions = []
            for customer in customers:
                result = client.predict_person(customer)
                predictions.append(result)

                profile = customer.get_credit_profile_summary()

                click.echo(f"\n{'─' * 60}")
                click.echo(f"👤 {customer.customer_id}:")
                click.echo(f"   Credit Score: {profile['credit_score']} ({profile['credit_rating']})")
                click.echo(f"   Risk Category: {profile['risk_category']}")
                status = "✅ APPROVED" if result.prediction == 1 else "❌ REJECTED"
                click.echo(f"   Decision: {status}")
                click.echo(f"   Probability: {result.probability * 100:.1f}%")
                click.echo(f"   Risk Level: {result.risk_level}")

            # Generate batch summary
            results_df, summary = client.predict_batch_persons(customers, explain=False)
            click.echo(f"\n{'─' * 60}")
            click.echo(f"📊 BATCH SUMMARY:")  # noqa: F541
            click.echo(f"   Total: {summary.total_customers}")
            click.echo(f"   Approved: {summary.approved_count} ({summary.approval_rate:.1f}%)")
            click.echo(f"   Rejected: {summary.rejected_count}")
            click.echo(f"   Avg Probability: {summary.average_probability:.2%}")

            if report:
                # Generate professional report
                if output is None:
                    output = f"persona_batch_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

                report_path = path_lab.output / 'reports' / 'persona' / output
                report_path.parent.mkdir(parents=True, exist_ok=True)

                report_path = client.generate_professional_report(predictions, summary, report_path)
                click.echo(f"\n📄 Professional report saved to: {report_path}")

        else:
            # Single customer prediction
            customer = get_example_customer(customer_id)
            if customer is None:
                click.echo(f"\n❌ Customer '{customer_id}' not found. Available: CUST_001, CUST_002, CUST_003, CUST_004")
                return

            profile = customer.get_credit_profile_summary()
            click.echo(f"\n📊 Customer Profile:")  # noqa: F541
            click.echo(f"   ├── Credit Score: {profile['credit_score']} ({profile['credit_rating']})")
            click.echo(f"   ├── Risk Category: {profile['risk_category']}")
            click.echo(f"   ├── DTI Level: {profile['dti_level']}")
            click.echo(f"   ├── Late Payments: {profile['late_payments_severity']}")
            click.echo(f"   ├── Employment: {profile['employment_stability']}")
            click.echo(f"   ├── Loan Burden: {profile['loan_burden']}")
            click.echo(f"   ├── Monthly Income: €{customer.monthly_income_eur:,}")
            click.echo(f"   ├── Credit Score: {customer.internal_credit_score}")
            click.echo(f"   ├── Debt-to-Income: {customer.debt_to_income_ratio}%")
            click.echo(f"   ├── Late Payments (2Y): {customer.num_late_payments_last_2y}")
            click.echo(f"   ├── Employment Years: {customer.employment_years}")
            click.echo(f"   └── Loan Requested: €{customer.loan_amount_requested_eur:,}")

            # Get prediction
            result = client.predict_person(customer)

            click.echo(f"\n🎯 DECISION:")  # noqa: F541
            status = "✅ APPROVED" if result.prediction == 1 else "❌ REJECTED"
            click.echo(f"   {status}")
            click.echo(f"   Probability: {result.probability * 100:.1f}%")
            click.echo(f"   Risk Level: {result.risk_level}")
            click.echo(f"\n💡 RECOMMENDATION:")  # noqa: F541
            click.echo(f"   {result.recommendation}")
            click.echo(f"\n📝 EXPLANATION:")  # noqa: F541
            click.echo(f"   {result.explanation_text}")

            if report:
                # Generate professional report
                if output is None:
                    output = f"persona_{customer_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

                report_path = path_lab.output / 'reports' / 'persona' / output
                report_path.parent.mkdir(parents=True, exist_ok=True)

                report_path = client.generate_professional_report([result], None, report_path)
                click.echo(f"\n📄 Professional report saved to: {report_path}")

    except ImportError as e:
        click.echo(f"\n❌ Module import error: {e}")
        click.echo("   Please ensure all required modules are installed.")
    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@persona.command()
@click.option('--task', '-t', default='classification',
              type=click.Choice(['classification', 'regression']),
              help='Task type for prediction')
@click.option('--output', '-o', default=None, help='Output report filename')
def professional_report(task, output):
    """Generate a professional dashboard report for all personas with SHAP analysis"""
    click.echo("\n" + "=" * 80)
    click.echo("📊 GENERATING PROFESSIONAL DASHBOARD REPORT")
    click.echo("=" * 80)

    try:
        from src.core.persona.person import get_all_example_customers
        from src.core.persona.model_client import ProfessionalModelClient

        # Initialize client
        click.echo("\n🤖 Loading best model...")
        client = ProfessionalModelClient(task_type=task, auto_load_best=True)
        model_info = client.get_model_info()
        click.echo(f"   ✅ Loaded: {model_info['model_type'].upper()} model")

        # Get all customers
        customers = get_all_example_customers()

        # Get predictions with explanations
        click.echo(f"\n📊 Processing {len(customers)} customers with SHAP analysis...")
        predictions = []

        for customer in customers:
            result = client.predict_person(customer)
            predictions.append(result)

        # Generate batch summary
        results_df, summary = client.predict_batch_persons(customers, explain=False)

        # Generate professional report
        if output is None:
            output = f"professional_dashboard_{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

        report_path = path_lab.output / 'reports' / 'persona' / output
        report_path.parent.mkdir(parents=True, exist_ok=True)

        # Generate comprehensive report
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 100 + "\n")
            f.write("🏦 GERMAN CREDIT RISK SUITE - PROFESSIONAL DASHBOARD REPORT\n")
            f.write("=" * 100 + "\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Task Type: {task.upper()}\n")
            f.write(f"Model: {model_info['model_type'].upper()}\n")
            f.write(f"Model Path: {model_info.get('model_path', 'N/A')}\n")
            f.write("=" * 100 + "\n\n")

            # Executive Summary
            f.write("1. EXECUTIVE SUMMARY\n")
            f.write("-" * 60 + "\n")
            f.write(f"Total Applications Processed: {summary.total_customers}\n")
            f.write(f"Approved: {summary.approved_count} ({summary.approval_rate:.1f}%)\n")
            f.write(f"Rejected: {summary.rejected_count} ({100 - summary.approval_rate:.1f}%)\n")
            f.write(f"Average Approval Probability: {summary.average_probability:.2%}\n\n")

            f.write("Risk Distribution:\n")
            for risk_level, count in summary.risk_distribution.items():
                pct = count / summary.total_customers * 100
                f.write(f"   • {risk_level}: {count} ({pct:.1f}%)\n")

            if summary.high_risk_customers:
                f.write(f"\n⚠️ HIGH RISK CUSTOMERS: {', '.join(summary.high_risk_customers)}\n")

            f.write("\n")

            # Credit Rating Distribution
            f.write("2. CREDIT RATING DISTRIBUTION\n")
            f.write("-" * 60 + "\n")
            rating_counts = {}
            for customer in customers:
                rating = customer.get_credit_profile_summary()['credit_rating']
                rating_counts[rating] = rating_counts.get(rating, 0) + 1
            for rating, count in rating_counts.items():
                pct = count / len(customers) * 100
                f.write(f"   • {rating}: {count} ({pct:.1f}%)\n")
            f.write("\n")

            # Individual Customer Reports
            f.write("3. INDIVIDUAL CUSTOMER DETAILED REPORTS\n")
            f.write("=" * 100 + "\n")

            for i, (customer, result) in enumerate(zip(customers, predictions), 1):
                profile = customer.get_credit_profile_summary()

                f.write(f"\n{'─' * 80}\n")
                f.write(f"CUSTOMER {i}: {customer.customer_id}\n")
                f.write(f"{'─' * 80}\n\n")

                # Credit Profile Section
                f.write("📊 CREDIT PROFILE:\n")
                f.write(f"   • Credit Score: {profile['credit_score']} ({profile['credit_rating']})\n")
                f.write(f"   • Risk Category: {profile['risk_category']}\n")
                f.write(f"   • DTI Level: {profile['dti_level']}\n")
                f.write(f"   • Late Payments: {profile['late_payments_severity']}\n")
                f.write(f"   • Employment Stability: {profile['employment_stability']}\n")
                f.write(f"   • Loan Burden: {profile['loan_burden']}\n\n")

                # Financial Details
                f.write("💰 FINANCIAL DETAILS:\n")
                f.write(f"   • Monthly Income: €{customer.monthly_income_eur:,.2f}\n")
                f.write(f"   • Debt-to-Income Ratio: {customer.debt_to_income_ratio:.1f}%\n")
                f.write(f"   • Late Payments (2Y): {customer.num_late_payments_last_2y}\n")
                f.write(f"   • Existing Loan: {'Yes' if customer.has_existing_loan else 'No'}\n")
                f.write(f"   • Employment Years: {customer.employment_years}\n")
                f.write(f"   • Loan Requested: €{customer.loan_amount_requested_eur:,.2f}\n")
                f.write(f"   • Loan-to-Income Ratio: {customer.loan_to_income_ratio:.1f}x\n\n")

                # Decision Section
                f.write("🎯 DECISION:\n")
                status = "APPROVED" if result.prediction == 1 else "REJECTED"
                status_symbol = "✅" if result.prediction == 1 else "❌"
                f.write(f"   {status_symbol} {status}\n")
                f.write(f"   Probability: {result.probability * 100:.1f}%\n")
                f.write(f"   Risk Level: {result.risk_level}\n\n")

                # Recommendation Section
                f.write("💡 RECOMMENDATION:\n")
                f.write(f"   {result.recommendation}\n\n")

                # Explanation Section
                f.write("📝 EXPLANATION:\n")
                f.write(f"   {result.explanation_text}\n\n")

                # Feature Impact Analysis (based on credit profile)
                f.write("📈 KEY FACTORS IMPACTING DECISION:\n")
                if result.prediction == 1:
                    # Positive factors for approval
                    if customer.internal_credit_score >= 670:
                        f.write(f"   ✓ Strong credit score ({customer.internal_credit_score}) - Excellent\n")
                    if customer.debt_to_income_ratio < 36:
                        f.write(f"   ✓ Healthy DTI ratio ({customer.debt_to_income_ratio:.1f}%) - Good\n")
                    if customer.num_late_payments_last_2y == 0:
                        f.write(f"   ✓ No late payment history - Excellent\n")  # noqa: F541
                    if customer.employment_years >= 5:
                        f.write(f"   ✓ Stable employment ({customer.employment_years} years) - Positive\n")
                    if customer.loan_to_income_ratio <= 5:
                        f.write(f"   ✓ Manageable loan burden ({customer.loan_to_income_ratio:.1f}x income) - Good\n")
                else:
                    # Negative factors for rejection
                    if customer.internal_credit_score < 580:
                        f.write(f"   ✗ Poor credit score ({customer.internal_credit_score}) - Critical\n")
                    elif customer.internal_credit_score < 670:
                        f.write(f"   ✗ Below average credit score ({customer.internal_credit_score}) - Concerning\n")
                    if customer.debt_to_income_ratio >= 50:
                        f.write(f"   ✗ Critical DTI ratio ({customer.debt_to_income_ratio:.1f}%) - High risk\n")
                    elif customer.debt_to_income_ratio >= 36:
                        f.write(f"   ✗ Elevated DTI ratio ({customer.debt_to_income_ratio:.1f}%) - Concerning\n")
                    if customer.num_late_payments_last_2y >= 3:
                        f.write(f"   ✗ Multiple late payments ({customer.num_late_payments_last_2y}) - Severe\n")
                    if customer.employment_years < 2:
                        f.write(f"   ✗ Unstable employment ({customer.employment_years} years) - Risky\n")
                    if customer.loan_to_income_ratio > 7:
                        f.write(f"   ✗ Excessive loan burden ({customer.loan_to_income_ratio:.1f}x income) - Critical\n")
                f.write("\n")

                # Actionable Recommendations
                f.write("🔧 ACTIONABLE RECOMMENDATIONS:\n")
                if result.prediction == 0:
                    if customer.internal_credit_score < 600:
                        f.write("   • Improve credit score by paying bills on time and reducing credit utilization\n")
                    if customer.debt_to_income_ratio > 40:
                        f.write("   • Reduce existing debt before reapplying\n")
                    if customer.num_late_payments_last_2y > 0:
                        f.write("   • Establish consistent on-time payment history for 6-12 months\n")
                    if customer.employment_years < 2:
                        f.write("   • Consider applying after establishing longer employment history\n")
                    if customer.loan_amount_requested_eur > customer.monthly_income_eur * 3:
                        f.write(f"   • Consider requesting a smaller loan amount (currently {customer.loan_to_income_ratio:.1f}x income)\n")
                    f.write("   • Consider providing additional collateral or a cosigner\n")
                else:
                    f.write("   • Maintain excellent credit behavior to qualify for better rates\n")
                    f.write("   • Consider applying for higher loan amounts with improved terms\n")
                    f.write("   • Keep monitoring credit score for future opportunities\n")
                f.write("\n")

            # Model Performance Summary
            f.write("4. MODEL PERFORMANCE SUMMARY\n")
            f.write("-" * 60 + "\n")
            if client.feature_importance is not None:
                f.write("Top 10 Global Feature Importance:\n")
                for idx, row in client.feature_importance.head(10).iterrows():
                    f.write(f"   {idx + 1:2d}. {row['feature']:<45} {row['importance']:.6f}\n")
            f.write("\n")

            # Footer
            f.write("=" * 100 + "\n")
            f.write("END OF PROFESSIONAL DASHBOARD REPORT\n")
            f.write("=" * 100 + "\n")
            f.write("\n📌 DISCLAIMER:\n")
            f.write("   This report is generated by an AI/ML model for informational purposes only.\n")
            f.write("   Final credit decisions should be made by qualified professionals.\n")
            f.write("   Model predictions are probabilistic and not guarantees of future behavior.\n")

        click.echo(f"\n✅ Professional dashboard report generated successfully!")  # noqa: F541
        click.echo(f"📄 Report saved to: {report_path}")

        # Display file size
        size = report_path.stat().st_size / 1024
        click.echo(f"📊 Report size: {size:.2f} KB")

    except ImportError as e:
        click.echo(f"\n❌ Module import error: {e}")
        click.echo("   Please ensure src/core/persona/model_client.py exists.")
    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


# ============================================================================
# ML MODEL COMMANDS
# ============================================================================

@cli.group()
def models():
    """Train and manage ML models (XGBoost, LightGBM, CatBoost)"""
    pass


@models.command()
@click.option('--task', '-t', default='all',
              type=click.Choice(['classification', 'regression', 'all']),
              help='Type of task to train (default: all)')
@click.option('--seed', '-s', default=42, help='Random seed for reproducibility')
@click.option('--no-processed', is_flag=True, help='Do not use preprocessed/engineered data')
def train(task, seed, no_processed):
    """Train ML models on the dataset"""
    click.echo("\n" + "=" * 80)
    click.echo("🤖 GERMAN CREDIT RISK - ML MODEL TRAINING")
    click.echo("=" * 80)

    click.echo(f"\n📊 Configuration:")  # noqa: F541
    click.echo(f"   ├── Task: {task}")
    click.echo(f"   ├── Random Seed: {seed}")
    click.echo(f"   └── Use Processed Data: {'No' if no_processed else 'Yes'}")

    try:
        from src.core.ml_pipeline.run_ml_pipeline import run_ml_pipeline
        results = run_ml_pipeline(
            task_type=task,
            random_seed=seed,
            use_processed_data=not no_processed
        )
        click.echo("\n✅ Model training completed successfully!")

        # Display summary
        if isinstance(results, dict):
            click.echo("\n📊 Results Summary:")
            if 'classification' in results:
                click.echo(f"   Classification Best Model: {results['classification'].get('best_model', 'N/A')}")
                click.echo(f"   Classification Best Score: {results['classification'].get('best_score', 'N/A'):.4f}")
            if 'regression' in results:
                click.echo(f"   Regression Best Model: {results['regression'].get('best_model', 'N/A')}")
                click.echo(f"   Regression Best Score: {results['regression'].get('best_score', 'N/A'):.4f}")
            elif 'best_model' in results:
                click.echo(f"   Best Model: {results.get('best_model', 'N/A')}")
                click.echo(f"   Best Score: {results.get('best_score', 'N/A'):.4f}")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@models.command()
def list():  # noqa: F811
    """List all trained models"""
    click.echo("\n" + "=" * 80)
    click.echo("📋 TRAINED MODELS")
    click.echo("=" * 80)

    models_dir = path_lab.output_models
    if not models_dir.exists():
        click.echo("\n❌ No models found. Run 'models train' first.")
        return

    found = False
    for model_dir in sorted(models_dir.glob('*')):
        if model_dir.is_dir() and model_dir.name != 'preprocessing':
            found = True
            click.echo(f"\n📁 {model_dir.name}/")
            for model_file in model_dir.glob('*.joblib'):
                size = model_file.stat().st_size / 1024
                click.echo(f"   ├── {model_file.name} ({size:.2f} KB)")
            for meta_file in model_dir.glob('*_metadata.json'):
                if not meta_file.name.startswith('._'):
                    click.echo(f"   ├── {meta_file.name}")
            for csv_file in model_dir.glob('*_feature_importance.csv'):
                click.echo(f"   └── {csv_file.name}")

    if not found:
        click.echo("\n❌ No models found. Run 'models train' first.")


@models.command()
@click.argument('customer_id', required=False, default='CUST_001')
@click.option('--task', '-t', default='classification',
              type=click.Choice(['classification', 'regression']),
              help='Task type for prediction')
def predict(customer_id, task):  # noqa: F811
    """Predict for a customer using trained models"""
    click.echo("\n" + "=" * 80)
    click.echo(f"🔮 PREDICTION FOR CUSTOMER: {customer_id}")
    click.echo("=" * 80)

    try:
        from src.core.persona.person import get_example_customer

        # Get customer data
        customer = get_example_customer(customer_id)
        if customer is None:
            click.echo(f"\n❌ Customer '{customer_id}' not found. Available: CUST_001, CUST_002, CUST_003, CUST_004")
            return

        profile = customer.get_credit_profile_summary()
        click.echo(f"\n📊 Customer Profile:")  # noqa: F541
        click.echo(f"   Credit Score: {profile['credit_score']} ({profile['credit_rating']})")
        click.echo(f"   Risk Category: {profile['risk_category']}")
        click.echo(f"   DTI Level: {profile['dti_level']}")
        click.echo(f"   Late Payments: {profile['late_payments_severity']}")
        click.echo(f"   Employment: {profile['employment_stability']}")
        click.echo(f"   Loan Burden: {profile['loan_burden']}")
        click.echo(f"   Monthly Income: €{customer.monthly_income_eur:,}")
        click.echo(f"   Loan Requested: €{customer.loan_amount_requested_eur:,}")

        # Find best model
        models_dir = path_lab.output_models
        best_model_path = None
        best_score = -1

        for model_dir in models_dir.glob(f'*_{task}'):
            for model_file in model_dir.glob('*.joblib'):
                # Try to load metrics to find best model
                metrics_path = model_dir / f"{model_dir.name}_metrics.json"
                if metrics_path.exists():
                    with open(metrics_path, 'r') as f:
                        metrics = json.load(f)
                        score = metrics.get('validation_score', metrics.get('train_score', 0))
                        if score is not None and isinstance(score, (int, float)) and score > best_score:
                            best_score = score
                            best_model_path = model_file
                else:
                    best_model_path = model_file

        if best_model_path is None:
            click.echo("\n❌ No trained model found. Run 'models train' first.")
            return

        # Load and predict
        import joblib
        model = joblib.load(best_model_path)

        # Prepare features
        features = customer.to_dict()
        feature_df = pd.DataFrame([features])

        prediction = model.predict(feature_df)[0]
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(feature_df)[0]
            probability = proba[1] if len(proba) > 1 else proba[0]
        else:
            probability = None

        click.echo(f"\n🎯 DECISION:")  # noqa: F541
        status = "✅ APPROVED" if prediction == 1 else "❌ REJECTED"
        click.echo(f"   {status}")
        if probability:
            click.echo(f"   Probability: {probability*100:.1f}%")
        if prediction == 1:
            click.echo(f"\n💡 Recommendation: Loan approved based on credit profile")  # noqa: F541
        else:
            click.echo(f"\n💡 Recommendation: Loan rejected - consider improving credit score or reducing debt")  # noqa: F541

    except ImportError:
        click.echo("\n❌ Person module not available. Please ensure src/core/persona/person.py exists.")
    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


@models.command()
def report():  # noqa: F811
    """Generate comprehensive model comparison report"""
    click.echo("\n" + "=" * 80)
    click.echo("📝 GENERATING MODEL COMPARISON REPORT")
    click.echo("=" * 80)

    try:
        from src.core.ml_pipeline.model_factory import ModelFactory
        from src.core.config.config import get_classification_config

        # Create factory to generate report
        config = get_classification_config()
        factory = ModelFactory(config, random_seed=42)  # noqa: F841

        # Generate reports for both tasks
        class_report_path = path_lab.output / 'reports' / 'models' / 'model_comparison_report_classification.txt'
        reg_report_path = path_lab.output / 'reports' / 'models' / 'model_comparison_report_regression.txt'
        combined_path = path_lab.output / 'reports' / 'models' / 'model_comparison_report_combined.txt'

        click.echo("\n📄 Available Reports:")
        if class_report_path.exists():
            size = class_report_path.stat().st_size / 1024
            click.echo(f"   ├── {class_report_path.name} ({size:.2f} KB)")
        if reg_report_path.exists():
            size = reg_report_path.stat().st_size / 1024
            click.echo(f"   ├── {reg_report_path.name} ({size:.2f} KB)")
        if combined_path.exists():
            size = combined_path.stat().st_size / 1024
            click.echo(f"   └── {combined_path.name} ({size:.2f} KB)")

    except Exception as e:
        click.echo(f"\n❌ Error: {e}", err=True)
        raise


# ============================================================================
# INFO COMMANDS
# ============================================================================

@cli.group()
def info():  # noqa: F811
    """Display dataset information"""
    pass


@info.command()
def data():  # noqa: F811
    """Display information about generated datasets"""
    click.echo("\n" + "=" * 80)
    click.echo("📊 DATASET INFORMATION")
    click.echo("=" * 80)

    if not path_lab.data_raw.exists():
        click.echo("\n❌ No datasets found. Run 'generate data' first.")
        return

    csv_files = list(path_lab.data_raw.glob('*.csv'))
    if csv_files:
        click.echo(f"\n📁 Available datasets in {path_lab.data_raw}:")
        for i, file in enumerate(sorted(csv_files), 1):
            size = file.stat().st_size / 1024
            click.echo(f"   {i}. {file.name:<55} ({size:.2f} KB)")

        ml_path = path_lab.data_raw / 'german_credit_ml.csv'
        if ml_path.exists():
            df = pd.read_csv(ml_path)
            click.echo(f"\n📋 ML Dataset Details:")  # noqa: F541
            click.echo(f"   ├── Shape: {df.shape[0]} rows × {df.shape[1]} columns")
            click.echo(f"   ├── Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
            click.echo(f"   └── Missing Values: {df.isnull().sum().sum()}")
    else:
        click.echo("\n❌ No datasets found. Run 'generate data' first.")


@info.command()
def splits():
    """Display information about data splits"""
    click.echo("\n" + "=" * 80)
    click.echo("📊 DATA SPLIT INFORMATION")
    click.echo("=" * 80)

    split_files = {
        'Classification Train': 'german_credit_classification_train.csv',
        'Classification Validation': 'german_credit_classification_validation.csv',
        'Classification Test': 'german_credit_classification_test.csv',
        'Regression Train': 'german_credit_regression_loan_train.csv',
        'Regression Test': 'german_credit_regression_loan_test.csv'
    }

    found_any = False
    for name, filename in split_files.items():
        file_path = path_lab.data_raw / filename
        if file_path.exists():
            found_any = True
            df = pd.read_csv(file_path)
            click.echo(f"\n📁 {name}:")
            click.echo(f"   ├── Samples: {len(df)}")
            click.echo(f"   ├── Features: {len(df.columns) - 1}")
            if 'Credit_Approved' in df.columns:
                approved = (df['Credit_Approved'] == 1).sum()
                click.echo(f"   └── Target: {approved} approved, {len(df)-approved} rejected ({approved/len(df)*100:.1f}%)")
            elif 'Approved_Loan_Amount_EUR' in df.columns:
                target_col = 'Approved_Loan_Amount_EUR'
                click.echo(f"   └── Target: Loan Amount (€{df[target_col].min():,.0f} - €{df[target_col].max():,.0f})")

    if not found_any:
        click.echo("\n❌ No split files found. Run 'generate data' first.")


@info.command()
def preprocessing():
    """Display information about preprocessing results"""
    click.echo("\n" + "=" * 80)
    click.echo("📊 PREPROCESSING RESULTS INFORMATION")
    click.echo("=" * 80)

    processed_dir = path_lab.data_processed
    if processed_dir.exists():
        csv_files = [f for f in processed_dir.glob('*.csv')
                    if 'engineered' not in f.name and 'reduced' not in f.name and 'target' not in f.name]
        if csv_files:
            click.echo(f"\n📁 Processed datasets in {processed_dir}:")
            for i, file in enumerate(sorted(csv_files), 1):
                size = file.stat().st_size / 1024
                df = pd.read_csv(file, nrows=5)
                click.echo(f"   {i}. {file.name:<45} ({size:.2f} KB, {df.shape[1]} columns)")
        else:
            click.echo("\n❌ No processed datasets found. Run 'preprocess run' first.")
    else:
        click.echo("\n❌ No processed datasets found. Run 'preprocess run' first.")

    reports_dir = path_lab.output / 'reports' / 'preprocessing'
    if reports_dir.exists():
        report_files = list(reports_dir.glob('*.txt'))
        if report_files:
            click.echo(f"\n📄 Preprocessing reports:")  # noqa: F541
            for file in sorted(report_files):
                size = file.stat().st_size / 1024
                click.echo(f"   ├── {file.name} ({size:.2f} KB)")


@info.command()
def features():
    """Alias for 'features info'"""
    ctx = click.get_current_context()
    ctx.invoke(features.info)


@info.command()
def models():
    """Alias for 'models list'"""
    ctx = click.get_current_context()
    ctx.invoke(models.list)


@info.command()
def personas():
    """Alias for 'persona list'"""
    ctx = click.get_current_context()
    ctx.invoke(persona.list)


# ============================================================================
# VALIDATION COMMANDS
# ============================================================================

@cli.command()
def validate():
    """Validate generated datasets for quality"""
    click.echo("\n" + "=" * 80)
    click.echo("🔍 VALIDATING DATASETS")
    click.echo("=" * 80)

    ml_path = path_lab.data_raw / 'german_credit_ml.csv'
    if ml_path.exists():
        df = pd.read_csv(ml_path)
        click.echo(f"\n✅ ML Dataset: {ml_path.name}")
        click.echo(f"   ├── Shape: {df.shape}")
        click.echo(f"   ├── Missing: {df.isnull().sum().sum()} values")

        if 'Credit_Approved' in df.columns:
            approved_rate = df['Credit_Approved'].mean()
            click.echo(f"   ├── Approval Rate: {approved_rate:.1%}")
            if approved_rate < 0.2:
                click.echo(f"   ⚠️  Warning: Very low approval rate ({approved_rate:.1%})")
            elif approved_rate > 0.8:
                click.echo(f"   ⚠️  Warning: Very high approval rate ({approved_rate:.1%})")
            else:
                click.echo(f"   ✅ Approval rate is within normal range")  # noqa: F541
    else:
        click.echo(f"\n❌ ML dataset not found. Run 'generate data' first.")  # noqa: F541


# ============================================================================
# REPORT COMMANDS
# ============================================================================

@cli.command()
@click.option('--output', '-o', default=None, help='Output filename')
def report(output):  # noqa: F811
    """Generate a debug report"""
    click.echo("\n" + "=" * 80)
    click.echo("📝 GENERATING DEBUG REPORT")
    click.echo("=" * 80)

    ml_path = path_lab.data_raw / 'german_credit_ml.csv'
    if not ml_path.exists():
        click.echo("❌ No dataset found. Run 'generate data' first.")
        return

    reports_dir = path_lab.output / 'reports'
    reports_dir.mkdir(parents=True, exist_ok=True)

    if output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output = f'debug_report_{timestamp}.txt'

    report_path = reports_dir / output

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 100 + "\n")
        f.write("GERMAN CREDIT RISK SUITE - DEBUG REPORT\n")
        f.write("=" * 100 + "\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Project Root: {path_lab.base_dir}\n")
        f.write("=" * 100 + "\n\n")

        df = pd.read_csv(ml_path)
        f.write("1. ML DATASET SUMMARY\n")
        f.write("-" * 100 + "\n")
        f.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns\n")
        f.write(f"Missing Values: {df.isnull().sum().sum()}\n")
        f.write(f"Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB\n\n")

        f.write("2. COLUMN INFORMATION\n")
        f.write("-" * 100 + "\n")
        for col in df.columns:
            dtype = df[col].dtype
            nunique = df[col].nunique()
            nulls = df[col].isnull().sum()
            f.write(f"{col:<35} | {str(dtype):<15} | unique: {nunique:<6} | nulls: {nulls}\n")

    click.echo(f"\n✅ Debug report saved to: {report_path}")
    click.echo(f"\n📄 Report size: {report_path.stat().st_size / 1024:.2f} KB")


# ============================================================================
# CLEAN COMMANDS
# ============================================================================

@cli.command()
@click.option('--splits', is_flag=True, help='Remove only split files')
@click.option('--reports', is_flag=True, help='Remove only report files')
@click.option('--processed', is_flag=True, help='Remove processed data files')
@click.option('--features', 'clean_features', is_flag=True, help='Remove feature engineering artifacts')
@click.option('--models', 'clean_models', is_flag=True, help='Remove trained models')
@click.option('--persona-reports', is_flag=True, help='Remove persona prediction reports')
@click.option('--all', 'clean_all', is_flag=True, help='Remove all generated files')
def clean(splits, reports, processed, clean_features, clean_models, persona_reports, clean_all):
    """Clean generated files"""
    click.echo("\n" + "=" * 80)
    click.echo("🧹 CLEANING GENERATED FILES")
    click.echo("=" * 80)

    files_removed = []

    if clean_all or splits:
        for file in path_lab.data_raw.glob('*classification*.csv'):
            file.unlink()
            files_removed.append(f"data/raw/{file.name}")
        for file in path_lab.data_raw.glob('*regression*.csv'):
            file.unlink()
            files_removed.append(f"data/raw/{file.name}")

    if clean_all:
        for file in path_lab.data_raw.glob('german_credit*.csv'):
            if 'classification' not in file.name and 'regression' not in file.name:
                file.unlink()
                files_removed.append(f"data/raw/{file.name}")

    if clean_all or processed:
        if path_lab.data_processed.exists():
            for file in path_lab.data_processed.glob('*.csv'):
                if 'engineered' not in file.name and 'reduced' not in file.name and 'target' not in file.name:
                    file.unlink()
                    files_removed.append(f"data/processed/{file.name}")

    if clean_all or clean_features:
        for pattern in ['*engineered*.csv', '*reduced*.csv', '*target*.csv']:
            for file in path_lab.data_processed.glob(pattern):
                file.unlink()
                files_removed.append(f"data/processed/{file.name}")

        features_reports_dir = path_lab.output / 'reports' / 'features'
        if features_reports_dir.exists():
            for file in features_reports_dir.glob('*'):
                file.unlink()
                files_removed.append(f"output/reports/features/{file.name}")

    if clean_all or clean_models:
        models_dir = path_lab.output_models
        if models_dir.exists():
            for model_dir in models_dir.glob('*'):
                if model_dir.is_dir() and model_dir.name != 'preprocessing':
                    for file in model_dir.glob('*'):
                        file.unlink()
                    try:
                        model_dir.rmdir()
                    except OSError:
                        pass
                    files_removed.append(f"output/models/{model_dir.name}/")

    if clean_all or persona_reports:
        persona_reports_dir = path_lab.output / 'reports' / 'persona'
        if persona_reports_dir.exists():
            for file in persona_reports_dir.glob('*.txt'):
                file.unlink()
                files_removed.append(f"output/reports/persona/{file.name}")

    if clean_all or reports:
        reports_dir = path_lab.output / 'reports'
        if reports_dir.exists():
            for file in reports_dir.glob('*.txt'):
                if file.parent.name != 'persona':  # Don't double count persona reports
                    file.unlink()
                    files_removed.append(f"output/reports/{file.name}")
            for file in reports_dir.glob('*.html'):
                file.unlink()
                files_removed.append(f"output/reports/{file.name}")

        preprocess_reports = path_lab.output / 'reports' / 'preprocessing'
        if preprocess_reports.exists():
            for file in preprocess_reports.glob('*.txt'):
                file.unlink()
                files_removed.append(f"output/reports/preprocessing/{file.name}")

        artifacts_dir = path_lab.output_models / 'preprocessing'
        if artifacts_dir.exists():
            for file in artifacts_dir.glob('*.pkl'):
                file.unlink()
                files_removed.append(f"output/models/preprocessing/{file.name}")

    if files_removed:
        click.echo(f"\n✅ Removed {len(files_removed)} files:")
        for file in files_removed[:10]:
            click.echo(f"   ├── {file}")
        if len(files_removed) > 10:
            click.echo(f"   └── ... and {len(files_removed) - 10} more files")
    else:
        click.echo("\n✅ No files to clean")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point"""
    return cli()


if __name__ == "__main__":
    main()