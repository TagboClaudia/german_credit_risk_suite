# src/core/run.py
"""
Professional Run Process for German Credit Risk Suite
Integrates EDA, Preprocessing, and ML Pipeline for all task types
"""

import pandas as pd
import numpy as np  # noqa: F401
import sys
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import json
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.core.utils.paths import path_lab  # noqa: E402
from src.core.processing.loader import DataLoader
from src.core.processing.eda import CreditDataEDA
from src.core.preprocessing.run_preprocessing import run_preprocessing_pipeline
from src.core.ml_pipeline.run_ml_pipeline import run_ml_pipeline


def setup_run_logger(run_name: str) -> logging.Logger:
    """Setup logger for the entire run process"""
    logger = logging.getLogger(f"german_credit_run_{run_name}")
    logger.setLevel(logging.INFO)

    # Create run logs directory
    run_logs_dir = path_lab.output / 'logs' / 'runs'
    run_logs_dir.mkdir(parents=True, exist_ok=True)

    # File handler
    log_file = run_logs_dir / f"{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Formatter
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


class GermanCreditRun:
    """
    Main orchestrator for German Credit Risk Suite
    Manages EDA, Preprocessing, and ML Pipeline execution
    """

    def __init__(self,
                 task_type: str = 'classification',
                 run_eda: bool = True,
                 run_preprocessing: bool = True,
                 run_ml: bool = True,
                 force_generate_data: bool = False,
                 n_samples: int = 1000,
                 random_seed: int = 42):
        """
        Initialize the run orchestrator

        Parameters:
        -----------
        task_type : str
            Type of task: 'classification', 'regression', or 'timeseries'
        run_eda : bool
            Whether to run EDA
        run_preprocessing : bool
            Whether to run preprocessing
        run_ml : bool
            Whether to run ML pipeline
        force_generate_data : bool
            Force data generation even if exists
        n_samples : int
            Number of samples for data generation
        random_seed : int
            Random seed for reproducibility
        """
        self.task_type = task_type
        self.run_eda = run_eda
        self.run_preprocessing = run_preprocessing
        self.run_ml = run_ml
        self.force_generate_data = force_generate_data
        self.n_samples = n_samples
        self.random_seed = random_seed

        self.run_name = f"{task_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.logger = setup_run_logger(self.run_name)

        self.loader = DataLoader(random_seed=random_seed)
        self.eda = CreditDataEDA(random_seed=random_seed, show_plots=False)

        self.data = {}
        self.preprocessing_results = {}
        self.ml_results = {}

    def run(self) -> Dict[str, Any]:
        """
        Execute the complete pipeline based on configuration
        """
        self.logger.info("=" * 80)
        self.logger.info("🏦 GERMAN CREDIT RISK SUITE")
        self.logger.info(f"Run: {self.run_name}")
        self.logger.info(f"Task Type: {self.task_type.upper()}")
        self.logger.info(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self.logger.info("=" * 80)

        # Step 1: Load Data
        self._load_data()

        # Step 2: Run EDA
        if self.run_eda:
            self._run_eda()

        # Step 3: Run Preprocessing
        if self.run_preprocessing:
            self._run_preprocessing()

        # Step 4: Run ML Pipeline
        if self.run_ml:
            self._run_ml_pipeline()

        # Step 5: Generate Final Report
        self._generate_final_report()

        self.logger.info("\n" + "=" * 80)
        self.logger.info("✅ RUN COMPLETED SUCCESSFULLY!")
        self.logger.info(f"Results saved to: {path_lab.output}")
        self.logger.info("=" * 80)

        return {
            'run_name': self.run_name,
            'task_type': self.task_type,
            'data': self.data,
            'preprocessing_results': self.preprocessing_results,
            'ml_results': self.ml_results
        }

    def _load_data(self):
        """Load data based on task type"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("📂 STEP 1: LOADING DATA")
        self.logger.info("=" * 80)

        if self.task_type == 'classification':
            # Load classification data
            X_train, y_train = self.loader.load_classification_data(
                n_samples=self.n_samples,
                force_generate=self.force_generate_data,
                split='train'
            )
            X_val, y_val = self.loader.load_classification_data(
                n_samples=self.n_samples,
                force_generate=self.force_generate_data,
                split='validation'
            )
            X_test, y_test = self.loader.load_classification_data(
                n_samples=self.n_samples,
                force_generate=self.force_generate_data,
                split='test'
            )

            # Create dataframes with target
            self.data['train'] = X_train.copy()
            self.data['train']['Credit_Approved'] = y_train

            self.data['validation'] = X_val.copy()
            self.data['validation']['Credit_Approved'] = y_val

            self.data['test'] = X_test.copy()
            self.data['test']['Credit_Approved'] = y_test

            self.logger.info(f"📊 Classification Data Loaded:")  # noqa: F541
            self.logger.info(f"   Train: {self.data['train'].shape}")
            self.logger.info(f"   Validation: {self.data['validation'].shape}")
            self.logger.info(f"   Test: {self.data['test'].shape}")

        elif self.task_type == 'regression':
            # Load regression data
            X_train, y_train = self.loader.load_regression_data(
                target_type='loan_amount',
                n_samples=self.n_samples,
                force_generate=self.force_generate_data,
                split='train'
            )
            X_test, y_test = self.loader.load_regression_data(
                target_type='loan_amount',
                n_samples=self.n_samples,
                force_generate=self.force_generate_data,
                split='test'
            )

            self.data['train'] = X_train.copy()
            self.data['train']['Approved_Loan_Amount_EUR'] = y_train

            self.data['test'] = X_test.copy()
            self.data['test']['Approved_Loan_Amount_EUR'] = y_test

            self.logger.info(f"📊 Regression Data Loaded:")  # noqa: F541
            self.logger.info(f"   Train: {self.data['train'].shape}")
            self.logger.info(f"   Test: {self.data['test'].shape}")

        elif self.task_type == 'timeseries':
            # Load time series data
            ts_data = self.loader.load_timeseries_data(
                n_samples=self.n_samples,
                force_generate=self.force_generate_data
            )
            self.data['timeseries'] = ts_data
            self.logger.info(f"📊 Time Series Data Loaded:")  # noqa: F541
            self.logger.info(f"   Shape: {self.data['timeseries'].shape}")

        else:
            raise ValueError(f"Unknown task type: {self.task_type}")

    def _run_eda(self):
        """Run Exploratory Data Analysis"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("📊 STEP 2: EXPLORATORY DATA ANALYSIS")
        self.logger.info("=" * 80)

        if self.task_type == 'classification':
            self.eda.analyze_classification(n_samples=self.n_samples, force_generate=self.force_generate_data)
        elif self.task_type == 'regression':
            self.eda.analyze_regression(target_type='loan_amount', n_samples=self.n_samples, force_generate=self.force_generate_data)
        elif self.task_type == 'timeseries':
            self.eda.analyze_timeseries(n_samples=self.n_samples, force_generate=self.force_generate_data, target_col='Credit_Approved')

        self.logger.info("✅ EDA Complete")

    def _run_preprocessing(self):
        """Run preprocessing pipeline"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("🔄 STEP 3: PREPROCESSING PIPELINE")
        self.logger.info("=" * 80)

        try:
            if self.task_type == 'classification':
                train_df = self.data['train']
                val_df = self.data.get('validation')
                test_df = self.data.get('test')

                self.preprocessing_results = run_preprocessing_pipeline(
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    task_type='classification',
                    target_col='Credit_Approved',
                    random_seed=self.random_seed
                )

                # Update processed data
                self.data['train_processed'] = self.preprocessing_results['train']
                if val_df is not None:
                    self.data['validation_processed'] = self.preprocessing_results['validation']
                self.data['test_processed'] = self.preprocessing_results['test']

            elif self.task_type == 'regression':
                train_df = self.data['train']
                test_df = self.data['test']

                self.preprocessing_results = run_preprocessing_pipeline(
                    train_df=train_df,
                    val_df=None,
                    test_df=test_df,
                    task_type='regression',
                    target_col='Approved_Loan_Amount_EUR',
                    random_seed=self.random_seed
                )

                self.data['train_processed'] = self.preprocessing_results['train']
                self.data['test_processed'] = self.preprocessing_results['test']

            elif self.task_type == 'timeseries':
                self.logger.info("Time series preprocessing uses raw data directly")
                self.data['processed'] = self.data['timeseries']

            self.logger.info("✅ Preprocessing Complete")

        except Exception as e:
            self.logger.error(f"Preprocessing failed: {e}")
            if self.run_ml:
                self.logger.info("Continuing with raw data for ML pipeline...")
                self.data['train_processed'] = self.data['train']
                if 'validation' in self.data:
                    self.data['validation_processed'] = self.data['validation']
                self.data['test_processed'] = self.data['test']

    def _run_ml_pipeline(self):
        """Run Machine Learning pipeline"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("🤖 STEP 4: MACHINE LEARNING PIPELINE")
        self.logger.info("=" * 80)

        try:
            if self.task_type == 'classification':
                # Get processed or raw data
                train_df = self.data.get('train_processed', self.data['train'])
                val_df = self.data.get('validation_processed', self.data.get('validation'))
                test_df = self.data.get('test_processed', self.data['test'])

                self.ml_results = run_ml_pipeline(
                    train_df=train_df,
                    val_df=val_df,
                    test_df=test_df,
                    task_type='classification',
                    target_col='Credit_Approved',
                    random_seed=self.random_seed
                )

            elif self.task_type == 'regression':
                train_df = self.data.get('train_processed', self.data['train'])
                test_df = self.data.get('test_processed', self.data['test'])

                self.ml_results = run_ml_pipeline(
                    train_df=train_df,
                    val_df=None,
                    test_df=test_df,
                    task_type='regression',
                    target_col='Approved_Loan_Amount_EUR',
                    random_seed=self.random_seed
                )

            elif self.task_type == 'timeseries':
                self.logger.info("Time series ML pipeline coming soon...")
                self.ml_results = {'status': 'Not implemented for time series yet'}

            self.logger.info("✅ ML Pipeline Complete")

        except Exception as e:
            self.logger.error(f"ML Pipeline failed: {e}")
            self.ml_results = {'error': str(e)}

    def _generate_final_report(self):
        """Generate final summary report"""
        self.logger.info("\n" + "=" * 80)
        self.logger.info("📝 STEP 5: GENERATING FINAL REPORT")
        self.logger.info("=" * 80)

        report = {
            'run_name': self.run_name,
            'task_type': self.task_type,
            'timestamp': datetime.now().isoformat(),
            'random_seed': self.random_seed,
            'n_samples': self.n_samples,
            'data_shapes': {
                'train': self.data.get('train', pd.DataFrame()).shape,
                'validation': self.data.get('validation', pd.DataFrame()).shape if 'validation' in self.data else None,
                'test': self.data.get('test', pd.DataFrame()).shape if 'test' in self.data else None
            },
            'preprocessing_completed': bool(self.preprocessing_results),
            'ml_completed': bool(self.ml_results),
            'output_directories': {
                'data_processed': str(path_lab.data_processed),
                'reports': str(path_lab.output / 'reports'),
                'figures': str(path_lab.output_figures),
                'models': str(path_lab.output_models),
                'logs': str(path_lab.output / 'logs')
            }
        }

        # Add ML results summary if available
        if self.ml_results and 'best_model' in self.ml_results:
            report['best_model'] = self.ml_results['best_model']
            report['best_score'] = self.ml_results.get('best_score', 'N/A')

        # Save final report
        reports_dir = path_lab.output / 'reports' / 'runs'
        reports_dir.mkdir(parents=True, exist_ok=True)

        report_path = reports_dir / f"{self.run_name}_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        self.logger.info(f"Final report saved to: {report_path}")

        # Print summary
        self.logger.info("\n" + "=" * 80)
        self.logger.info("📊 RUN SUMMARY")
        self.logger.info("=" * 80)
        self.logger.info(f"Run Name: {self.run_name}")
        self.logger.info(f"Task Type: {self.task_type.upper()}")
        self.logger.info(f"Data Shapes: {report['data_shapes']}")
        if self.ml_results and 'best_model' in self.ml_results:
            self.logger.info(f"Best Model: {self.ml_results['best_model']}")
            self.logger.info(f"Best Score: {self.ml_results.get('best_score', 'N/A')}")
        self.logger.info("=" * 80)


def main():
    """Main entry point for the run process"""
    parser = argparse.ArgumentParser(description='German Credit Risk Suite - Complete Pipeline')
    parser.add_argument('--task', type=str, default='classification',
                       choices=['classification', 'regression', 'timeseries'],
                       help='Type of ML task to run')
    parser.add_argument('--skip-eda', action='store_true',
                       help='Skip Exploratory Data Analysis')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip preprocessing pipeline')
    parser.add_argument('--skip-ml', action='store_true',
                       help='Skip ML pipeline')
    parser.add_argument('--force-generate', action='store_true',
                       help='Force data generation even if exists')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Number of samples for data generation')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')

    args = parser.parse_args()

    # Create run orchestrator
    runner = GermanCreditRun(
        task_type=args.task,
        run_eda=not args.skip_eda,
        run_preprocessing=not args.skip_preprocessing,
        run_ml=not args.skip_ml,
        force_generate_data=args.force_generate,
        n_samples=args.samples,
        random_seed=args.seed
    )

    # Execute run
    results = runner.run()

    return results


if __name__ == "__main__":
    results = main()