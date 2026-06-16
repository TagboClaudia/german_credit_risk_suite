# src/core/preprocessing/utils.py
"""
Utility functions for preprocessing pipeline
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from typing import Dict, Any, List
import joblib
import os

# Set matplotlib backend before any imports that might use it
os.environ['MPLBACKEND'] = 'Agg'

import sys
sys.path.append(str(Path(__file__).parent.parent.parent.parent))

from src.core.utils.paths import path_lab


def setup_logger(name: str, dataset_name: str) -> logging.Logger:
    """Setup logger for preprocessing pipeline"""
    logger = logging.getLogger(f"{name}_{dataset_name}")
    logger.setLevel(logging.INFO)

    # Remove existing handlers to avoid duplicates
    if logger.handlers:
        logger.handlers.clear()

    # Create logs directory
    logs_dir = path_lab.output / 'logs' / 'preprocessing'
    logs_dir.mkdir(parents=True, exist_ok=True)

    # File handler
    log_file = logs_dir / f"{dataset_name}_preprocessing.log"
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


def detect_data_types(df: pd.DataFrame, config: Any = None) -> Dict[str, List[str]]:
    """Detect numeric and categorical columns"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Also treat low cardinality integers as categorical
    for col in df.select_dtypes(include=['int64', 'int32']).columns:
        if col in numeric_cols and df[col].nunique() <= 10:
            numeric_cols.remove(col)
            categorical_cols.append(col)

    # Exclude columns specified in config
    if config and hasattr(config, 'get_drop_columns'):
        exclude_cols = config.get_drop_columns()
        numeric_cols = [c for c in numeric_cols if c not in exclude_cols]
        categorical_cols = [c for c in categorical_cols if c not in exclude_cols]

    # Exclude target column
    if config and hasattr(config, 'get_target_column'):
        target_col = config.get_target_column()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        if target_col in categorical_cols:
            categorical_cols.remove(target_col)

    return {'numeric': numeric_cols, 'categorical': categorical_cols}


def save_dataframe(df: pd.DataFrame, path: Path, filename: str):
    """Save dataframe to CSV"""
    filepath = path / filename
    df.to_csv(filepath, index=False)
    return filepath


def get_column_stats(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """Get statistics for a column"""
    stats = {
        'dtype': str(df[column].dtype),
        'null_count': int(df[column].isnull().sum()),
        'null_percentage': float((df[column].isnull().sum() / len(df)) * 100),
        'unique_count': int(df[column].nunique()),
        'unique_percentage': float((df[column].nunique() / len(df)) * 100)
    }

    if pd.api.types.is_numeric_dtype(df[column]) and df[column].notna().any():
        stats.update({
            'min': float(df[column].min()),
            'max': float(df[column].max()),
            'mean': float(df[column].mean()),
            'std': float(df[column].std()),
            'skewness': float(df[column].skew())
        })

    return stats


def create_directories():
    """Create all necessary directories for preprocessing outputs"""
    directories = [
        path_lab.output / 'reports' / 'data_quality',
        path_lab.output / 'reports' / 'missing_values',
        path_lab.output / 'reports' / 'outliers',
        path_lab.output / 'reports' / 'features',
        path_lab.output / 'reports' / 'preprocessing_summary',
        path_lab.data_processed,
        path_lab.output_models / 'preprocessing',
        path_lab.output / 'logs' / 'preprocessing',
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    return directories


def save_artifact(obj: Any, filename: str):
    """Save artifact using joblib"""
    artifact_path = path_lab.output_models / 'preprocessing' / filename
    joblib.dump(obj, artifact_path)
    return artifact_path


def load_artifact(filename: str):
    """Load artifact using joblib"""
    artifact_path = path_lab.output_models / 'preprocessing' / filename
    if artifact_path.exists():
        return joblib.load(artifact_path)
    return None


# Create directories on module import
create_directories()