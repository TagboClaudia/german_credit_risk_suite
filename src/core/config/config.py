# src/core/config/config.py
"""
Complete Configuration for ML Pipeline with XGBoost, LightGBM, CatBoost
Includes target-specific configurations for different ML tasks
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Literal, Tuple, Any, Union



# ============================================================================
# TARGET CONFIGURATIONS
# ============================================================================

@dataclass
class ClassificationTargetConfig:
    """Configuration for classification targets"""

    # Target column name
    name: str = 'Credit_Approved'

    # Positive class (for binary classification)
    positive_class: int = 1

    # Whether this is binary or multi-class
    problem_type: Literal['binary', 'multiclass'] = 'binary'

    # For multi-class, specify number of classes (auto-detected if None)
    num_classes: Optional[int] = None

    # Class weights (auto = 'balanced')
    class_weight: Optional[Literal['balanced', 'balanced_subsample']] = 'balanced'

    # Threshold for probability to class (for binary)
    decision_threshold: float = 0.5

    # Whether to apply SMOTE for imbalance
    use_smote: bool = True

    # SMOTE parameters
    smote_k_neighbors: int = 5
    smote_sampling_strategy: Literal['auto', 'minority', 'not_minority', 'not_majority'] = 'auto'


@dataclass
class RegressionTargetConfig:
    """Configuration for regression targets"""

    # Target column name
    name: str = 'Approved_Loan_Amount_EUR'

    # Whether to apply log transformation to target
    log_transform_target: bool = True

    # Whether to clip extreme values
    clip_outliers: bool = True
    clip_quantiles: Tuple[float, float] = (0.01, 0.99)

    # Prediction bounds (for inverse transform)
    min_prediction: Optional[float] = None
    max_prediction: Optional[float] = None


@dataclass
class TimeSeriesTargetConfig:
    """Configuration for time series targets"""

    # Target column name
    name: str = 'Credit_Approved'

    # Date column
    date_column: str = 'Application_Date'

    # Forecast horizon
    forecast_horizon: int = 30  # days

    # Lag features to create
    n_lags: int = 7

    # Rolling window features
    rolling_windows: List[int] = field(default_factory=lambda: [7, 14, 30])

    # Whether to include seasonal features
    include_seasonal: bool = True

    # Whether to include trend features
    include_trend: bool = True


# ============================================================================
# TASK-SPECIFIC CONFIGURATIONS
# ============================================================================

@dataclass
class ClassificationTaskConfig:
    """Complete configuration for classification task"""

    # Target configuration
    target: ClassificationTargetConfig = field(default_factory=ClassificationTargetConfig)

    # Features to use (None = use all except target and drop columns)
    features: Optional[List[str]] = None

    # Columns to drop
    drop_columns: List[str] = field(default_factory=lambda: [
        'Customer_ID', 'Application_Date', 'Data_Split', 'Risk_Category',
        'Risk_Score_Numeric', 'Approved_Loan_Amount_EUR', 'Final_Interest_Rate_pct',
        'Predicted_Score_Change', 'Loan_Advisor_ID'
    ])

    # Categorical features (auto-detected if None)
    categorical_features: Optional[List[str]] = None

    # Numerical features (auto-detected if None)
    numeric_features: Optional[List[str]] = None

    # Model-specific parameters for classification
    xgboost_params: Dict[str, Any] = field(default_factory=lambda: {
        'objective': 'binary:logistic',
        'eval_metric': ['logloss', 'auc', 'error'],
        'booster': 'gbtree',
        'tree_method': 'auto'
    })

    lightgbm_params: Dict[str, Any] = field(default_factory=lambda: {
        'objective': 'binary',
        'metric': ['binary_logloss', 'auc'],
        'boosting_type': 'gbdt'
    })

    catboost_params: Dict[str, Any] = field(default_factory=lambda: {
        'loss_function': 'Logloss',
        'eval_metric': 'AUC',
        'boosting_type': 'Ordered'
    })

    # Evaluation metrics for classification
    evaluation_metrics: List[str] = field(default_factory=lambda: [
        'accuracy', 'precision', 'recall', 'f1', 'roc_auc',
        'average_precision', 'log_loss', 'brier_score'
    ])


@dataclass
class RegressionTaskConfig:
    """Complete configuration for regression task"""

    # Target configuration
    target: RegressionTargetConfig = field(default_factory=RegressionTargetConfig)

    # Features to use (None = use all except target and drop columns)
    features: Optional[List[str]] = None

    # Columns to drop
    drop_columns: List[str] = field(default_factory=lambda: [
        'Customer_ID', 'Application_Date', 'Data_Split', 'Risk_Category',
        'Risk_Score_Numeric', 'Credit_Approved', 'Final_Interest_Rate_pct',
        'Predicted_Score_Change', 'Loan_Advisor_ID'
    ])

    # Categorical features (auto-detected if None)
    categorical_features: Optional[List[str]] = None

    # Numerical features (auto-detected if None)
    numeric_features: Optional[List[str]] = None

    # Model-specific parameters for regression
    xgboost_params: Dict[str, Any] = field(default_factory=lambda: {
        'objective': 'reg:squarederror',
        'eval_metric': ['rmse', 'mae'],
        'booster': 'gbtree'
    })

    lightgbm_params: Dict[str, Any] = field(default_factory=lambda: {
        'objective': 'regression',
        'metric': ['rmse', 'mae'],
        'boosting_type': 'gbdt'
    })

    catboost_params: Dict[str, Any] = field(default_factory=lambda: {
        'loss_function': 'RMSE',
        'eval_metric': 'RMSE'
    })

    # Evaluation metrics for regression
    evaluation_metrics: List[str] = field(default_factory=lambda: [
        'r2', 'rmse', 'mae', 'mape', 'smape', 'mse', 'msle'
    ])


@dataclass
class TimeSeriesTaskConfig:
    """Complete configuration for time series task"""

    # Target configuration
    target: TimeSeriesTargetConfig = field(default_factory=TimeSeriesTargetConfig)

    # Features to use
    features: Optional[List[str]] = None

    # Columns to drop
    drop_columns: List[str] = field(default_factory=lambda: [
        'Customer_ID', 'Data_Split', 'Risk_Category', 'Risk_Score_Numeric'
    ])

    # Time series specific parameters
    train_test_split_date: Optional[str] = None  # e.g., '2025-01-01'
    train_ratio: float = 0.7  # If no specific date

    # Model for time series (can be standard models with time features)
    use_standard_ml: bool = True  # Use XGBoost/LGBM/CatBoost with time features
    use_arima: bool = False
    use_prophet: bool = False
    use_lstm: bool = False

    # Evaluation metrics for time series
    evaluation_metrics: List[str] = field(default_factory=lambda: [
        'mae', 'rmse', 'mape', 'smape', 'r2'
    ])


# ============================================================================
# PREPROCESSING CONFIGURATION
# ============================================================================

@dataclass
class PreprocessingConfig:
    """Complete preprocessing configuration"""

    # ========== Missing Value Handling ==========
    handle_missing: bool = True
    numerical_imputation: Literal['mean', 'median', 'mode', 'constant', 'knn'] = 'median'
    categorical_imputation: Literal['mode', 'constant', 'most_frequent'] = 'mode'
    imputation_constant_value: float = 0
    categorical_constant_value: str = 'Unknown'
    max_missing_percentage: float = 50.0  # Drop columns with >50% missing

    # ========== Scaling ==========
    scale_features: bool = True
    scaler_type: Literal['standard', 'minmax', 'robust', 'maxabs', 'quantile', 'power'] = 'standard'

    # ========== Encoding ==========
    encoding_method: Literal['onehot', 'label', 'target', 'binary', 'frequency'] = 'label'
    onehot_max_categories: int = 20
    onehot_handle_unknown: Literal['error', 'ignore'] = 'ignore'
    target_encode_smoothing: float = 10.0

    # ========== Outlier Handling ==========
    handle_outliers: bool = True
    outlier_method: Literal['iqr', 'zscore', 'isolation_forest'] = 'iqr'
    iqr_multiplier: float = 1.5
    iqr_treatment: Literal['remove', 'cap', 'winsorize'] = 'winsorize'
    zscore_threshold: float = 3.0

    # ========== Feature Engineering ==========
    create_polynomial_features: bool = False
    polynomial_degree: int = 2
    create_interaction_features: bool = False

    # ========== Feature Selection ==========
    feature_selection_method: Optional[Literal['variance', 'correlation', 'mutual_info']] = None
    variance_threshold: float = 0.01
    correlation_threshold: float = 0.95

    # ========== Class Imbalance (for classification) ==========
    imbalance_handling: Literal['none', 'smote', 'adasyn', 'class_weight'] = 'class_weight'
    smote_k_neighbors: int = 5


# ============================================================================
# MODEL CONFIGURATIONS (WITH TASK-SPECIFIC SETTINGS)
# ============================================================================

@dataclass
class XGBoostConfig:
    """XGBoost configuration with task-specific defaults"""

    # Core parameters
    n_estimators: int = 300
    max_depth: int = 6
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    colsample_bylevel: float = 1.0
    colsample_bynode: float = 1.0

    # Regularization
    min_child_weight: int = 3
    gamma: float = 0.1
    reg_alpha: float = 0.1  # L1
    reg_lambda: float = 1.0  # L2
    max_delta_step: float = 0

    # Booster type
    booster: Literal['gbtree', 'gblinear', 'dart'] = 'gbtree'
    tree_method: Literal['auto', 'exact', 'approx', 'hist', 'gpu_hist'] = 'auto'
    grow_policy: Literal['depthwise', 'lossguide'] = 'depthwise'
    max_leaves: int = 0
    max_bin: int = 256

    # DART specific
    sample_type: Literal['uniform', 'weighted'] = 'uniform'
    normalize_type: Literal['tree', 'forest'] = 'tree'
    rate_drop: float = 0.0
    one_drop: bool = False
    skip_drop: float = 0.0

    # Learning parameters
    early_stopping_rounds: int = 50
    random_state: int = 42
    n_jobs: int = -1
    verbosity: int = 0

    # Task-specific (will be overridden by task config)
    objective: Optional[str] = None
    eval_metric: Optional[Union[str, List[str]]] = None
    scale_pos_weight: Optional[float] = None  # For classification imbalance

    def get_params(self, task_type: str = 'classification') -> Dict[str, Any]:
        """Get parameters with task-specific overrides"""
        params = {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'colsample_bylevel': self.colsample_bylevel,
            'colsample_bynode': self.colsample_bynode,
            'min_child_weight': self.min_child_weight,
            'gamma': self.gamma,
            'reg_alpha': self.reg_alpha,
            'reg_lambda': self.reg_lambda,
            'max_delta_step': self.max_delta_step,
            'booster': self.booster,
            'tree_method': self.tree_method,
            'grow_policy': self.grow_policy,
            'max_leaves': self.max_leaves,
            'max_bin': self.max_bin,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'verbosity': self.verbosity,
        }

        # Add task-specific parameters
        if task_type == 'classification':
            params['objective'] = self.objective or 'binary:logistic'
            params['eval_metric'] = self.eval_metric or ['logloss', 'auc']
            if self.scale_pos_weight is not None:
                params['scale_pos_weight'] = self.scale_pos_weight
        else:  # regression
            params['objective'] = self.objective or 'reg:squarederror'
            params['eval_metric'] = self.eval_metric or 'rmse'

        return params


@dataclass
class LightGBMConfig:
    """LightGBM configuration with task-specific defaults"""

    # Core parameters
    n_estimators: int = 300
    max_depth: int = 7
    learning_rate: float = 0.05
    num_leaves: int = 31
    subsample: float = 0.8
    colsample_bytree: float = 0.8
    subsample_freq: int = 1

    # Regularization
    min_child_samples: int = 20
    min_child_weight: float = 1e-3
    min_split_gain: float = 0.0
    reg_alpha: float = 0.1  # L1
    reg_lambda: float = 1.0  # L2

    # Boosting type
    boosting_type: Literal['gbdt', 'dart', 'goss', 'rf'] = 'gbdt'
    tree_learner: Literal['serial', 'feature', 'data', 'voting'] = 'serial'

    # DART specific
    drop_rate: float = 0.1
    max_drop: int = 50
    skip_drop: float = 0.5

    # GOSS specific
    top_rate: float = 0.2
    other_rate: float = 0.1

    # Categorical features
    max_cat_threshold: int = 32
    cat_smooth: float = 10.0
    cat_l2: float = 10.0

    # Learning parameters
    early_stopping_rounds: int = 50
    random_state: int = 42
    n_jobs: int = -1
    verbosity: int = -1
    silent: bool = True

    # Task-specific (will be overridden by task config)
    objective: Optional[str] = None
    metric: Optional[Union[str, List[str]]] = None
    is_unbalance: bool = False  # For classification
    scale_pos_weight: Optional[float] = None

    def get_params(self, task_type: str = 'classification') -> Dict[str, Any]:
        """Get parameters with task-specific overrides"""
        params = {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'num_leaves': self.num_leaves,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'subsample_freq': self.subsample_freq,
            'min_child_samples': self.min_child_samples,
            'min_child_weight': self.min_child_weight,
            'min_split_gain': self.min_split_gain,
            'reg_alpha': self.reg_alpha,
            'reg_lambda': self.reg_lambda,
            'boosting_type': self.boosting_type,
            'tree_learner': self.tree_learner,
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'verbosity': self.verbosity,
            'silent': self.silent,
        }

        # Add task-specific parameters
        if task_type == 'classification':
            params['objective'] = self.objective or 'binary'
            params['metric'] = self.metric or ['binary_logloss', 'auc']
            if self.scale_pos_weight is not None:
                params['scale_pos_weight'] = self.scale_pos_weight
            else:
                params['is_unbalance'] = self.is_unbalance
        else:  # regression
            params['objective'] = self.objective or 'regression'
            params['metric'] = self.metric or 'rmse'

        return params


@dataclass
class CatBoostConfig:
    """CatBoost configuration with task-specific defaults"""

    # Core parameters
    iterations: int = 300
    depth: int = 6
    learning_rate: float = 0.05
    l2_leaf_reg: float = 3.0
    border_count: int = 128

    # Tree structure
    min_child_samples: int = 1
    max_leaves: Optional[int] = None
    leaf_estimation_method: Literal['Newton', 'Gradient'] = 'Newton'
    leaf_estimation_iterations: int = 10

    # Regularization
    bootstrap_type: Literal['Bayesian', 'Bernoulli', 'MVS', 'No'] = 'Bayesian'
    subsample: float = 0.8
    bagging_temperature: float = 1.0
    random_strength: float = 1.0

    # Categorical features
    one_hot_max_size: int = 2
    simple_ctr: List[str] = field(default_factory=lambda: ['Borders', 'Buckets'])
    combinations_ctr: List[str] = field(default_factory=lambda: ['Borders', 'Buckets'])

    # Feature quantization
    nan_mode: Literal['Min', 'Max', 'Forbidden'] = 'Min'
    feature_border_type: Literal['Median', 'Uniform', 'GreedyLogSum'] = 'Median'
    num_border_count: int = 32

    # Boosting
    boosting_type: Literal['Ordered', 'Plain'] = 'Ordered'
    boost_from_average: bool = True

    # Learning parameters
    early_stopping_rounds: int = 50
    use_best_model: bool = True
    random_seed: int = 42
    verbose: bool = False
    allow_writing_files: bool = False

    # Overfitting detection
    od_type: Literal['IncToDec', 'Iter'] = 'IncToDec'
    od_wait: int = 50

    # Task-specific (will be overridden by task config)
    loss_function: Optional[str] = None
    eval_metric: Optional[str] = None
    auto_class_weights: Literal['None', 'SqrtBalanced', 'Balanced'] = 'None'
    class_weights: Optional[List[float]] = None

    def get_params(self, task_type: str = 'classification') -> Dict[str, Any]:
        """Get parameters with task-specific overrides"""
        params = {
            'iterations': self.iterations,
            'depth': self.depth,
            'learning_rate': self.learning_rate,
            'l2_leaf_reg': self.l2_leaf_reg,
            'border_count': self.border_count,
            'min_child_samples': self.min_child_samples,
            'leaf_estimation_method': self.leaf_estimation_method,
            'leaf_estimation_iterations': self.leaf_estimation_iterations,
            'bootstrap_type': self.bootstrap_type,
            'subsample': self.subsample,
            'bagging_temperature': self.bagging_temperature,
            'random_strength': self.random_strength,
            'one_hot_max_size': self.one_hot_max_size,
            'nan_mode': self.nan_mode,
            'feature_border_type': self.feature_border_type,
            'num_border_count': self.num_border_count,
            'boosting_type': self.boosting_type,
            'boost_from_average': self.boost_from_average,
            'early_stopping_rounds': self.early_stopping_rounds,
            'use_best_model': self.use_best_model,
            'random_seed': self.random_seed,
            'verbose': self.verbose,
            'allow_writing_files': self.allow_writing_files,
            'od_type': self.od_type,
            'od_wait': self.od_wait,
        }

        # Add task-specific parameters
        if task_type == 'classification':
            params['loss_function'] = self.loss_function or 'Logloss'
            params['eval_metric'] = self.eval_metric or 'AUC'
            if self.auto_class_weights != 'None':
                params['auto_class_weights'] = self.auto_class_weights
            if self.class_weights:
                params['class_weights'] = self.class_weights
        else:  # regression
            params['loss_function'] = self.loss_function or 'RMSE'
            params['eval_metric'] = self.eval_metric or 'RMSE'

        return params


# ============================================================================
# ENSEMBLE CONFIGURATION
# ============================================================================

@dataclass
class EnsembleConfig:
    """Ensemble configuration with task-specific settings"""

    # Basic ensemble settings
    enable_ensemble: bool = True
    models_to_include: List[str] = field(default_factory=lambda: ['xgboost', 'lightgbm', 'catboost'])

    # Voting ensemble
    voting_method: Literal['soft', 'hard'] = 'soft'
    voting_weights: Optional[Dict[str, float]] = None

    # Weighted average
    weighted_average_method: Literal['performance', 'grid_search', 'bayesian'] = 'performance'
    use_performance_weights: bool = True

    # Stacking ensemble
    enable_stacking: bool = True
    stacking_meta_learner: Literal['logistic', 'randomforest', 'xgboost', 'lightgbm', 'catboost'] = 'xgboost'
    stacking_kfold: int = 5
    stacking_use_probabilities: bool = True

    # Probability calibration
    calibrate_probabilities: bool = True
    calibration_method: Literal['sigmoid', 'isotonic'] = 'sigmoid'
    calibration_cv: int = 5

    # Weight optimization
    optimize_weights: bool = True
    weight_optimization_metric: str = 'log_loss'  # For classification
    weight_optimization_iterations: int = 100


# ============================================================================
# HYPERPARAMETER TUNING CONFIGURATION
# ============================================================================

@dataclass
class HyperparameterTuningConfig:
    """Hyperparameter tuning configuration"""

    # Tuning settings
    enable_tuning: bool = True
    tuning_method: Literal['grid', 'random', 'bayesian', 'optuna'] = 'optuna'

    # Cross-validation
    cv_folds: int = 5
    cv_stratified: bool = True
    cv_seed: int = 42

    # Search space
    n_trials: int = 100
    n_jobs: int = -1
    timeout: Optional[int] = None

    # Early stopping
    early_stopping_trials: int = 20
    metric_to_optimize: str = 'roc_auc'  # For classification

    # Optuna specific
    optuna_study_direction: Literal['minimize', 'maximize'] = 'maximize'
    optuna_sampler: Literal['tpe', 'random', 'cmaes'] = 'tpe'
    optuna_pruning: bool = True

    # Search spaces for each model
    xgboost_search_space: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 4, 5, 6, 7, 8, 9, 10],
        'learning_rate': [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'min_child_weight': [1, 2, 3, 4, 5, 6],
        'gamma': [0, 0.1, 0.2, 0.3, 0.4, 0.5],
        'reg_alpha': [0, 0.01, 0.05, 0.1, 0.5, 1.0],
        'reg_lambda': [0.5, 1.0, 1.5, 2.0, 3.0, 5.0],
    })

    lightgbm_search_space: Dict[str, Any] = field(default_factory=lambda: {
        'n_estimators': [100, 200, 300, 400, 500],
        'max_depth': [3, 4, 5, 6, 7, 8, 9, 10, -1],
        'num_leaves': [15, 31, 45, 63, 127, 255],
        'learning_rate': [0.01, 0.02, 0.03, 0.05, 0.07, 0.1],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
        'min_child_samples': [5, 10, 20, 30, 50, 100],
        'reg_alpha': [0, 0.01, 0.05, 0.1, 0.5, 1.0],
        'reg_lambda': [0, 0.01, 0.05, 0.1, 0.5, 1.0],
    })

    catboost_search_space: Dict[str, Any] = field(default_factory=lambda: {
        'iterations': [100, 200, 300, 400, 500],
        'depth': [3, 4, 5, 6, 7, 8, 9, 10],
        'learning_rate': [0.01, 0.02, 0.03, 0.05, 0.07, 0.1],
        'l2_leaf_reg': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        'border_count': [32, 64, 128, 255],
        'bagging_temperature': [0, 0.5, 1, 2, 5, 10],
        'random_strength': [0.5, 1, 1.5, 2, 2.5, 3],
    })


# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================

@dataclass
class EvaluationConfig:
    """Evaluation configuration"""

    # Classification metrics
    classification_metrics: List[str] = field(default_factory=lambda: [
        'accuracy', 'precision', 'recall', 'f1', 'f1_macro', 'f1_weighted',
        'roc_auc', 'average_precision', 'log_loss', 'brier_score',
        'matthews_corrcoef', 'cohen_kappa', 'balanced_accuracy'
    ])

    # Regression metrics
    regression_metrics: List[str] = field(default_factory=lambda: [
        'r2', 'rmse', 'mae', 'mape', 'smape', 'mse', 'msle', 'medae'
    ])

    # Visualization settings
    plot_learning_curves: bool = True
    plot_feature_importance: bool = True
    feature_importance_top_n: int = 20
    plot_confusion_matrix: bool = True
    plot_roc_curves: bool = True
    plot_precision_recall_curve: bool = True
    plot_model_comparison: bool = True

    # SHAP analysis
    perform_shap_analysis: bool = False
    shap_sample_size: Optional[int] = None

    # Cross-validation
    cv_folds: int = 5
    cv_stratified: bool = True


# ============================================================================
# MAIN PIPELINE CONFIGURATION
# ============================================================================

@dataclass
class MLPipelineConfig:
    """Master configuration for ML pipeline"""

    # ========== Task Selection ==========
    # Choose which task to run: 'classification', 'regression', or 'timeseries'
    active_task: Literal['classification', 'regression', 'timeseries'] = 'classification'

    # ========== Task Configurations ==========
    classification: ClassificationTaskConfig = field(default_factory=ClassificationTaskConfig)
    regression: RegressionTaskConfig = field(default_factory=RegressionTaskConfig)
    timeseries: TimeSeriesTaskConfig = field(default_factory=TimeSeriesTaskConfig)

    # ========== Model Configurations ==========
    xgboost: XGBoostConfig = field(default_factory=XGBoostConfig)
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    catboost: CatBoostConfig = field(default_factory=CatBoostConfig)

    # ========== Pipeline Configurations ==========
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    tuning: HyperparameterTuningConfig = field(default_factory=HyperparameterTuningConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    # ========== Execution Settings ==========
    use_gpu: bool = False
    random_seed: int = 42
    experiment_name: str = "german_credit_experiment"
    save_models: bool = True
    save_predictions: bool = True

    def get_active_task_config(self):
        """Get the configuration for the active task"""
        if self.active_task == 'classification':
            return self.classification
        elif self.active_task == 'regression':
            return self.regression
        else:
            return self.timeseries

    def get_target_column(self) -> str:
        """Get the target column for the active task"""
        if self.active_task == 'classification':
            return self.classification.target.name
        elif self.active_task == 'regression':
            return self.regression.target.name
        else:
            return self.timeseries.target.name

    def get_drop_columns(self) -> List[str]:
        """Get columns to drop for the active task"""
        if self.active_task == 'classification':
            return self.classification.drop_columns
        elif self.active_task == 'regression':
            return self.regression.drop_columns
        else:
            return self.timeseries.drop_columns


# ============================================================================
# PREDEFINED CONFIGURATIONS FOR GERMAN CREDIT RISK
# ============================================================================

def get_classification_config() -> MLPipelineConfig:
    """Get configuration for classification task (Credit Approval)"""
    return MLPipelineConfig(
        active_task='classification',
        classification=ClassificationTaskConfig(
            target=ClassificationTargetConfig(
                name='Credit_Approved',
                positive_class=1,
                problem_type='binary',
                use_smote=False,  # Data is balanced (49.7% vs 50.3%)
                class_weight='balanced'
            ),
            drop_columns=[
                'Customer_ID', 'Application_Date', 'Data_Split', 'Risk_Category',
                'Risk_Score_Numeric', 'Approved_Loan_Amount_EUR', 'Final_Interest_Rate_pct',
                'Predicted_Score_Change', 'Loan_Advisor_ID'
            ]
        ),
        xgboost=XGBoostConfig(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            eval_metric=['logloss', 'auc', 'error'],
            early_stopping_rounds=50
        ),
        lightgbm=LightGBMConfig(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            num_leaves=31,
            early_stopping_rounds=50
        ),
        catboost=CatBoostConfig(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            early_stopping_rounds=50
        ),
        experiment_name='german_credit_classification'
    )


def get_regression_config() -> MLPipelineConfig:
    """Get configuration for regression task (Loan Amount Prediction)"""
    return MLPipelineConfig(
        active_task='regression',
        regression=RegressionTaskConfig(
            target=RegressionTargetConfig(
                name='Approved_Loan_Amount_EUR',
                log_transform_target=True,  # Target is skewed (min: 631, max: 100,874)
                clip_outliers=True,
                clip_quantiles=(0.01, 0.99)
            ),
            drop_columns=[
                'Customer_ID', 'Application_Date', 'Data_Split', 'Risk_Category',
                'Risk_Score_Numeric', 'Credit_Approved', 'Final_Interest_Rate_pct',
                'Predicted_Score_Change', 'Loan_Advisor_ID'
            ]
        ),
        xgboost=XGBoostConfig(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            objective='reg:squarederror',
            eval_metric=['rmse', 'mae'],
            early_stopping_rounds=50
        ),
        lightgbm=LightGBMConfig(
            n_estimators=300,
            max_depth=7,
            learning_rate=0.05,
            objective='regression',
            metric=['rmse', 'mae'],
            early_stopping_rounds=50
        ),
        catboost=CatBoostConfig(
            iterations=300,
            depth=6,
            learning_rate=0.05,
            loss_function='RMSE',
            eval_metric='RMSE',
            early_stopping_rounds=50
        ),
        preprocessing=PreprocessingConfig(
            scale_features=True,
            scaler_type='standard',
            handle_outliers=True,
            outlier_method='iqr',
            iqr_treatment='winsorize'
        ),
        experiment_name='german_credit_regression'
    )


def get_timeseries_config() -> MLPipelineConfig:
    """Get configuration for time series task"""
    return MLPipelineConfig(
        active_task='timeseries',
        timeseries=TimeSeriesTaskConfig(
            target=TimeSeriesTargetConfig(
                name='Credit_Approved',
                date_column='Application_Date',
                n_lags=7,
                rolling_windows=[7, 14, 30],
                include_seasonal=True,
                include_trend=True
            ),
            drop_columns=[
                'Customer_ID', 'Data_Split', 'Risk_Category', 'Risk_Score_Numeric'
            ]
        ),
        experiment_name='german_credit_timeseries'
    )


# Default configuration (classification as it's the most common)
DEFAULT_CONFIG = get_classification_config()