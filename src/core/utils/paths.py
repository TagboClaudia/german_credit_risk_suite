# src/core/utils/paths.py
from pathlib import Path

class PathLab:
    """Centralized path management for the German Credit Risk Suite project"""

    def __init__(self, base_dir=None):
        if base_dir is None:
            # Navigate from src/core/utils to project root (4 levels up)
            self.base_dir = Path(__file__).parent.parent.parent.parent
        else:
            self.base_dir = Path(base_dir)

        # Define project structure based on your actual folders
        self.data_raw = self.base_dir / 'data' / 'raw'
        self.data_processed = self.base_dir / 'data' / 'processed'
        self.notebooks = self.base_dir / 'notebooks'
        self.output = self.base_dir / 'output'
        self.output_figures = self.output / 'figures'
        self.output_metrics = self.output / 'metrics'
        self.output_models = self.output / 'models'
        self.src = self.base_dir / 'src'

        # Create all directories
        self._create_directories()

    def _create_directories(self):
        """Create all necessary directories"""
        directories = [
            self.data_raw,
            self.data_processed,
            self.notebooks,
            self.output,
            self.output_figures,
            self.output_metrics,
            self.output_models
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    # Data paths
    def get_raw_data_path(self, filename):
        """Get path for raw data file"""
        return self.data_raw / filename

    def get_processed_data_path(self, filename):
        """Get path for processed data file"""
        return self.data_processed / filename

    # Output paths
    def get_model_path(self, filename):
        """Get path for saved model"""
        return self.output_models / filename

    def get_figure_path(self, filename):
        """Get path for saved figure"""
        return self.output_figures / filename

    def get_metrics_path(self, filename):
        """Get path for saved metrics"""
        return self.output_metrics / filename

    # Utility methods
    def list_data_files(self, data_type='raw'):
        """List all files in data directory"""
        if data_type == 'raw':
            return list(self.data_raw.glob('*.csv'))
        elif data_type == 'processed':
            return list(self.data_processed.glob('*.csv'))
        return []

    def list_models(self):
        """List all saved models"""
        return list(self.output_models.glob('*.pkl'))

    def list_figures(self):
        """List all saved figures"""
        return list(self.output_figures.glob('*.png'))

    def ensure_directory(self, path):
        """Ensure a directory exists"""
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get_project_info(self):
        """Get project information"""
        return {
            'project_root': str(self.base_dir),
            'data_raw': str(self.data_raw),
            'data_processed': str(self.data_processed),
            'output': str(self.output),
            'models': str(self.output_models),
            'figures': str(self.output_figures),
            'metrics': str(self.output_metrics)
        }


# Singleton instance for easy import
path_lab = PathLab()