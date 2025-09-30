"""Configuration management system"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
from enum import Enum
import json
from pathlib import Path


class ProcessingStrategy(Enum):
    """Available processing strategies"""
    AUTO = "auto"
    AGGRESSIVE = "aggressive"
    CONSERVATIVE = "conservative"
    MINIMAL = "minimal"
    COMPREHENSIVE = "comprehensive"


class FeatureType(Enum):
    """Feature types"""
    NUMERICAL = "numerical"
    CATEGORICAL = "categorical"
    DATETIME = "datetime"
    TEXT = "text"
    BOOLEAN = "boolean"


@dataclass
class Config:
    """Main configuration class for MLTools"""
    
    random_state: int = 42
    n_jobs: int = -1
    verbose: bool = True
    
    preprocessing: Dict[str, Any] = field(default_factory=lambda: {
        'handle_missing': 'smart',
        'missing_threshold': 0.8,
        'encode_categorical': 'smart',
        'scale_numerical': 'robust',
        'remove_outliers': 'smart',
        'outlier_threshold': 0.02,
        'feature_selection': 'comprehensive',
        'pca_variance': 0.95,
    })
    
    splitting: Dict[str, Any] = field(default_factory=lambda: {
        'test_size': 0.2,
        'validation_size': 0.1,
        'stratify': True,
        'shuffle': True,
        'cv_folds': 5,
        'cv_strategy': 'stratified'
    })
    
    modeling: Dict[str, Any] = field(default_factory=lambda: {
        'scoring': 'f1_weighted',
        'cv': 5,
        'n_iter': 100,
        'optimization_method': 'optuna',
        'enable_ensemble': True,
        'timeout_per_model': 3600
    })
    
    evaluation: Dict[str, Any] = field(default_factory=lambda: {
        'metrics': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
        'generate_plots': True,
        'save_artifacts': True,
        'compute_confidence_intervals': True
    })
    
    visualization: Dict[str, Any] = field(default_factory=lambda: {
        'interactive': True,
        'save_plots': True,
        'plot_style': 'seaborn',
        'dpi': 300
    })
    
    def save(self, filepath: str):
        """Save configuration to JSON file"""
        config_dict = {
            'random_state': self.random_state,
            'n_jobs': self.n_jobs,
            'verbose': self.verbose,
            'preprocessing': self.preprocessing,
            'splitting': self.splitting,
            'modeling': self.modeling,
            'evaluation': self.evaluation,
            'visualization': self.visualization
        }
        
        with open(filepath, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, filepath: str) -> 'Config':
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        return cls(**config_dict)
    
    def update(self, **kwargs):
        """Update configuration with new values"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                if isinstance(getattr(self, key), dict) and isinstance(value, dict):
                    getattr(self, key).update(value)
                else:
                    setattr(self, key, value)
