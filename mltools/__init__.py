"""
MLTools - A Comprehensive Machine Learning Library
===================================================

A professional, scalable machine learning library with modular architecture
for preprocessing, modeling, evaluation, clustering, and exploration.

Modules:
    - preprocessing: Data loading, cleaning, and transformation
    - models: Classification, regression, and clustering
    - evaluation: Model assessment and reporting
    - exploration: EDA and visualization
    - utils: Configuration, logging, and utilities
"""

__version__ = "1.0.0"
__author__ = "MLTools Contributors"

from mltools.preprocessing import DataProcessor
from mltools.models import Classifier, ClusteringSystem
from mltools.evaluation import ModelEvaluator
from mltools.exploration import DataExplorer
from mltools.utils import Config, get_logger

__all__ = [
    'DataProcessor',
    'Classifier', 
    'ClusteringSystem',
    'ModelEvaluator',
    'DataExplorer',
    'Config',
    'get_logger',
    '__version__'
]
