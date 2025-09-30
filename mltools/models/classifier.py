"""Classification models with hyperparameter tuning"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Tuple
import time
import warnings

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    ExtraTreesClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from mltools.utils import Config, get_logger

warnings.filterwarnings('ignore')


class Classifier:
    """
    Advanced classification system with automatic model selection and tuning
    
    Features:
        - Multiple classification algorithms
        - Automatic hyperparameter tuning
        - Cross-validation
        - Model comparison
        - Ensemble methods
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize Classifier
        
        Parameters:
            config: Configuration object
        """
        self.config = config or Config()
        self.logger = get_logger('Classifier')
        
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
    
    def get_default_models(self) -> Dict[str, Any]:
        """
        Get dictionary of default classification models
        
        Returns:
            Dictionary of model name -> model instance
        """
        return {
            'RandomForest': RandomForestClassifier(
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs
            ),
            'GradientBoosting': GradientBoostingClassifier(
                random_state=self.config.random_state
            ),
            'LogisticRegression': LogisticRegression(
                random_state=self.config.random_state,
                max_iter=1000,
                n_jobs=self.config.n_jobs
            ),
            'SVC': SVC(
                random_state=self.config.random_state,
                probability=True
            ),
            'KNeighbors': KNeighborsClassifier(
                n_jobs=self.config.n_jobs
            ),
            'DecisionTree': DecisionTreeClassifier(
                random_state=self.config.random_state
            ),
            'ExtraTrees': ExtraTreesClassifier(
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs
            ),
            'GaussianNB': GaussianNB()
        }
    
    def get_param_grids(self) -> Dict[str, Dict]:
        """
        Get hyperparameter grids for each model
        
        Returns:
            Dictionary of model name -> parameter grid
        """
        return {
            'RandomForest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10]
            },
            'GradientBoosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7]
            },
            'LogisticRegression': {
                'C': [0.001, 0.01, 0.1, 1, 10],
                'penalty': ['l2'],
                'solver': ['lbfgs', 'liblinear']
            },
            'SVC': {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'linear'],
                'gamma': ['scale', 'auto']
            },
            'KNeighbors': {
                'n_neighbors': [3, 5, 7, 9],
                'weights': ['uniform', 'distance'],
                'metric': ['euclidean', 'manhattan']
            },
            'DecisionTree': {
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'criterion': ['gini', 'entropy']
            },
            'ExtraTrees': {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
        }
    
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        models: Optional[List[str]] = None,
        tune_hyperparameters: bool = True
    ) -> 'Classifier':
        """
        Fit classification models
        
        Parameters:
            X_train: Training features
            y_train: Training labels
            models: List of model names to train (None = all)
            tune_hyperparameters: Whether to tune hyperparameters
        
        Returns:
            self for method chaining
        """
        self.logger.info("Starting model training...")
        
        default_models = self.get_default_models()
        param_grids = self.get_param_grids()
        
        if models is None:
            models = list(default_models.keys())
        
        for model_name in models:
            if model_name not in default_models:
                self.logger.warning(f"Model {model_name} not found, skipping...")
                continue
            
            self.logger.info(f"Training {model_name}...")
            start_time = time.time()
            
            try:
                model = default_models[model_name]
                
                if tune_hyperparameters and model_name in param_grids:
                    scoring = self.config.modeling.get('scoring', 'f1_weighted')
                    cv = self.config.modeling.get('cv', 5)
                    
                    grid_search = GridSearchCV(
                        model,
                        param_grids[model_name],
                        cv=cv,
                        scoring=scoring,
                        n_jobs=self.config.n_jobs,
                        verbose=0
                    )
                    
                    grid_search.fit(X_train, y_train)
                    model = grid_search.best_estimator_
                    self.logger.info(f"Best params for {model_name}: {grid_search.best_params_}")
                else:
                    model.fit(X_train, y_train)
                
                cv_scores = cross_val_score(
                    model, X_train, y_train,
                    cv=self.config.modeling.get('cv', 5),
                    scoring=self.config.modeling.get('scoring', 'f1_weighted'),
                    n_jobs=self.config.n_jobs
                )
                
                duration = time.time() - start_time
                
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'cv_score_mean': cv_scores.mean(),
                    'cv_score_std': cv_scores.std(),
                    'training_time': duration
                }
                
                self.logger.info(
                    f"{model_name}: CV Score = {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})"
                )
                
            except Exception as e:
                self.logger.error(f"Error training {model_name}: {str(e)}")
        
        self._select_best_model()
        
        return self
    
    def _select_best_model(self):
        """Select the best performing model"""
        if not self.results:
            return
        
        best_score = -np.inf
        for model_name, result in self.results.items():
            if result['cv_score_mean'] > best_score:
                best_score = result['cv_score_mean']
                self.best_model_name = model_name
                self.best_model = result['model']
        
        self.logger.info(f"Best model: {self.best_model_name} (CV Score: {best_score:.4f})")
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using the best model
        
        Parameters:
            X: Features to predict
        
        Returns:
            Predictions
        """
        if self.best_model is None:
            raise ValueError("No model trained. Call fit() first.")
        
        return self.best_model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities using the best model
        
        Parameters:
            X: Features to predict
        
        Returns:
            Class probabilities
        """
        if self.best_model is None:
            raise ValueError("No model trained. Call fit() first.")
        
        if not hasattr(self.best_model, 'predict_proba'):
            raise ValueError(f"{self.best_model_name} does not support probability predictions")
        
        return self.best_model.predict_proba(X)
    
    def get_results(self) -> Dict:
        """
        Get training results for all models
        
        Returns:
            Dictionary of results
        """
        return self.results
    
    def get_best_model(self) -> Tuple[str, Any]:
        """
        Get the best model and its name
        
        Returns:
            Tuple of (model_name, model)
        """
        return self.best_model_name, self.best_model
