"""Model evaluation and metrics"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
import warnings

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)

from mltools.utils import Config, get_logger

warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    Comprehensive model evaluation system
    
    Features:
        - Multiple evaluation metrics
        - Classification and regression support
        - Confusion matrix analysis
        - Performance reports
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize ModelEvaluator
        
        Parameters:
            config: Configuration object
        """
        self.config = config or Config()
        self.logger = get_logger('ModelEvaluator')
        self.results = {}
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Evaluate classification model
        
        Parameters:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
        
        Returns:
            Dictionary of evaluation metrics
        """
        self.logger.info("Evaluating classification model...")
        
        metrics = {}
        
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        if y_pred_proba is not None:
            try:
                if len(np.unique(y_true)) == 2:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba[:, 1])
                else:
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_pred_proba,
                        multi_class='ovr',
                        average='weighted'
                    )
            except Exception as e:
                self.logger.warning(f"Could not compute ROC AUC: {str(e)}")
                metrics['roc_auc'] = None
        
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred).tolist()
        
        try:
            report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            metrics['classification_report'] = report
        except:
            pass
        
        self.results = metrics
        self._log_results(metrics)
        
        return metrics
    
    def evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, Any]:
        """
        Evaluate regression model
        
        Parameters:
            y_true: True values
            y_pred: Predicted values
        
        Returns:
            Dictionary of evaluation metrics
        """
        self.logger.info("Evaluating regression model...")
        
        metrics = {}
        
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2'] = r2_score(y_true, y_pred)
        
        residuals = y_true - y_pred
        metrics['mean_residual'] = np.mean(residuals)
        metrics['std_residual'] = np.std(residuals)
        
        self.results = metrics
        self._log_results(metrics)
        
        return metrics
    
    def _log_results(self, metrics: Dict[str, Any]):
        """Log evaluation results"""
        self.logger.info("Evaluation Results:")
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                self.logger.info(f"  {key}: {value:.4f}")
    
    def get_results(self) -> Dict[str, Any]:
        """Get evaluation results"""
        return self.results
    
    def print_report(self):
        """Print formatted evaluation report"""
        if not self.results:
            print("No evaluation results available")
            return
        
        print("\n" + "="*60)
        print("Model Evaluation Report")
        print("="*60)
        
        for key, value in self.results.items():
            if isinstance(value, (int, float)):
                print(f"{key:20s}: {value:.4f}")
            elif key == 'confusion_matrix':
                print(f"\n{key}:")
                print(np.array(value))
        
        print("="*60 + "\n")
