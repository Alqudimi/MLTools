"""Model evaluation and metrics"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Any, Optional
import warnings
import os

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score,
    roc_curve, precision_recall_curve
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
        - Visualizations (Confusion Matrix, ROC Curve, Residuals)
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
        
        # Create plots directory if it doesn't exist
        self.plots_dir = 'plots'
        if not os.path.exists(self.plots_dir):
            os.makedirs(self.plots_dir)
    
    def evaluate_classification(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: Optional[np.ndarray] = None,
        plot: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate classification model
        
        Parameters:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities (optional)
            plot: Whether to generate and save plots
        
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
        
        cm = confusion_matrix(y_true, y_pred)
        metrics['confusion_matrix'] = cm.tolist()
        
        try:
            report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            metrics['classification_report'] = report
        except:
            pass
        
        self.results = metrics
        self._log_results(metrics)
        
        if plot:
            self.plot_confusion_matrix(cm)
            if y_pred_proba is not None and len(np.unique(y_true)) == 2:
                self.plot_roc_curve(y_true, y_pred_proba[:, 1])
        
        return metrics
    
    def evaluate_regression(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        plot: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate regression model
        
        Parameters:
            y_true: True values
            y_pred: Predicted values
            plot: Whether to generate and save plots
        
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
        
        if plot:
            self.plot_residuals(y_true, y_pred)
        
        return metrics
    
    def plot_confusion_matrix(self, cm: np.ndarray, filename: str = 'confusion_matrix.png'):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(10, 7))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        path = os.path.join(self.plots_dir, filename)
        plt.savefig(path)
        plt.close()
        self.logger.info(f"Confusion matrix plot saved to {path}")

    def plot_roc_curve(self, y_true: np.ndarray, y_score: np.ndarray, filename: str = 'roc_curve.png'):
        """Plot and save ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = roc_auc_score(y_true, y_score)
        
        plt.figure(figsize=(10, 7))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC)')
        plt.legend(loc="lower right")
        path = os.path.join(self.plots_dir, filename)
        plt.savefig(path)
        plt.close()
        self.logger.info(f"ROC curve plot saved to {path}")

    def plot_residuals(self, y_true: np.ndarray, y_pred: np.ndarray, filename: str = 'residuals.png'):
        """Plot and save residuals plot"""
        residuals = y_true - y_pred
        plt.figure(figsize=(10, 7))
        plt.scatter(y_pred, residuals, alpha=0.5)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals Plot')
        path = os.path.join(self.plots_dir, filename)
        plt.savefig(path)
        plt.close()
        self.logger.info(f"Residuals plot saved to {path}")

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
