"""Adaptive scaling transformers"""

import numpy as np
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler, RobustScaler, PowerTransformer


class AdaptiveScaler(BaseEstimator, TransformerMixin):
    """
    Adaptive scaler that automatically selects the best scaling method
    based on data distribution characteristics
    """
    
    def __init__(self):
        self.scaler = None
        self.scaler_type = None
    
    def fit(self, X, y=None):
        """
        Fit scaler by analyzing data distribution
        
        Parameters:
            X: Input data
            y: Ignored
        
        Returns:
            self
        """
        X_array = self._to_array(X)
        
        skewness = np.abs(stats.skew(X_array, axis=0)).mean()
        outlier_ratio = self._detect_outliers(X_array)
        
        if outlier_ratio > 0.1:
            self.scaler = RobustScaler()
            self.scaler_type = 'robust'
        elif skewness > 1:
            self.scaler = PowerTransformer(method='yeo-johnson')
            self.scaler_type = 'power'
        else:
            self.scaler = StandardScaler()
            self.scaler_type = 'standard'
        
        self.scaler.fit(X_array)
        return self
    
    def transform(self, X):
        """
        Transform data using fitted scaler
        
        Parameters:
            X: Input data
        
        Returns:
            Transformed data
        """
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call fit() first.")
        
        X_array = self._to_array(X)
        return self.scaler.transform(X_array)
    
    def _to_array(self, X):
        """Convert input to numpy array"""
        if hasattr(X, 'values'):
            return X.values
        return np.asarray(X)
    
    def _detect_outliers(self, X):
        """Detect percentage of outliers using IQR method"""
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = ((X < lower_bound) | (X > upper_bound)).mean()
        return outliers.mean()
