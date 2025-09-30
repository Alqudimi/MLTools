"""Exploratory Data Analysis tools"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List
import warnings

from mltools.utils import Config, get_logger, detect_feature_types

warnings.filterwarnings('ignore')


class DataExplorer:
    """
    Comprehensive Exploratory Data Analysis (EDA) system
    
    Features:
        - Statistical summaries
        - Distribution analysis
        - Correlation analysis
        - Missing value analysis
        - Visualization generation
    """
    
    def __init__(self, data: pd.DataFrame, config: Optional[Config] = None):
        """
        Initialize DataExplorer
        
        Parameters:
            data: DataFrame to explore
            config: Configuration object
        """
        self.data = data.copy()
        self.config = config or Config()
        self.logger = get_logger('DataExplorer')
        self.feature_types = detect_feature_types(data)
    
    def summary_statistics(self) -> pd.DataFrame:
        """
        Generate comprehensive summary statistics
        
        Returns:
            DataFrame with summary statistics
        """
        self.logger.info("Generating summary statistics...")
        
        stats = self.data.describe(include='all').T
        stats['missing'] = self.data.isnull().sum()
        stats['missing_pct'] = (self.data.isnull().sum() / len(self.data) * 100)
        stats['unique'] = self.data.nunique()
        stats['dtype'] = self.data.dtypes
        
        return stats
    
    def analyze_missing_values(self) -> pd.DataFrame:
        """
        Analyze missing values in the dataset
        
        Returns:
            DataFrame with missing value analysis
        """
        self.logger.info("Analyzing missing values...")
        
        missing = pd.DataFrame({
            'column': self.data.columns,
            'missing_count': self.data.isnull().sum().values,
            'missing_percentage': (self.data.isnull().sum() / len(self.data) * 100).values,
            'dtype': self.data.dtypes.values
        })
        
        missing = missing[missing['missing_count'] > 0].sort_values(
            'missing_percentage',
            ascending=False
        )
        
        return missing
    
    def correlation_analysis(self, method: str = 'pearson') -> pd.DataFrame:
        """
        Compute correlation matrix for numerical features
        
        Parameters:
            method: Correlation method ('pearson', 'spearman', 'kendall')
        
        Returns:
            Correlation matrix
        """
        self.logger.info(f"Computing {method} correlation matrix...")
        
        numerical_cols = self.feature_types['numerical']
        
        if not numerical_cols:
            self.logger.warning("No numerical columns found")
            return pd.DataFrame()
        
        corr_matrix = self.data[numerical_cols].corr(method=method)
        
        return corr_matrix
    
    def plot_distributions(
        self,
        columns: Optional[List[str]] = None,
        figsize: tuple = (15, 10)
    ):
        """
        Plot distributions of numerical features
        
        Parameters:
            columns: List of columns to plot (None = all numerical)
            figsize: Figure size
        """
        self.logger.info("Plotting distributions...")
        
        if columns is None:
            columns = self.feature_types['numerical'][:12]
        
        if not columns:
            self.logger.warning("No columns to plot")
            return
        
        n_cols = min(3, len(columns))
        n_rows = (len(columns) + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_rows * n_cols > 1 else [axes]
        
        for idx, col in enumerate(columns):
            if idx < len(axes):
                self.data[col].hist(bins=30, ax=axes[idx], edgecolor='black')
                axes[idx].set_title(f'Distribution of {col}')
                axes[idx].set_xlabel(col)
                axes[idx].set_ylabel('Frequency')
        
        for idx in range(len(columns), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def plot_correlation_heatmap(self, figsize: tuple = (12, 10)):
        """
        Plot correlation heatmap
        
        Parameters:
            figsize: Figure size
        """
        self.logger.info("Plotting correlation heatmap...")
        
        corr_matrix = self.correlation_analysis()
        
        if corr_matrix.empty:
            return
        
        plt.figure(figsize=figsize)
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=1
        )
        plt.title('Feature Correlation Heatmap')
        plt.tight_layout()
        plt.show()
    
    def plot_missing_values(self, figsize: tuple = (12, 6)):
        """
        Plot missing value visualization
        
        Parameters:
            figsize: Figure size
        """
        self.logger.info("Plotting missing values...")
        
        missing_df = self.analyze_missing_values()
        
        if missing_df.empty:
            self.logger.info("No missing values to plot")
            return
        
        plt.figure(figsize=figsize)
        plt.barh(missing_df['column'], missing_df['missing_percentage'])
        plt.xlabel('Missing Percentage (%)')
        plt.title('Missing Values by Column')
        plt.tight_layout()
        plt.show()
    
    def generate_report(self) -> dict:
        """
        Generate comprehensive EDA report
        
        Returns:
            Dictionary containing all analysis results
        """
        self.logger.info("Generating comprehensive EDA report...")
        
        report = {
            'shape': self.data.shape,
            'summary_statistics': self.summary_statistics(),
            'missing_values': self.analyze_missing_values(),
            'correlation_matrix': self.correlation_analysis(),
            'feature_types': self.feature_types,
            'memory_usage_mb': self.data.memory_usage(deep=True).sum() / 1024**2
        }
        
        return report
