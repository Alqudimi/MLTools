"""Clustering algorithms with automatic selection"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
import time
import warnings

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.preprocessing import StandardScaler

from mltools.utils import Config, get_logger

warnings.filterwarnings('ignore')


class ClusteringSystem:
    """
    Advanced clustering system with multiple algorithms and automatic selection
    
    Features:
        - Multiple clustering algorithms (KMeans, DBSCAN, Hierarchical, etc.)
        - Automatic optimal cluster detection
        - Multiple evaluation metrics
        - Parameter optimization
    """
    
    def __init__(self, config: Optional[Config] = None):
        """
        Initialize ClusteringSystem
        
        Parameters:
            config: Configuration object
        """
        self.config = config or Config()
        self.logger = get_logger('ClusteringSystem')
        
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.results = {}
        self.labels_ = None
    
    def fit(
        self,
        X: pd.DataFrame,
        algorithms: Optional[List[str]] = None,
        n_clusters_range: Optional[range] = None
    ) -> 'ClusteringSystem':
        """
        Fit clustering models
        
        Parameters:
            X: Input features
            algorithms: List of algorithms to try (None = all)
            n_clusters_range: Range of cluster numbers to try
        
        Returns:
            self for method chaining
        """
        self.logger.info("Starting clustering analysis...")
        
        if n_clusters_range is None:
            n_clusters_range = range(2, min(11, len(X) // 10))
        
        if n_clusters_range is None or len(list(n_clusters_range)) == 0:
            raise ValueError(
                f"Cannot derive a valid cluster range for {len(X)} samples. "
                "Pass an explicit n_clusters_range with at least one value."
            )
        
        if algorithms is None:
            algorithms = ['kmeans', 'hierarchical', 'gmm']
        
        X_scaled = StandardScaler().fit_transform(X)
        
        for algorithm in [alg.lower() for alg in algorithms]:
            self.logger.info(f"Testing {algorithm}...")
            
            if algorithm == 'kmeans':
                self._fit_kmeans(X_scaled, n_clusters_range)
            elif algorithm == 'hierarchical':
                self._fit_hierarchical(X_scaled, n_clusters_range)
            elif algorithm == 'gmm':
                self._fit_gmm(X_scaled, n_clusters_range)
            elif algorithm == 'dbscan':
                self._fit_dbscan(X_scaled)
            elif algorithm == 'spectral':
                self._fit_spectral(X_scaled, n_clusters_range)
        
        self._select_best_model()
        
        return self
    
    def _fit_kmeans(self, X: np.ndarray, n_clusters_range: range):
        """Fit KMeans with different cluster numbers"""
        for n_clusters in n_clusters_range:
            try:
                start_time = time.time()
                
                model = KMeans(
                    n_clusters=n_clusters,
                    random_state=self.config.random_state,
                    n_init=10
                )
                labels = model.fit_predict(X)
                
                metrics = self._compute_metrics(X, labels)
                duration = time.time() - start_time
                
                model_name = f'KMeans_k{n_clusters}'
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'algorithm': 'kmeans',
                    'metrics': metrics,
                    'training_time': duration
                }
                
            except Exception as e:
                self.logger.warning(f"KMeans with k={n_clusters} failed: {str(e)}")
    
    def _fit_hierarchical(self, X: np.ndarray, n_clusters_range: range):
        """Fit Hierarchical clustering"""
        for n_clusters in n_clusters_range:
            try:
                start_time = time.time()
                
                model = AgglomerativeClustering(n_clusters=n_clusters)
                labels = model.fit_predict(X)
                
                metrics = self._compute_metrics(X, labels)
                duration = time.time() - start_time
                
                model_name = f'Hierarchical_k{n_clusters}'
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'algorithm': 'hierarchical',
                    'metrics': metrics,
                    'training_time': duration
                }
                
            except Exception as e:
                self.logger.warning(f"Hierarchical with k={n_clusters} failed: {str(e)}")
    
    def _fit_gmm(self, X: np.ndarray, n_clusters_range: range):
        """Fit Gaussian Mixture Model"""
        for n_clusters in n_clusters_range:
            try:
                start_time = time.time()
                
                model = GaussianMixture(
                    n_components=n_clusters,
                    random_state=self.config.random_state
                )
                model.fit(X)
                labels = model.predict(X)
                
                metrics = self._compute_metrics(X, labels)
                duration = time.time() - start_time
                
                model_name = f'GMM_k{n_clusters}'
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'algorithm': 'gmm',
                    'metrics': metrics,
                    'training_time': duration
                }
                
            except Exception as e:
                self.logger.warning(f"GMM with k={n_clusters} failed: {str(e)}")
    
    def _fit_dbscan(self, X: np.ndarray):
        """Fit DBSCAN"""
        try:
            start_time = time.time()
            
            model = DBSCAN(eps=0.5, min_samples=5)
            labels = model.fit_predict(X)
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            
            if n_clusters > 1:
                metrics = self._compute_metrics(X, labels)
                duration = time.time() - start_time
                
                model_name = f'DBSCAN_k{n_clusters}'
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'algorithm': 'dbscan',
                    'metrics': metrics,
                    'training_time': duration
                }
            
        except Exception as e:
            self.logger.warning(f"DBSCAN failed: {str(e)}")
    
    def _fit_spectral(self, X: np.ndarray, n_clusters_range: range):
        """Fit Spectral clustering"""
        for n_clusters in list(n_clusters_range)[:5]:  # Limit to 5 for performance
            try:
                start_time = time.time()
                
                model = SpectralClustering(
                    n_clusters=n_clusters,
                    random_state=self.config.random_state
                )
                labels = model.fit_predict(X)
                
                metrics = self._compute_metrics(X, labels)
                duration = time.time() - start_time
                
                model_name = f'Spectral_k{n_clusters}'
                self.models[model_name] = model
                self.results[model_name] = {
                    'model': model,
                    'labels': labels,
                    'n_clusters': n_clusters,
                    'algorithm': 'spectral',
                    'metrics': metrics,
                    'training_time': duration
                }
                
            except Exception as e:
                self.logger.warning(f"Spectral with k={n_clusters} failed: {str(e)}")
    
    def _compute_metrics(self, X: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """Compute clustering metrics"""
        metrics = {}
        
        try:
            if len(set(labels)) > 1 and -1 not in labels or len(set(labels)) > 2:
                metrics['silhouette'] = silhouette_score(X, labels)
                metrics['calinski_harabasz'] = calinski_harabasz_score(X, labels)
                metrics['davies_bouldin'] = davies_bouldin_score(X, labels)
                metrics['score'] = metrics['silhouette']
            else:
                metrics['score'] = -1
        except:
            metrics['score'] = -1
        
        return metrics
    
    def _select_best_model(self):
        """Select best clustering model based on silhouette score"""
        if not self.results:
            return
        
        best_score = -np.inf
        for model_name, result in self.results.items():
            score = result['metrics'].get('score', -1)
            if score > best_score:
                best_score = score
                self.best_model_name = model_name
                self.best_model = result['model']
                self.labels_ = result['labels']
        
        if self.best_model_name:
            self.logger.info(
                f"Best model: {self.best_model_name} "
                f"(Silhouette Score: {best_score:.4f})"
            )
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict cluster labels for new data
        
        Parameters:
            X: Features to predict
        
        Returns:
            Cluster labels
        """
        if self.best_model is None:
            raise ValueError("No model fitted. Call fit() first.")
        
        X_scaled = StandardScaler().fit_transform(X)
        
        if hasattr(self.best_model, 'predict'):
            return self.best_model.predict(X_scaled)
        else:
            return self.best_model.fit_predict(X_scaled)
    
    def get_results(self) -> Dict:
        """Get clustering results"""
        return self.results
    
    def get_best_model(self):
        """Get the best clustering model"""
        return self.best_model_name, self.best_model
