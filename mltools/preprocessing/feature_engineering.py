"""Feature engineering utilities"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import PolynomialFeatures
from sklearn.base import BaseEstimator, TransformerMixin
from typing import Optional, List
import warnings

warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Advanced feature engineering system
    
    Features:
        - Polynomial features
        - Interaction terms
        - Statistical transformations
        - Clustering-based features
        - PCA components
    """
    
    def __init__(
        self,
        polynomial_degree: int = 2,
        n_clusters: int = 5,
        pca_variance: float = 0.95,
        random_state: int = 42
    ):
        """
        Initialize FeatureEngineer
        
        Parameters:
            polynomial_degree: Degree for polynomial features
            n_clusters: Number of clusters for clustering features
            pca_variance: Variance to retain in PCA
            random_state: Random state for reproducibility
        """
        self.polynomial_degree = polynomial_degree
        self.n_clusters = n_clusters
        self.pca_variance = pca_variance
        self.random_state = random_state
        
        self.poly_transformer = None
        self.pca_transformer = None
        self.kmeans = None
        self.feature_names = []
    
    def create_polynomial_features(
        self,
        X: pd.DataFrame,
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Create polynomial features
        
        Parameters:
            X: Input features
            fit: Whether to fit the transformer
        
        Returns:
            DataFrame with polynomial features
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_cols:
            return X
        
        if fit or self.poly_transformer is None:
            self.poly_transformer = PolynomialFeatures(
                degree=self.polynomial_degree,
                include_bias=False,
                interaction_only=False
            )
            poly_features = self.poly_transformer.fit_transform(X[numeric_cols])
        else:
            poly_features = self.poly_transformer.transform(X[numeric_cols])
        
        poly_names = self.poly_transformer.get_feature_names_out(numeric_cols)
        poly_df = pd.DataFrame(poly_features, columns=poly_names, index=X.index)
        
        return pd.concat([X, poly_df], axis=1)
    
    def create_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between top correlated columns
        
        Parameters:
            X: Input features
        
        Returns:
            DataFrame with interaction features
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            return X
        
        corr_matrix = X[numeric_cols].corr().abs()
        
        interactions = []
        for i, col1 in enumerate(numeric_cols):
            for j, col2 in enumerate(numeric_cols[i+1:], i+1):
                if 0.3 < corr_matrix.iloc[i, j] < 0.95:
                    X[f'{col1}_x_{col2}'] = X[col1] * X[col2]
                    X[f'{col1}_div_{col2}'] = X[col1] / (X[col2] + 1e-8)
                    interactions.append((col1, col2))
                
                if len(interactions) >= 10:
                    break
            if len(interactions) >= 10:
                break
        
        return X
    
    def create_statistical_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Create statistical transformation features
        
        Parameters:
            X: Input features
        
        Returns:
            DataFrame with statistical features
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        for col in numeric_cols[:10]:
            X[f'{col}_log'] = np.log1p(np.abs(X[col]))
            X[f'{col}_sqrt'] = np.sqrt(np.abs(X[col]))
            X[f'{col}_square'] = X[col] ** 2
        
        return X
    
    def create_clustering_features(
        self,
        X: pd.DataFrame,
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Create clustering-based features
        
        Parameters:
            X: Input features
            fit: Whether to fit the clusterer
        
        Returns:
            DataFrame with clustering features
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            return X
        
        if fit or self.kmeans is None:
            self.kmeans = KMeans(
                n_clusters=self.n_clusters,
                random_state=self.random_state,
                n_init=10
            )
            cluster_labels = self.kmeans.fit_predict(X[numeric_cols])
        else:
            cluster_labels = self.kmeans.predict(X[numeric_cols])
        
        X['cluster'] = cluster_labels
        
        centers = self.kmeans.cluster_centers_
        for i in range(self.n_clusters):
            distances = np.linalg.norm(
                X[numeric_cols].values - centers[i],
                axis=1
            )
            X[f'dist_to_cluster_{i}'] = distances
        
        return X
    
    def create_pca_features(
        self,
        X: pd.DataFrame,
        fit: bool = True
    ) -> pd.DataFrame:
        """
        Create PCA component features
        
        Parameters:
            X: Input features
            fit: Whether to fit PCA
        
        Returns:
            DataFrame with PCA features
        """
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numeric_cols) < 2:
            return X
        
        if fit or self.pca_transformer is None:
            self.pca_transformer = PCA(
                n_components=self.pca_variance,
                random_state=self.random_state
            )
            pca_components = self.pca_transformer.fit_transform(X[numeric_cols])
        else:
            pca_components = self.pca_transformer.transform(X[numeric_cols])
        
        for i in range(pca_components.shape[1]):
            X[f'pca_{i+1}'] = pca_components[:, i]
        
        return X
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        enable_polynomial: bool = True,
        enable_interaction: bool = True,
        enable_statistical: bool = True,
        enable_clustering: bool = False,
        enable_pca: bool = False
    ) -> pd.DataFrame:
        """
        Fit and transform data with selected feature engineering methods
        
        Parameters:
            X: Input features
            enable_polynomial: Create polynomial features
            enable_interaction: Create interaction features
            enable_statistical: Create statistical features
            enable_clustering: Create clustering features
            enable_pca: Create PCA features
        
        Returns:
            Transformed DataFrame
        """
        X_transformed = X.copy()
        
        if enable_statistical:
            X_transformed = self.create_statistical_features(X_transformed)
        
        if enable_interaction:
            X_transformed = self.create_interaction_features(X_transformed)
        
        if enable_polynomial:
            X_transformed = self.create_polynomial_features(X_transformed, fit=True)
        
        if enable_clustering:
            X_transformed = self.create_clustering_features(X_transformed, fit=True)
        
        if enable_pca:
            X_transformed = self.create_pca_features(X_transformed, fit=True)
        
        return X_transformed
    
    def transform(
        self,
        X: pd.DataFrame,
        enable_polynomial: bool = True,
        enable_interaction: bool = True,
        enable_statistical: bool = True,
        enable_clustering: bool = False,
        enable_pca: bool = False
    ) -> pd.DataFrame:
        """
        Transform data using fitted transformers
        
        Parameters:
            X: Input features
            enable_polynomial: Create polynomial features
            enable_interaction: Create interaction features
            enable_statistical: Create statistical features
            enable_clustering: Create clustering features
            enable_pca: Create PCA features
        
        Returns:
            Transformed DataFrame
        """
        X_transformed = X.copy()
        
        if enable_statistical:
            X_transformed = self.create_statistical_features(X_transformed)
        
        if enable_interaction:
            X_transformed = self.create_interaction_features(X_transformed)
        
        if enable_polynomial and self.poly_transformer is not None:
            X_transformed = self.create_polynomial_features(X_transformed, fit=False)
        
        if enable_clustering and self.kmeans is not None:
            X_transformed = self.create_clustering_features(X_transformed, fit=False)
        
        if enable_pca and self.pca_transformer is not None:
            X_transformed = self.create_pca_features(X_transformed, fit=False)
        
        return X_transformed
