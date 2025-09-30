"""
Example: Clustering with MLTools
=================================

This example demonstrates how to use MLTools for clustering tasks.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_blobs

from mltools import DataProcessor, ClusteringSystem, DataExplorer, Config

def main():
    print("="*60)
    print("MLTools Clustering Example")
    print("="*60)
    
    # 1. Generate sample data
    print("\n1. Generating sample clustering data...")
    X, true_labels = make_blobs(
        n_samples=500,
        n_features=10,
        centers=4,
        cluster_std=1.5,
        random_state=42
    )
    
    data = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    
    print(f"   Data shape: {data.shape}")
    print(f"   True number of clusters: 4")
    
    # 2. Explore data
    print("\n2. Exploring data...")
    explorer = DataExplorer(data)
    summary = explorer.summary_statistics()
    print(f"   Generated {len(summary)} statistical summaries")
    
    # 3. Preprocess data
    print("\n3. Preprocessing data...")
    config = Config()
    processor = DataProcessor(data=data, config=config)
    processor.preprocess()
    processed_data = processor.get_data()
    
    # 4. Perform clustering
    print("\n4. Performing clustering analysis...")
    clustering = ClusteringSystem(config=config)
    clustering.fit(
        processed_data,
        algorithms=['kmeans', 'hierarchical', 'gmm'],
        n_clusters_range=range(2, 8)
    )
    
    # 5. Get results
    print("\n5. Clustering results:")
    results = clustering.get_results()
    
    for model_name, result in list(results.items())[:10]:
        metrics = result['metrics']
        silhouette = metrics.get('silhouette', 0)
        print(f"   {model_name}: Silhouette = {silhouette:.4f}, "
              f"Clusters = {result['n_clusters']}")
    
    # 6. Best model
    print("\n6. Best clustering model:")
    best_name, best_model = clustering.get_best_model()
    print(f"   Model: {best_name}")
    print(f"   Cluster labels distribution: {np.bincount(clustering.labels_)}")
    
    print("\n" + "="*60)
    print("Clustering example completed successfully!")
    print("="*60)

if __name__ == '__main__':
    main()
