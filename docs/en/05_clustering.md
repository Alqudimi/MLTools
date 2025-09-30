# Clustering forms

## Overview

Assembly is an unprepared learning method that collects similar data together. The mltools library provides the `Clusteringsystem 'category with 5 advanced algorithms.

## available algorithms

1. ** Kmeans ** - Ki Mins (the most common)
2. ** DBSCAN ** - Collecting density
3.
4.
5. ** Gaussianmixture ** - Gaous mixture

## Fast start

`python
From Mltools Import Clusteringsystem
Import Pandas as pd

# Create data
From Sklearn.datasets Import Make_blobs
X, _ = make_blobs (n_samples = 300, n_features = 4, center = 3, random_state = 42)
Df = pd.dataframe (x, columns = [f'Feeature_ {i} 'for i in rang (x.shape [1])])

# Simple assembly
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 3, algorithm = 'kmeans')

Print (F "Number of groups: {LEN (Set (Labels)))))
Print (F "Distribution of Samples: {PD.SERIES (Labels).
``

## Determine the number of automatic groups

`python
# Search for the best number of groups
clustering = clusteringsystem ()
Labels, best_n = clusstering.find_Optimal_clusters (
DF,
Algorithm = 'Kmeans',
min_clusters = 2,
max_clusters = 10
))

Print (F "Best Class: {Best_N}")
Print (F "Claus: {clustering.silhouette_score :.4f}))
``

## Kmeans algorithm

### Basic use

`python
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 3, algorithm = 'kmeans')

# features:
# - Fast and effective
# - It needs to determine the number of groups
# - It works well with football groups
# - sensor of abnormal values
``

### An advanced example

`python
From Mltools Import Clusteringsystem
Import Pandas as pd
From Sklearn.datasets Import Make_blobs

# Create data
X, true_labels = make_blobs (
n_samples = 500,
n_features = 5,
Centers = 4,
Random_state = 42
))
DF = pd.dataframe (x)

# Kmeans assembly
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 4, algorithm = 'kmeans')

# evaluation
Print (F "Claus: {clustering.silhouette_score :.4f}))
Print (F "Calinski-Harabasz: {Clustering.calinski_harabasz: .4F})
Print (F "Davies-Bulldin: {Clustering.davies_bouldin: 4f})

# Distribution of samples
Print (\ n samples to groups: ")
Distribution = pd.series (labels).
For cluster_id, Count in Distribution.items ():
Print (F "group {cluster_id}: {count} sample))
``

## DBSCAN algorithm

`python
# Innovative assembly (does not need to determine the number of groups)
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, algorithm = 'dbscan')

# features:
# - It does not need to determine the number of groups
# - Discovers complex groups forms
# - He deals with noise and abnormal values
# - sensor of EPS and min_samples transactions

# View results
N_Clusters = Len (Set (Labels)) - (1 IF -1 in Labels Else 0)
N_noise = List (Labels) .count (-1)
Print (F "Number of groups: {n_clusters}))
Print (F "noise points: {n_noise}"))
``

## Hierarchical (AGLOMERATIVE)

`python
# Pyramid assembly
clustering = clusteringsystem ()
Labels = clustering.fit_predict (
DF,
n_clusters = 3,
algorithm = 'Aglomeageive'
))

# features:
# - It builds a hierarchical sequence of groups
# - Dendrogram tree
# - It does not need to determine the number of groups in advance
# - Slow with big data
``

## Special Clustering

`python
# Sifer Collection (for unconventional groups)
clustering = clusteringsystem ()
Labels = clustering.fit_predict (
DF,
n_clusters = 3,
Algorithm = 'Special
))

# features:
# - Excellent for complex groups
# - It uses the theory of graphics
# - Slow with big data
# - It gives good results with non -written data
``

## Gaussian Mixture

`python
# Gaous mixture (possibility)
clustering = clusteringsystem ()
Labels = clustering.fit_predict (
DF,
n_clusters = 3,
Algorithm = 'Gusian_Mixture'
))

# Get the possibilities
ProBILITIS = clustering.predict_proba (DF)
Print ("The Possibilities for Groups:")
Print (probabilites (: 5))

# features:
# - It gives possibilities for belonging
# - Flexible in the forms of groups
# - A full probability model
# - It needs accurate transactions
``

## Evaluation of assembly quality

### Evaluation measures

`python
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 3, algorithm = 'kmeans')

# 1. Silhouette Score
# Values ​​from -1 to 1, higher = better
Print (F "Siluit: Clustering.silhouette_score :.4f}))

# 2. Calinski-Harabasz Index
# Top = Better
Print (F "Calinski-Harabasz: {Clustering.calinski_harabasz: .4f})

# 3. Davies-Bouldin Index
# Less = Better
Print (F "Davies-Bouldin: {clustering.davies_bouldin: .4f}))
``

### Compare algorithms

`python
From Mltools Import Clusteringsystem
Import Pandas as pd

# Create data
From Sklearn.datasets Import Make_blobs
X, _ = make_blobs (n_samples = 400, n_features = 4, center = 3, random_state = 42)
DF = pd.dataframe (x)

Algorithms = ['Kmeans', 'Aglomeageive', 'Spectral', 'Gaussian_Mixture']
Results = {}

Print (Comparison of algorithms: ")
Print (-" * 60)

For Algo in Algorithms:
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 3, algorithm = algo)

Results [algo] =
'silhouette': clustering.silhouette_score,
'Calinski': Clustering.calinski_harabasz,
'Davies': clustering.davies_bouldin
}}

Print (F "\ n {algo}:")
Print (F "Siluit: Clustering.silhouette_score :.4f}))
Print (F "Calinski: {Clustering.calinski_harabasz :.2F}))
Print (F "Davies: {Clustering.davies_bouldin :.4f}))

# Best algorithm by Siloette
Best_algo = Max (Results.items (), Key = Lambda X: x [1]
Print (F "\ n Best algorithm: {best_algo [0]}))
``

## Search for the optimum number of groups

### How to elbow (elbow)

`python
Import Matplotlib.PyPlot as PLT

clustering = clusteringsystem ()

# Test numbers of different groups
Scores = []
K_Range = Range (2, 11)

For K in K_Range:
Labels = clustering.fit_predict (DF, n_Clusters = K, algorithm = 'kmeans')
Scores.Apping (clustering.silhouette_score)

# Drawing results
Plt.figure (Figsize = (10, 6))
pl
PLT.XLABEL ('Number of groups')
PLT.YLALBEL ('Silwett')
PLT.Title ('Determining the Imported Cohers')
PLT.GRID (True)
PLT.SHOW ()

# The best number
Best_k = K_Range [scores.index (max (scores))]
Print (F "Best Class: {Best_K}")
``

### Automatic search

`python
# Automatic search for the best number
clustering = clusteringsystem ()
Labels, best_k = clustering.find_Optimal_clusters (
DF,
Algorithm = 'Kmeans',
min_clusters = 2,
max_clusters = 10
))

Print (F "Best Class: {Best_K}")
Print (F "Claus: {clustering.silhouette_score :.4f}))
``

## Add the assembly results for data

`python
# Assembly
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 3, algorithm = 'kmeans')

# Add groups to the original data
Df ['cluster'] = labels

# Groups Analysis
Print ("\ n The characteristics of each group:")
For cluster_id in rang (3):
cluster_data = df [df ['cluster'] == cluster_id]
Print (F "\ n Group {cluster_id}:")
Print (F "Number of Samples: {Len (cluster_data)}))
Print (F "Mediterranean:")
Print (cluster_data.mean ())
``

## Applied example: Customer assembly

`python
From Mltools Import Clusteringsystem, Dataprocessor
Import Pandas as pd

# Customer data (example)
DF = pd.dataframe ({
'Age': [25, 30, 22, 35, 28, 40, 45, 50, 23, 27],
'Income': [30000, 50,000, 25000, 60000, 45000, 80000, 90000, 100000, 28000, 40000],
'Spending': [200, 400, 150, 500, 350, 700, 800, 900, 180, 300]
}))

# Data processing (normalization)
Processor = DATAPROCESOR (DF)
Processor.preprocs ()

# Assembly
clustering = clusteringsystem ()
Labels = clustering.find_Optimal_clusters (
Processor.data,
Algorithm = 'Kmeans',
min_clusters = 2,
max_clusters = 5
))

# Add labels
DF ['SEGMENT'] = Labels [0]

# Slide analysis
Print (\ n Customer Slices Analysis: ")
For Segment in Range (Max (Labels [0]) + 1):
Segment_data = DF [DF [Segment '] == Segment]
Print (F "\ n Slide {Segment} ({Len (Segment_Data)} Customer):
Print (F "Average age: {Segment_data ['Age'].
Print (F "average income: {Segment_data ['Income']. Mean (): 0f}))
Print (F "average spending: {Segment_data ['Spending'] Mean (): 0f}))
``

## Tips for choosing the appropriate algorithm

### according to data

`python
# Spherical data equal size
Algorithm = 'Kmeans'

# Data with varying densities
algorithm = 'dbscan'

# Data with complex forms
Algorithm = 'Special

# A need for belonging to belonging
Algorithm = 'Gusian_Mixture'

# Hygarian analysis
algorithm = 'Aglomeageive'
``

### by size

`python
# Small data (<10)
# All algorithms are suitable

# Medium data (1000 - 10,000)
Algorithms = ['Kmeans', 'DBSCAN', 'AGLOMERIVE']

# Great Data (> 10,000)
Algorithms = ['Kmeans'] # The fastest
``

## Treating common errors

### Error: The number of groups is larger than samples

`python
# Make sure that n_clusters <n_samples
n_samples = Len (DF)
N_clusters = min (5, n_samples - 1)

clustering = clusteringsystem ()
Labels = clustering.fit_predict (DF, n_Clusters = n_clusters, algorithm = 'kmeans')
``

### Error: DBSCAN does not find groups

`python
# Set EPS and min_samples transactions
clustering = clusteringsystem ()

# Try different values
For Eps in [0.3, 0.5, 1.0, 2.0]:
Labels = clustering.fit_predict (df, algorithm = 'dbscan', Eps = Eps)
N_Clusters = Len (Set (Labels)) - (1 IF -1 in Labels Else 0)
Print (F "Eps = {EPS}: {n_clusters} sets))
``

## An advanced comprehensive example

`python
From Mltools Import Clusteringsystem, Dataprocessor, Dataexplorer
From Sklearn.datasets Import Make_blobs
Import Pandas as pd

# 1. Create complex data
X, _ = make_blobs (n_samples = 600, n_features = 6, center = 4,
cluster_std = 1.5, random_state = 42)
Df = pd.dataframe (x, columns = [f'Feeature_ {i} 'for i in rang (x.shape [1])])

Print ("=" * 60)
Print (Advanced Collection Analysis))
Print ("=" * 60)

# 2. Explore first
Explorer = Dataexplorer (DF)
Summary = Explorer.GET_SUMMARY_STISTICS ()
Print (F "\ n Data size: {df.shape}))

# 3. Data processing
Processor = DATAPROCESOR (DF)
Processor.preprocs ()

# 4. Search for the best number of groups
clustering = clusteringsystem ()
Labels, best_k = clustering.find_Optimal_clusters (
Processor.data,
Algorithm = 'Kmeans',
min_clusters = 2,
max_clusters = 8
))

Print (F "\ n The best number of groups: {best_k}))
Print (F "Claus: {clustering.silhouette_score :.4f}))

# 5. Comparison of algorithms
Print (\ n comparing algorithms: ")
For Algo in [Kmeans', 'AGLOMORATIVE', 'Gusian_Mixture']:
C = clusteringsystem ()
L = c
Print (F "{algo: 20s}: {C.silhouette_score: .4f}))

# 6. Collection analysis
Df ['cluster'] = labels
Print (\ n sampling: ")
Print (DF ['Cluster']. Value_counts ().

Print (\ n " + =" * 60)
Print ("The analysis is successfully completed!")
Print ("=" * 60)
``

---

** Previous: ** [Classification forms] (04_ Classification.MD) | ** Next: ** [Models Evaluation] (06_ Evaluation.MD)
