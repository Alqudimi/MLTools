# Explore data

## Overview

Data Explore (EDA - Expluratory Data Analysis) is an essential step to understand your data before building models. The Mltools Library provides the 'Dataexplorer' category to facilitate this process.

## Fast start

`python
From Mltools Import Dataexplorer
Import Pandas as pd

# Create data
DF = pd.dataframe ({
'Age': [25, 30, 35, 40, 45, 50],
'salary': [50000, 60000, 70000, 80000, 90000, 100000],
'Experience': [2, 5, 7, 10, 12, 15]
}))

# Create a data explorer
Explorer = Dataexplorer (DF)

# Get a comprehensive summary
Summary = Explorer.GET_SUMMARY_STISTICS ()
Print (Summary)
``

## Descriptive statistics

### Comprehensive Statistical Summary

`python
# Detailed statistics for each column
Summary = Explorer.GET_SUMMARY_STISTICS ()

# It includes:
# - Count: Number of values
# - Mean: Mediterranean
# - STD: Standard Devil
# - Min: The smallest value
# - 25%: First Spring
# - 50%: Mediator
# - 75%: The third spring
# - Max: The largest value
# - Missing: The number of lost values
# - Missing_percent: The percentage of lost values

Print (Summary)
``

### Custom statistics

`python
# Specific statistics
Stats = {
'The Mediterranean': DF.MEAN (),
'Al -Waseet': DF.Median (),
'Deviation': df.std (),
'Younger': DF.min (),
'The Great': DF.MAX ()
}}

For stat_name, values ​​in stats.items ():
Print (F "\ n {stat_name}:")
Print (Values)
``

## Analysis of lost values

`python
Import Numby as NP

# Create data with missing values
DF = pd.dataframe ({
'Age': [25, np.nan, 35, 40, np.nan],
'salary': [50000, 60000, np.nan, 80000, 90000],
'City': ['Cairo', 'Riyadh', none, 'Beirut', 'Dubai']
}))

Explorer = Dataexplorer (DF)

# Analysis of lost values
Print (Experience lost values: ")
Print (F "Total lost values: {df.isnulll (). Sum (). Sum ()}))
Print (f "\ n per column:")
Print (df.isnull (). Sum ())
Print (F "\ n percentage:")
Print ((df.isnull). SUM () / LEN (DF) * 100).
``

## Categories Analysis

### Correctional matrix

`python
# Calculation of the link between digital columns
Correlation = Explorer. steet_correlation_matrix ()

Print (Correctional Cross: ")
Print (Correlation)

# Values ​​from -1 to 1:
# 1.0: A complete positive connection
# 0.0: There is no connection
# -1.0: a complete negative connection
``

### Drawing the link matrix

`python
Import Matplotlib.PyPlot as PLT
Import Seaborn as SNS

# Drawing a thermal map for the link
PLT.figure (Figsize = (10, 8))
SNS.HEATMAP (Correlation, Annot = True, CMAP = 'Coolwarm',
center = 0, fmt = '.
PLT.Title ('Crusher))
PLT.Tight_Layout ()
PLT.SHOW ()
``

### Find the most powerful links

`python
# Search for strong links
Def Find_strong_correles (corr_matrix, Thresthold = 0.7):
Strong_corr = []

For I in Range (Len (Corr_Matrix)):
For J in Range (I+1, LEN (corr_matrix)):
If Abs (corr_matrix.iloc [I, J])> Thresthold:
Strong_corr.app ({
'Var1': Corr_Matrix.INDEX [I],
'Var2': Corr_Matrix.columns [J],
'Correlation': Corr_Matrix.iloc [I, J]
}))

RTURN PD.DATAFRAME (Strong_corr)

Correlation = Explorer. steet_correlation_matrix ()
Strong = Find_strong_correlands (Correlation, Threshold = 0.7)
Print (Strong Connections: ")
Print (Strong)
``

## Distribution analysis

### Distribution of one variable

`python
Import Matplotlib.PyPlot as PLT

# Distribution drawing
Column = 'Age'
Plt.figure (Figsize = (10, 6))
pl
PLT.XLABEL (COLUMN)
Plt.ylabel ('Repetition')
PLT.Title (F 'Distribution {COLUMN}))
PLT.GRID (True, Alpha = 0.3)
PLT.SHOW ()

# Distribution Statistics
Print (F "\ n Statistics {COLUMN}:")
Print (F “Central: {DF [COLUMN] .MEAN () :. 2F}))
Print (F "{DF [COLUMN] .Median (): 2F}))
Print (F "Devil: {DF [COLUMN] .std (): 2f}))
Print (F "twisting: {DF [COLUMN].
``

### Dx Plot

`python
# Box and Lines (Box Plot)
Plt.figure (Figsize = (10, 6))
DF.BOXPLOT (COLUMN = [Age ',' Salary ',' Experience '])
Plt.ylabel ('Value')
PLT.Title ('Distribution of Variables')
PLT.XTICKS (Rotation = 45)
PLT.GRID (True, Alpha = 0.3)
PLT.Tight_Layout ()
PLT.SHOW ()
``

## Graphics

### Scatter Plot Drawing

`python
# The relationship between two variables
Plt.figure (Figsize = (10, 6))
PLT.SCATTER (DF ['Experience'], DF [Salary '], Alpha = 0.6)
PLT.XLABEL ('Years of Experience')
Plt.ylabel ('salary')
PLT.Title ('The Relationship between Experience and Salary')
PLT.GRID (True, Alpha = 0.3)
PLT.SHOW ()
``

### Matif scattered fees

`python
# Drawing relationships between all variables
pd.plotting.scatter_matrix (DF, Figsize = (12, 12),
Diagonal = 'Hist', alpha = 0.6)
PLT.Tight_Layout ()
PLT.SHOW ()
``

### Pair Plot fees

`python
Import Seaborn as SNS

# Advanced drawing using Seaborn
SNS.Pairplot (DF, Diag_Kind = 'Kde', Corner = True)
PLT.Tight_Layout ()
PLT.SHOW ()
``

## Analysis of factional variables

`python
# Data with factional variables
Df_cat = pd.dataframe ({
'City': [Cairo ',' Riyadh ',' Dubai ',' Cairo ',' Riyadh ',
'Beirut', 'Dubai', 'Cairo'],
'gender': [male ',' female ',' male ',' female ',' male ',' female ',' male ',' female '],
'Beed': [1, 0, 1, 1, 0, 1, 1, 0]
}))

# Repeating values
Print (City Distribution: ")
Print (DF_CAT ['City']. Value_counts ())

# Graph
DF_Cat ['City']. Value_counts ().
PLT.XLABEL ('City')
Plt.ylabel ('Issue')
PLT.Title ('sampling by the city')
PLT.XTICKS (Rotation = 45)
PLT.Tight_Layout ()
PLT.SHOW ()
``

## Analysis of cross relationships

`python
# Power schedule
Crossstab = pd.crossstab (df_cat ['city'], df_cat ['busht'])
Print ("District Table:")
Print (Crosstab)

# Drawing the Qataba table
CrosStab.plot (Kind = 'Bar', Stacked = True)
PLT.XLABEL ('City')
Plt.ylabel ('Issue')
PLT.Title ('The Relationship between the City and the Purchase')
PLT.LEGEND ('' Don't buy ',' Buy ''))
PLT.XTICKS (Rotation = 45)
PLT.Tight_Layout ()
PLT.SHOW ()
``

## Discovering abnormal values

### IQR method

`python
Def Find_utliers_IQR (Data, Column):
Q1 = Data [COLUMN] .quantile (0.25)
Q3 = Data [COLUMN] .quantile (0.75)
IQR = Q3 - Q1

Lower_bound = Q1 - 1.5 * IQR
Upper_bound = Q3 + 1.5 * IQR

Outliers = Data ((DATA [COLUMN] <LOWER_BOUND) |
(Data [COLUMN]> Upper_Bound)]

RTURN Outliers, LOWER_BOUND, Upper_Bound

# Discovering anomalous values
Outliers, LOWER, Upper = Find_utliers_IQR (DF, 'Salary')
Print (F "Natural Values ​​District: [{LOWER: 0f}, {Upper: 0f}])
Print (F "The Number of anomalous Values: {Len (Outliers)}))
If Len (Outliers)> 0:
Print ("Anomalous Values:")
Print (Outliers)
``

### How to

`python
From Scipy Import Stats

Def Find_utliers_zscore (data, color, Thresthold = 3):
Z_scores = np.abs (stats.zscore (data [column] .dropna ()))
Outliers = Data [Z_scores> Threshold]
Return Outliers

Outliers = Find_utliers_zscore (DF, 'Salary', Threshold = 3)
Print (F "Z-SCORE): {Len (Outliers)}))
``

## A comprehensive exploratory report

`python
From Mltools Import Dataexplorer
Import Pandas as pd

Def ComprehenSive_eda (DF):
“A comprehensive exploratory report”

Print ("=" * 70)
Print ("Comprehensive Data Explore")
Print ("=" * 70)

# 1. General Information
Print (\ n1. General Information:)
Print (F "Number of Grades: {LEN (DF)}))
Print (F "Number of columns: {Len (DF.COLUMNS)}))
Print (F “Memory used: {df.memory_usage (Deep = True) .SUM () / 1024 ** 2:.

# 2. Data types
Print (\ n2. Data types:)
Print (df.dtypes.value_counts ())

# 3. The lost values
Print (\ n3. Lost values: ")
Missing = df.isnull (). SUM ()
If missing.sum ()> 0:
Print (Missing [Missing> 0])
Else:
Print ("No Values ​​missing ✓")

# 4. Descriptive statistics
Print (\ n4. Descriptive statistics:))
Explorer = Dataexplorer (DF)
Summary = Explorer.GET_SUMMARY_STISTICS ()
Print (Summary)

# 5. Refined values
Duplicates = df.duplicated (). SUM ()
Print (F "\ n5. Repeated rows: {Duplicates}))

# 6. The unique values ​​of the class columns
Print ("\ n6. Unique values:")
For Colly in DF.Select_dtypes (Include = 'Object']).
Print (F "" {Col ": {DF [COL].

# 7. Strong connections
Numeric_cols = DF.SELECT_DTY The exams (inclide = [np.number]).
If Len (numeric_cols)> 1:
Print ("\ n7. Strong connections (> 0.7):")
Corr = exploer. steet_correlation_matrix ()
For I in Range (LEN (CORR)):
For J in Range (I+1, LEN (CORR)):
If Abs (corr.iloc [I, J])> 0.7:
Print (F "" Corr.index [I] "<-> {corr.columns [J]: {Corr.iloc [I, J]: 2F}))

Print (\ n " + =" * 70)
Print ("End of the report")
Print ("=" * 70)

# Use
Comprehensive_eda (DF)
``

## A complete applied example

`python
From Mltools Import Dataexplorer
From Sklearn.datasets Import Load_Iris
Import Pandas as pd
Import Matplotlib.PyPlot as PLT
Import Seaborn as SNS

# Download real data
Iris = load_iris ()
Df = pd.dataframe (Iris.data, columns = Iris.feature_names)
DF ['Species'] = Iris.target
DF ['Species_Name'] = DF ['Species'].

Print ("=" * 70)
Print ("IRIS Data")
Print ("=" * 70)

# 1. Overview
Print (\ n1. Overview:)
Print (DF.HEAD ())
Print (F "\ n Figure: {df.shape}))

# 2. Classical statistics
Print (\ n2. Descriptive statistics:))
Explorer = DATAEXPLERER (DF.DROP ([Species', 'Species_Name'], Axis = 1))
Summary = Explorer.GET_SUMMARY_STISTICS ()
Print (Summary)

# 3. Types distribution
Print (\ n3. Types distribution:)
Print (DF ['Species_Name']. Value_counts ())

# 4. The connections
Print (\ n4. Correctional matrix:))
Correlation = Explorer. steet_correlation_matrix ()
Print (Correlation)

# 5. graphs
Fig, axes = pl

# Histogram
DF ['Sepal LENGTH (CM)'].
Axes [0, 0].
Axes [0, 0].
Axes [0, 0] .Set_ylabel ('Repetition')

# Box Plot
DF.BOXPLOT (COLUMN = [Sepal Length (CM) ',' Sepal Width (CM) ',
'Petal Length (CM)', 'Petal Width (CM)'],
Ax = axes [0, 1])
Axes [0, 1].
Axes [0, 1].

# Scatter Plot
For Species in DF ['Species_Name']. Unique:
Species_data = DF [DF ['Species_Name'] == Species]
Axes [1, 0].
Species_data ['Petal LENGTH (CM)'],
Label = Species, Alpha = 0.6)
Axes [1, 0].
Axes [1, 0].
Axes [1, 0].
Axes [1, 0].
Axes [1, 0] .grid (True, Alpha = 0.3)

# Correlation Heatmap
SNS.HEATMAP (Correlation, Annot = True, CMAP = 'Coolwarm',
center = 0, fmt = '. 2F', ax = axes [1, 1])
Axes [1, 1].

PLT.Tight_Layout ()
PLT.SHOW ()

Print (\ n " + =" * 70)
Print ("Exploration!")
Print ("=" * 70)
``

## Tips for effective exploration

### 1. Start with a general view

`python
# Always start with these orders
Print (df.shape)
Print (df.info ())
Print (DF.DESCRIBE ())
Print (DF.HEAD ())
``

### 2. Check the lost values ​​first

`python
# Lost values ​​can affect the analysis
Missing = df.isnull (). SUM ()
If missing.sum ()> 0:
Print ("⚠️ There are missing values")
Print (Missing [Missing> 0])
``

### 3. Understand distributions

`python
# Distributions tell you a lot about data
Df.hist (Figsize = (15, 10), bins = 20)
PLT.Tight_Layout ()
PLT.SHOW ()
``

### 4. Look for relationships

`python
# The links reveal hidden relationships
Correlation = df.corr ()
SNS.HEATMAP (Correlation, Annot = True, CMAP = 'Coolwarm')
PLT.SHOW ()
``

### 5. Discover abnormal values

`python
Anomalous values ​​may affect the model
DF.Boxplot (Figsize = (15, 6))
PLT.XTICKS (Rotation = 45)
PLT.SHOW ()
``

---

** Previous: ** [Models Evaluation] (06_ Evaluation.MD) | ** Next: ** [Settings and Customization] (08_ Configuration.MD)
