# Data processing

## Overview

Data processing is the first and most important step in any automatic learning project. The library provides the 'Dataprocessor' category that deals with all the tasks of processing intelligently and easily.

## Download data

### From different files

`python
From Mltools Import Dataprocessor

# From the CSV file
Processor = dataprocessor ('data.csv', target_column = 'target')

# From Excel file
Processor = dataprocessor ('data.xlsx', target_column = 'target')

# From Json file
Processor = dataprocessor ('data.json', target_column = 'target')

# From Parquet File
Processor = dataprocessor ('data.parquet', target_column = 'target')
``

### From Dataframe directly

`python
Import Pandas as pd

# Create Dataframe
DF = pd.dataframe ({
'Age': [25, 30, 35, 40],
'salary': [50000, 60000, 70000, 80000],
'City': ['Cairo', 'Riyadh', 'Dubai', 'Beirut'],
'Beed': [0, 1, 1, 0]
}))

# Create a processor
Processor = Dataprocessor (DF, Target_Column = 'Beed'))
``

## Initial data analysis

`python
# Automatic data analysis
Processor.aanlyze_data ()

# Will be shown:
# - Data shape (number of rows and columns)
# - Types of features (digital, factional, text, dates)
# - The number of lost values
# - basic statistics
``

## Data processing

### Comprehensive automatic treatment

`python
# Comprehensive processing with smart virtual settings
Processor.preprocs ()

# This does:
# 1. Treating lost values
# 2. Convert factional data into numbers
# 3. Normalization of digital data
# 4. Treating abnormal values
# 5. Choose important features
``

### Specialized treatment

`python
From Mltools Import Config

# Create dedicated settings
Config = Config ()

# Customize the treatment of lost values
con

# Customize normalization
con

# Allocating the treatment of abnormal values
Config.preprocssing ['Remove_utliers'] = True
con

# Use custom settings
Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()
``

## Treating lost values

### available strategies

`python
Config = Config ()

# 1. Mediterranean packing (for digital columns)
con

# 2. Plash Packing (Better with abnormal data)
con

# 3. Mobilization is the most frequent value
con

# 4. Packing using KNN (smart and accurate)
con

# 5. Delete rows containing missing values
con

# 6. Smart (choose the most appropriate way)
Config.preprocssing [handle_missing '] =' smart ' # default
``

### Practical example

`python
Import Pandas as pd
Import Numby as NP

# Create data with missing values
DF = pd.dataframe ({
'Age': [25, np.nan, 35, 40, np.nan],
'salary': [50000, 60000, np.nan, 80000, 90000],
'City': ['Cairo', 'Riyadh', none, 'Beirut', 'Dubai'],
'target': [0, 1, 1, 0, 1]
}))

Print ("Before Treatment:")
Print (df.isnull (). Sum ())

# Treating lost values
Processor = dataprocessor (DF, target_column = 'target')
Processor.preprocs ()

Print (\ n after treatment:)
Print ("All lost values ​​✓")
``

## Converting factional data

### Automatic transformation

`python
# The library discovers and turns the columns automatically
DF = pd.dataframe ({
'City': ['Cairo', 'Riyadh', 'Dubai', 'Cairo'],
'genre': [male ',' female ',' male ',' female '],
'Age': [25, 30, 35, 40],
'target': [0, 1, 1, 0]
}))

Processor = dataprocessor (DF, target_column = 'target')
Processor.preprocs ()
# City and Gender will be converted to numbers automatically
``

### Custom conversion

`python
Config = Config ()

# Use Label Encoding (for dual or arrangement columns)
con

# Use One-Hot Encoding (for multi-valuable columns)
con

# Smart automatic (choosing the most appropriate)
con
``

## Normalization of data

### Types of normalization available

`python
Config = Config ()

# 1. Standard Scale (Intermediate = 0, Deviation = 1)
con

# 2. Robust Scale (resistant to anomalous values) - recommended
con

# 3. Minmax Scale (Values ​​between 0 and 1)
con

# 4. Automatic smart (chooses the most appropriate by data)
con
``

### A comparative example

`python
Import Pandas as pd

# Data before normalization
DF = pd.dataframe ({
'Age': [20, 25, 30, 35, 40, 100], # Notice anomalous value 100
'salary': [30000, 40000, 50000, 60000, 70000, 200000],
'target': [0, 0, 1, 1, 1, 0]
}))

# Robust Normalization (Better for abnormal data)
Config = Config ()
con

Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()
``

## Treating abnormal values

`python
Config = Config ()

# Activating the treatment of abnormal values
Config.preprocssing ['Remove_utliers'] = True

# Determine the proportion of acceptable anomalous values ​​(2% virtual)
con

Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()
``

### How to treat abnormal values?

`python
# The library uses IQR (interquartile rang) method
# 1. The first spring (Q1) and the third spring (Q3) is calculated
# 2. IQR = Q3 - Q1
# 3. Values ​​outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] is considered anomalous
# 4. It is treated with compensation or deletion according to the settings
``

## Data division

### Basic division

`python
# Division into training and testing (80/20 hypothetical)
X_train, x_test, y_train, y_test = processor.split_data ()

Print (F Training Data: {x_train.shape}))
Print (F Test Data: {x_Test.shape}))
``

### Divide dedicated

`python
Config = Config ()

# Determine the percentage of test data
Config.splitting ['Test_Size'] = 0.3 # 30% for the test

# Activating the class division (to maintain the distribution of categories)
Config.splitting ['Stratify'] = True

# Activating random mixture
Config.splitting ['Shuffle'] = True

Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()
X_train, x_test, y_train, y_test = processor.split_data ()
``

## Choose features

`python
Config = Config ()

# Activating the selection of important features
Config.preprocsesing [Feature_Selection '] =' Comprehesives'

# Or specify the number of features
con

Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()
``

## Improving memory

`python
# The library improves memory use automatically
Processor = Dataprocessor ('Large_data.csv', Target_Column = 'target')

# Improving data types to reduce memory
Processor.Optimize_memory ()

# Display the memory used
Memory_MB = Processor.Data.MMory_usage (Deep = True) .SUM () / 1024 ** 2
Print (F "Memory Used: {Memory_MB: .2F} MB")
``

## A comprehensive example

`python
From Mltools Import Dataprocessor, Config
Import Pandas as pd

# Create complex data
DF = pd.dataframe ({
'Age': [25, none, 35, 40, 200], # missing value + anomalous value
'salary': [50000, 60000, none, 80000, 90000],
'City': ['Cairo', 'Riyadh', 'Dubai', none, 'Beirut],
'Experience': [2, 5, 7, 10, 15],
'target': [0, 1, 1, 0, 1]
}))

Print ("original data:")
Print (DF)
Print (F "missing values: {df.isnull (). Sum (). Sum ()}))

# Specialized comprehensive treatment
Config = Config ()
con
con
Config.preprocssing ['Remove_utliers'] = True
con

Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()

Print ("\ n✓ successfully treated")
Print (F "Data after processing: {Processor.data.shape}))

# Data division
X_train, x_test, y_train, y_test = processor.split_data ()
Print (F "\ n Training: {x_train.shape}, test: {x_test.shape}))
``

---

** Previous: ** [Quick Start] (02_ Quick_start.md) | ** Next: ** [Classification forms] (04_ Classification.MD)
