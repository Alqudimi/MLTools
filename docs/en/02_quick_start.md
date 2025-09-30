# Quick Starting Guide

## Your first example with mltools

This guide will take you step by step to build the first automatic learning model using Mltools.

## A simple example of classification

### Step 1: Importing libraries

`python
From Mltools Import Dataprocessor, Classifier, Modevaluator
Import Pandas as pd
From Sklearn.datasets Import Make_classification
``

### Step 2: Data Equipment

`python
# Create experimental data
X, y = make_classification (n_samples = 1000, n_features = 20,
n_informative = 15, random_state = 42)

# Transfer to Dataframe
Df = pd.dataframe (x, columns = [f'Feeature_ {i} 'for i in rang (x.shape [1])])
Df ['target'] = y

Print (F "Data Figure: {DF.SHAPE}))
``

### Step 3: Data processing

`python
# Create a data processor
Processor = dataprocessor (DF, target_column = 'target')

# Data processing automatically
Processor.preprocs ()

# Divide the data into training and test
X_train, x_test, y_train, y_test = processor.split_data ()

Print (F Training Data: {x_train.shape}))
Print (F Test Data: {x_Test.shape}))
``

### Step 4: Training the model

`python
# Create a workbook
Classifier = classifier ()

# Training multiple models
Classifier.fit (
X_train, y_train,
Models = [RandomForest ',' Logisticregression '],
Tune_hyperparameters = False # Fast experience
))

# View results
Results = classifier. steet_results ()
For Model_Name, Score in Results.items ():
Print (F "" Model_Name ": {Score: .4F}))

Print (F "Best Model: {Classifier.best_model_Name}))
``

### Step 5: prediction and evaluation

`python
# Prediction
PREDITIONS = Classifier.predict (x_test)

# Performance evaluation
Evaluator = Modlevaltuator ()
Results = evalurat.evaluate_classification (y_test, predictions)

# View results
Print (\ n Rating Results: ")
For Metric, Value in Results.items ():
If Metric Not in ['confusion_matrix', 'Classification_Port']:
Print (F "{Metric}: {Value: .4F}))
``

## Full example in one file

`python
"" ""
A complete example of classification using mltools
"" ""

From Mltools Import Dataprocessor, Classifier, Modevaluator, Config
Import Pandas as pd
From Sklearn.datasets Import Make_classification

Def Main ():
Print ("=" * 60)
Print ("Simple Example of Mltools")
Print ("=" * 60)

# 1. Create experimental data
Print ("\ n1. Create data ...")
X, y = make_classification (n_samples = 500, n_features = 15,
n_informative = 10, random_state = 42)
Df = pd.dataframe (x, columns = [f'Feeature_ {i} 'for i in rang (x.shape [1])])
Df ['target'] = y
Print (F "DF.SHAPE [0]} sample {df.shape [1] -1} feature)

# 2. Data processing
Print (\ n2. Data processing ... ")
Processor = dataprocessor (DF, target_column = 'target')
Processor.preprocs ()
X_train, x_test, y_train, y_test = processor.split_data ()
Print (F Training: {Len (x_train)} sample))
Print (F Test: {Len (x_test)} sample))

# 3. Training the model
Print ("\ n3. Training the form ...")
Classifier = classifier ()
Classifier.fit (x_train, y_train,
Models = [RandomForest '],
Tune_hyperparameters = FALSE)
Print (F "Training Successful")

# 4. Evaluation
Print ("\ n4. Form ...")
PREDITIONS = Classifier.predict (x_test)
Evaluator = Modlevaltuator ()
Results = evalurat.evaluate_classification (y_test, predictions)

Print (F "\ n Resolution: {Results [account]: 4f}))
Print (F "Precision: {Results [Precision ']: 4F}))
Print (F "Recall: {Results ['Recall']: 4F}))
Print (F "F1 Score: {Results ['F1'] :. 4F}))

Print (\ n " + =" * 60)
Print ("The example is successfully completed!")
Print ("=" * 60)

If ___Name__ == "__main__":
Main ()
``

## A simple example of assembly

`python
"" ""
A simple example of assembly using mltools
"" ""

From Mltools Import Clusteringsystem
Import Pandas as pd
From Sklearn.datasets Import Make_blobs

# 1. Create data
X, _ = make_blobs (n_samples = 300, n_features = 4, center = 3, random_state = 42)
Df = pd.dataframe (x, columns = [f'Feeature_ {i} 'for i in rang (x.shape [1])])

# 2. Assembly
clustering = clusteringsystem ()
Labels = clustering.fit_predict (df, n_Clusters = 3, algorithm = 'kmeans')

# 3. View results
Print (F "Number of groups: {LEN (Set (Labels)))))
Print (F "Distribution of Samples: {PD.SERIES (Labels).
Print (F "Celustering.silhouette_score :.4f}))
``

## Tips to start

### 1. Start simple
- Use small data for experience first
Try one model before comparing several models
Do not activate the transactions at the beginning

### 2. Recipe the logs (logs)
Logs/`
`python
# You can see the processing details in the records
# See .Log files in Logs
``

### 3. Use default settings
`python
# The library comes with virtual smart settings
Processor = dataprocessor (DF, target_column = 'target')
# No need to set transactions at the beginning
``

### 4. Try ready examples
`bash
# The library contains ready examples
Python Examples/Classification_ExAMPLE.PY
Python Examples/clustering_example.py
Python Examples/Full_PIPELINE_ExAMPLE.PY
``

## Common mistakes and solutions

### Error: Modlenotfounderror
** The solution: ** Make sure the library is installed
`bash
PIP install -E.
``

### Error: Data contains missing values
** The solution: ** The library is processing it automatically
`python
Processor = dataprocessor (DF, target_column = 'target')
Processor.preprocsss () # addresses lost values ​​automatically
``

### Error: The model takes a long time
** The solution: ** Stop setting transactions for the fast experiment
`python
Classifier.fit (x_train, y_train, tune_hyperparameters = False)
``

## The following steps

Now you have tried the library, you can:
1. Read [Data Processing Directory] (03_ Preprocessing.MD) Detailed
2. Explore [Classification Models] (04_ Classification.MD) various
3. Learn [Evaluation of Models] (06_ Evaluation.MD) advanced
4. Review [Advanced Examples] (09_ Advanced_Examples.MD)

---

** Previous: ** [Introduction and Installation] (01_ Intduction.MD) | ** Next: ** [Data processing] (03_ Preprocessing.MD)
