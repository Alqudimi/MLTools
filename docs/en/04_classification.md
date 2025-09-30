# Classification forms

## Overview

The mltools library provides the `Classifier 'category that allows you to use 9 different classification algorithms with the ability to automatically adjust transactions and compare the results.

## available algorithms

1. ** RandomForest ** - RAM (recommended)
2.
3. ** Adaboost ** - Adaptive promotion
4. ** ExtraRES ** - Additional trees
5. ** Logisticregress
6.
7. ** Knn ** - The closest neighbors
8. ** Decisiontree ** - Decision Tree
9.

## Fast start

### Training one model

`python
From Mltools Import Classifier

# Create a workbook
Classifier = classifier ()

# Training one model
Classifier.fit (x_train, y_train, models = [RandomForest '])

# Prediction
PREDITIONS = Classifier.predict (x_test)
``

### Training and comparing multiple models

`python
# Training several models
Classifier = classifier ()
Classifier.fit (
X_train, y_train,
Models = [RandomForest ',' Logisticregress', 'SVM']
))

# View the results of the comparison
Results = classifier. steet_results ()
For Model_Name, Score in Results.items ():
Print (F "" Model_Name ": {Score: .4F}))

# Best Model
Print (F "\ n The Best Model: {Classifier.best_model_Name}))
Print (F "Best degree: {Classifier.best_score: .4f}))
``

## Adjustment of automatic transactions

### Activation and suspension

`python
# Without adjusting transactions (fast)
Classifier.fit (
X_train, y_train,
Models = [RandomForest '],
tune_hyperparameters = FALSE
))

# With adjusting transactions (slower but better)
Classifier.fit (
X_train, y_train,
Models = [RandomForest '],
tune_hyperparameters = true
))
``

### Search methods

`python
From Mltools Import Config

Config = Config ()

# GridSEARCH - Comprehensive Research (Slow but Demand)
Config.modeling [SEARCH_METHOD ']

# Randomsearch - RAM (faster)
Config.modeling [Search_method '] =' Random '

Classifier = Classifier (Config = Config)
``

## Cross-Validation

`python
Config = Config ()

# Folds
con

# Overly verification type
Config.splitting ['CV_strategy'] = 'Stratified' # maintains the distribution of categories

Classifier = Classifier (Config = Config)
Classifier.fit (x_train, y_train, models = [RandomForest '])

# View CV results
Print (F "Average Class: {Classifier.cv_scores _ ['RandomForest'].
Print (F Standard Devil: {Classifier.cv_scores _ [RandomForest '].
``

## Detailed examples for each algorithm

### 1. Random Forest

`python
# Better for complex problems and big data
Classifier = classifier ()
Classifier.fit (x_train, y_train, models = [RandomForest '])

# features:
# - High accuracy
# - He deals with non -written data
# - Resistant to excessive learning
# - It gives the importance of features
``

### 2. Logistic regression

`python
# Better for simple linear problems
Classifier = classifier ()
Classifier.fit (x_train, y_train, models = ['Logisticregression'])

# features:
# - Very fast
# - Easy to explain
# - It works well with written data
# - Little Resources
``

### 3. Support Vector Machine (SVM)

`python
# Better for medium -sized data and complex problems
Classifier = classifier ()
Classifier.fit (x_train, y_train, models = [svm '])

# features:
# - Effective in high -dimensional spaces
# - It works well with non -written data
# - Resistant to excessive learning
# - Slow with big data
``

### 4. Gradient Boosting

`python
# Better to the highest accurately possible
Classifier = classifier ()
Classifier.fit (x_train, y_train, models = [Gradientbooking '])

# features:
# - Very high accuracy
# - He deals with complex relationships
# - It requires accurate control of the transactions
# - relatively slow
``

### 5.

`python
# Better for small and simple data
Classifier = classifier ()
Classifier.fit (x_train, y_train, models = [knn '])

# features:
# - Simple and easy to understand
# - It does not need training
# - slow to predict
# - Sensation of the scale
``

## An example is a comprehensive comparison

`python
From Mltools Import Classifier, DATAPROCESOR
From Sklearn.datasets Import Make_classification
Import Pandas as pd

# 1. Create data
X, y = make_classification (n_samples = 1000, n_features = 20,
n_informative = 15, random_state = 42)
DF = pd.dataframe (x)
Df ['target'] = y

# 2. Data processing
Processor = dataprocessor (DF, target_column = 'target')
Processor.preprocs ()
X_train, x_test, y_train, y_test = processor.split_data ()

# 3. Training all models
Print ("Models Training ...")
Classifier = classifier ()
Classifier.fit (
X_train, y_train,
Models = [RandomForest ',' Logisticregress', 'SVM',
'Gradientoboosting', 'knn'],
Tune_hyperparameters = False # Fast comparison
))

# 4. View results
Print (\ n Comparison Results: ")
Print (-" * 50)
Results = classifier. steet_results ()
For Model_Name, Score in Sorted (Results.items (),
Key = Lambda x: x [1],
Reverse = True):
Print (F "{Model_Name: 20S}: {Score :.4F}))

Print (-" * 50)
Print (F "Best Model: {Classifier.best_model_Name}))
Print (F "Best degree: {Classifier.best_score: .4f}))
``

## predicting the possibilities of categories

`python
# Prediction of the category
PREDITIONS = Classifier.predict (x_test)
Print (Expected Categories: "Predgesies [: 5])

# Predicting Possibilities
ProBILITIS = classifier.predict_proba (x_test)
Print ("Possibilities:", ProBILITIES [: 5])
``

## Save and restore models

`python
From mltools.utils Import Save_mode, load_model

# Save the form
Save_model (classifier.best_model, 'My_Model.pkl')
Print ("Form ✓")

# Restore the form
Loaded_model = load_model ('My_model.pkl')
Predgests = loaded_model.predict (x_test)
Print (“Form and Used ✓”)
``

## Extracting the importance of features

`python
# For models that support the importance of features
If haastr (classifier.best_model, 'featur_importances_)):
Importances = classifier.best_model.feature_importances_

# Create Dataframe for importance
Feature_imp = pd.dataframe ({
'Feature': Range (Len (Importances)),
'Importance': Importances
}).

Print (\ n The 5 most important features: ")
Print (Feature_imp.HEAD ())
``

## Advanced settings

`python
From Mltools Import Config

Config = Config ()

# The number of parallel treatment operations
config.n_jobs = 4 # -1 to use all processors

# Evaluation scale
con

# The number of repetitions in Randomsearch
config.modeling ['n_iteer'] = 50

# The maximum time for each model (seconds)
Config.modeling [Timeout_per_Model ']

Classifier = Classifier (Config = Config)
``

## Tips for choosing the right form

### by data size

`python
# Small data (<1000 samples)
Models = ['Logisticregression', 'KNN', 'DecisionTree']

# Medium data (1000 - 100,000 samples)
Models = [RandomForest ',' SVM ',' Logisticregression ']

# Big data (> 100,000 samples)
Models = ['Logisticregression', 'RandomForest']
``

### according to the type of problem

`python
# Simple linear problem
Models = ['Logisticregression']

# A complex, non -written problem
Models = [RandomForest ',' GradientBoSting ',' SVM ']

# There is a very high accuracy
Models = [GradientBoosting ',' RandomForest ']

# I need a high speed
Models = ['Logisticregression', 'DecisionTree']
``

## A full advanced example

`python
From Mltools Import Classifier, Modelvaltuator, Config
From Sklearn.datasets Import Load_breast_cancer
Import Pandas as pd

# Download real data
Data = load_breast_cancer ()
X, y = data.data, data.target

# Data division
From Sklearn.model_Selection Import Train_Test_Split
X_train, x_test, y_train, y_test = train_test_split (
X, y, test_size = 0.2, random_state = 42
))

# Custom settings
Config = Config ()
config.n_jobs = -1
Config.modeling ['scoring']

# Training and comparison
Classifier = Classifier (Config = Config)
Classifier.fit (
X_train, y_train,
Models = [RandomForest ',' Logisticregress', 'SVM'],
tune_hyperparameters = true # transactions
))

# Detailed evaluation
PREDITIONS = Classifier.predict (x_test)
Evaluator = Modlevaltuator ()
Results = evalurat.evaluate_classification (y_test, predictions)

Print (\ n final results: ")
Print (F "Best Model: {Classifier.best_model_Name}))
Print (F "accuracy: {results ['accountance']: 4f}))
Print (F "F1 Score: {Results ['F1'] :. 4F}))
Print (F "ROC-AUC: {RESULTS [ROC_AUC ']: 4F}))
``

---

** Previous: ** [Data processing] (03_ Preprocessing.MD) | ** Next: ** [Assembly forms] (05_ clustering.md)
