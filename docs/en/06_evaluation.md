# Examples evaluation

## Overview

Form's evaluation is a crucial step to understand the performance of a machine learning model. MLTOOLS Library provides the `` modevaluator 'category for a comprehensive and detailed evaluation.

## Classification Measures

### Basic evaluation

`python
From Mltools Import Modelvaltuator

# Create a chapter
Evaluator = Modlevaltuator ()

# Classification evaluation
Results = evalurat.evaluate_classification (y_test, predictions)

# View all metrics
For Metric, Value in Results.items ():
If Metric Not in ['confusion_matrix', 'Classification_Port']:
Print (F "{Metric}: {Value: .4F}))
``

### available metrics

#### 1. Accuration (Accuration)

`python
# The correct prediction percentage of total predictions
Accuration = Results [Accocy ']
Print (F "accuracy: {accuracy: .4f}))

# When do you use it:
# - When the categories are balanced
# - When you want a simple general scale
``

#### 2. Precision (Precision)

`python
# From all that we predicted that it was positive, how positive was a positive?
Precision = Results ['Precision']
Print (F "Precision: {Precision :.4F}))

# When do you use it:
# - When you want to reduce the wrong positives
# - Example: Medical Diagnosis (we do not want a wrong diagnosis with a disease)
``

#### 3. Recall

`python
# From all actual positive cases, how much we discovered?
Recall = Results ['Recall']
Print (F "Recall: {Recall: .4F}))

# When do you use it:
# - When you want to reduce the wrong negatives (FALSE Negatives)
# - Example: Fraud Detection (We do not want to miss a fraud)
``

#### 4. F1 score

`python
# Average Agreement between Precision and Recall
F1 = Results ['F1']
Print (F "F1 Score: {F1: 4F}))

# When do you use it:
# - When you want a balance between Precision and Recall
# - With unbalanced data
``

#### 5. ROC-UC

`python
# Space under the ROC curve
ROC_AUC = RESULTS [ROC_AUC ']
Print (F "ROC-AUC: {ROC_AUC: .4F}))

# Interpretation:
# 0.5 = random (bad)
# 0.7-0.8 = acceptable
# 0.8-0.9 = Good
# 0.9-1.0 = excellent

# When do you use it:
# - To assess the model's ability to distinguish between categories
# - With the problems of the binary classification
``

## Confusion Matrix

`python
Import Pandas as pd

# Get confused matrix
CM = Results ['Confusion_matrix']
Print ("Confusion Matriph:")
Print (cm)

# Transforming a more beautiful table
cm_df = pd.dataframe (
CM,
Index = [F 'Actual {I}' For I in Range (Len (cm))],
Columns = [F 'expected {i}' for i in rang (Len (cm)))
))
Print (cm_df)
``

### They understand the confusion matrix

``
Expect 0 expected 1
I am 0 tn fp
I am 1 fn tp

TN = True Negative (Right negative)
FP = False Positive (wrong positive)
Fn = False NEGATIVE (wrong negative)
TP = True Positive (Right positive)
``

### An example is an illustration

`python
From Mltools Import Modelvaltuator
Import Numby as NP

# Perfect predictions
Y_true = np.array ([0, 0, 1, 1, 0, 1, 1, 0])
Y_pred = np.array ([0, 0, 1, 1, 0, 1, 1, 0])

Evaluator = Modlevaltuator ()
Results = evalurat.evaluate_classification (y_true, y_pred)

Print ("perfect model:")
Print (F "Resolution: Results [accounts']: 4f})) # 1.0
Print (F "F1: {Results ['F1']: 4f})) # 1.0

# Pads
y_pred_bad = np.array ([1, 1, 0, 0, 1, 0, 1])
Results_bad = evalurator.evaluate_classification (y_true, y_pred_bad)

Print (\ n bad form:)
Print (F "Resolution: Results_BAD
Print (F "F1: {Results_BAD ['F1'] :. 4F})) # 0.0
``

## Detailed classification report

`python
# A comprehensive report for each category
Report = Results ['Classification_report']
Print (\ n Category Report:)
Print (Report)

# Show to each category:
# - Precision
# - Recall
# - F1 -SCORE
# - Support (the number of samples)
``

## Detail

`python
# For the problems of slope
Results = evalurat.evaluate_regression (y_test, predictions)

Print (“Metrocity of slope:”)
Print (F "Mse: {Results ['Mse']: 4F})) # Mean Squared Error
Print (F "RMSE: {Results ['Rmse']: 4F})) # Root Mean Squared Error
Print (F "MAE: {Results ['MAE']: 4F})) # Mean Absolute Error
Print (F "R²: {Results ['R2']: 4f})) # R-Squared
Print (F "MAPE: {Results ['MAPE']: 4F})) # Mean Absolute Percentage Error
``

### Understanding the scales of slope

`python
# Mse - average box of error
# Higher = worse, 0 = perfect
# Very sensitive to abnormal values

# RMSE - Average Box Root
# In the same original data unit
# Easy Interpretation

# MAE - Average of absolute error
# Less sensitive to abnormal values ​​from MSE
# Easy to understand

# R subs.
# From 0 to 1, higher = better
# 1.0 = perfect prediction
# 0.0 = with the same quality of the average

# MAPE - The average percentage of absolute error
# Celsius, lower = better
# Easy Interpretation (for example 5% error)
``

## Compare multiple models

`python
From Mltools Import Classifier, Modlevaltuator
Import Pandas as pd

# Training multiple models
Classifier = classifier ()
Classifier.fit (x_train, y_train,
Models = [RandomForest ',' Logisticregress', 'SVM'])

# Evaluation of each model
Evaluator = Modlevaltuator ()
Comparison = []

For Model_Name in [RandomForest ',' Logisticregress', 'SVM']:
# Get the form
Model = classifier.models [Model_Name]
PREDICTIONS = Model.predict (x_test)

# evaluation
Results = evalurat.evaluate_classification (y_test, predictions)

Comparison.app ({
'Model': Model_Name,
'Accuracy': Results ['accountance'],
'Precision': Results ['Precision'],
'Recall': Results [Recall '],
'F1': Results ['F1'],
'ROC-AUC': Results [ROC_AUC ']
}))

# Comparison View
Comparison_df = pd.dataframe (comparison)
Comparison_df = comparison_df.round (4)
Print (\ n comparing models: ")
Print (comparison_df.to_string (index = false))

# Arrange by F1
Comparison_df = comparison_df.sort_values ​​('f1', ascending = False)
Print (F "\ n The Best Model: {Comparison_df.iloc [0] ['Forms']}))
``

## Advanced evaluation

### Cross-Validation

`python
From Sklearn.model_Selection Import Cross_VAL_SCORE

# Evaluation with cross verification
Scores = Cross_val_score (Model, X, Y, CV = 5, Scoring = 'F1_weight')

Print (Using Check Results: ")
Print (F “Mediterranean: {Scores.mean (): 4f}”)
Print (F Standard Devil: {Scores.std (): 4f}))
Print (F “Domain: [{scores.min (): 4f}, {scores.max (): 4f}]))
``

### ROC curve

`python
Import Matplotlib.PyPlot as PLT
From Sklearn.metrics Import Roc_curve, AUC

# ROC curve account
Y_proba = classifier.predict_proba (x_test) [:, 1]
FPR, TPR, Threstholds = Roc_curve (y_test, y_proba)
ROC_AUC = AUC (FPR, TPR)

# Currency drawing
Plt.figure (Figsize = (10, 6))
pl
Label = F'roc Curve (AUC = {ROC_AUC: 2F}))
pl
PLT.XLIM ([0.0, 1.0])
PLT.YLIM ([0.0, 1.05])
PLT.XLABEL ('False Positive Rate')
Plt.ylabel ('True Positive Rate')
PLT.Title ('ROC' Curve))
PLT.LEGEND (LOC = "Lower Right")
PLT.GRID (True)
PLT.SHOW ()
``

### Precision-RCLL curve

`python
From Sklearn.metrics Import Precision_recall_Curve

# Currency account
Precision, Recall, Threstholds = Precision_RCall_Curve (y_test, y_proba)

# Currency drawing
Plt.figure (Figsize = (10, 6))
pl
PLT.XLABEL ('Recall')
Plt.ylabel ('Precision')
PLT.Title ('Precision-Recall')
PLT.GRID (True)
PLT.SHOW ()
``

## A complete applied example

`python
From Mltools Import Dataprocessor, Classifier, Modevaluator
From Sklearn.datasets Import Load_breast_cancer
Import Pandas as pd

Print ("=" * 70)
Print (Example of a comprehensive evaluation of a medical diagnostic model ")
Print ("=" * 70)

# 1. Download data
Data = load_breast_cancer ()
X, y = data.data, data.target

# 2. Treatment and division
From Sklearn.model_Selection Import Train_Test_Split
X_train, x_test, y_train, y_test = train_test_split (
X, Y, Test_Size = 0.2, Random_state = 42, Stratify = Y
))

Print (F "\ n Data size:")
Print (F Training: {Len (x_train)} sample))
Print (F Test: {Len (x_test)} sample))
Print (F "Category Distribution: {PD.SERIES (Y_Train).

# 3. Training the model
Print (\ n3. Models training ... ")
Classifier = classifier ()
Classifier.fit (x_train, y_train,
Models = [RandomForest ',' Logisticregress'])

# 4. Comprehensive evaluation
Print (\ n4. Examples evaluation: ")
Print (-" * 70)

Evaluator = Modlevaltuator ()

For Model_Name in [RandomForest ',' Logisticregress']:
Model = classifier.models [Model_Name]
PREDICTIONS = Model.predict (x_test)
Results = evalurat.evaluate_classification (y_test, predictions)

Print (F "\ n {model_name}:")
Print (F "Accuration): {Results [account]: 4f}))
Print (F "Precision: {Results [Precision ']: 4F}))
Print (F "Recall: {Results ['Recall']: 4F}))
Print (F "F1 Score: {Results ['F1'] :. 4F}))
Print (F "ROC-AUC: {RESULTS [ROC_AUC ']: 4F}))

Print (F "Contest Mutrown:")
Print (Results ['Confusion_matrix'])

Print (\ n " + =" * 70)
Print (F "Best Model: {Classifier.best_model_Name}))
Print (F "Best degree: {Classifier.best_score: .4f}))
Print ("=" * 70)
``

## Tips to explain the results

### When is the model good?

`python
# Binary classification
If Accuration> 0.85 and F1> 0.80 and Roc_au> 0.85:
Print ("Excellent Model ✓")
Elif Accuration> 0.75 and F1> 0.70:
Print ("Good Model")
Elif Accuration> 0.65:
Print (Acceptable Model))
Else:
PRINT ("Model needs improvement")
``

### Significant Signs

`python
# 1. A big difference between Precision and Recall
If Abs (Precision - Recall)> 0.2:
Print ("⚠️ The model is unbalanced")

# 2. High accuracy but f1 is low
If Accuration> 0.9 and F1 <0.7:
Print (⚠️ Data is unbalanced, not only trust in accuracy ")

# 3. Very perfect performance
If Accuration> 0.99:
Print ("⚠️ There may be data leakage or excessive learning")
``

## Save the evaluation results

`python
Import Json

# Save Results
Results_to_save = {
'Model_Name': 'RandomForest',
'Accuration': Float (Results [accounts']).
'Precision': Float (Results [Precision ']).
'Recall': Float (Results ['Recall']).
'F1': Float (Results ['F1']),
'ROC_AUC': Float (RESULTS [ROC_AUC '])
}}

With Open ('Evallation_results.json', 'W', Encoding = 'UTF-8' AS F:
Json.dump (Results_to_save, F, IndeT = 2, ENSURE_ASCII = FALSE)

Print ("Evaluation Results ✓")
``

---

** Previous: ** [Assembly forms] (05_ clustering.md) | ** Next: ** [Data Explore] (07_ Explography.MD)
