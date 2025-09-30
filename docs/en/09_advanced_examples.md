# Advanced examples

## Overview

This chapter contains complete and advanced applied examples that explain how to use all the library components together in realistic scenarios.

## Example 1: A full work path for classification

### Screenplay: Predicting the success of students

`python
"" ""
A complete example: predicting the success of students
"" ""

From Mltools Import (DATAPROCESOR, Classifier, Modelvaluator,
Dataexplorer, Featuringineer, Config)
Import Pandas as pd
Import Numby as NP
From Sklearn.datasets Import Make_classification

Print ("=" * 70)
Print (Project: Prediction of Success of Students ")
Print ("=" * 70)

# Step 1: Create/Download Data
Print ("\ n1. Download data ...")
# In fact, you will download from the CSV file
# df = pd.read_csv ('studens_data.csv')
# For clarification, we will use experimental data
X, y = make_classification (
n_samples = 1000,
n_features = 15,
n_informative = 12,
n_redundant = 2,
Random_state = 42
))

DF = pd.dataframe (x, columns = [[
'Attendance', 'Study_hours', 'Prev_Grade', 'Assignments',
'Particification', 'quiz_scores', 'Midterm', 'Homework',
'Projects', 'Extra_CREDIT', 'Absense', 'Tardiness',
'party_support', 'Tutoring', 'Sleep_hours'
]))
DF ['Passed'] = Y

Print (F "Data Size: {DF.SHAPE}))
Print (F "Successful Students: (Y == 1) .sum ()})))
Print (F Fittle Students: (Y == 0) .Sum ()}))

# Step 2: Data Explore
Print ("\ n2. Data Explore ...")
Explorer = Dataexplorer (DF)

# Basic statistics
Summary = Explorer.GET_SUMMARY_STISTICS ()
Print ("Descriptive Statistics")

# Categories
Correlation = Explorer. steet_correlation_matrix ()
Top_corr = Correlation ['Attendance'].
Print (F "The Fearet Feits Attendance: {List (Top_corr.INDEX)}))

# Step 3: Settings Preparation
Print ("\ n3. Settings ...")
Config = Config ()
config.random_state = 42
config.n_jobs = -1
con
Config.preprocssing ['Remove_utliers'] = True
Config.splitting ['Test_Size'] = 0.2
Config.splitting ['Stratify'] = True
Config.modeling [screen '] =' f1_weight ''
Print ("Set Set Set))

# Step 4: Data processing
Print (\ n4. Data processing ... ")
Processor = Dataprocessor (DF, Target_Column = 'Passed', Config = Config)
Processor.preprocs ()
X_train, x_test, y_train, y_test = processor.split_data ()
Print (F Training: {x_train.shape [0]} sample))
Print (F Test: {x_test.shape [0]} sample))

# Step 5: Feature Engineering
Print ("\ n5. Feature Engineering ...")
Engineer = Featuringineer ()
X_train_eng = English.create_polynomial_features (
X
))
X_test_eng = Englisher.transform (x_test)
Print (F "Features after engineering: {x_train_eng.shape [1]}))

# Step 6: Models Training
Print ("\ n6. Training and comparing models ...")
Classifier = Classifier (Config = Config)
Classifier.fit (
X_train_eng, y_train,
Models = [RandomForest ',' GradientBoSting ',' Logisticregression '],
tune_hyperparameters = true
))

# Comparison View
Results = classifier. steet_results ()
Print (\ n Comparison Results: ")
For Model_Name, Score in Sorted (Results.items (),
Key = Lambda x: x [1],
Reverse = True):
Print (F "{Model_Name: 20S}: {Score :.4F}))

Print (F "\ n The Best Model: {Classifier.best_model_Name}))

# Step 7: Prediction and Evaluation
Print ("\ n7. Evaluation of test data ...")
PREDICTIONS = Classifier.predict (x_test_eng)
Evaluator = Modlevaltuator ()
EVAL_RESULTS = EVALUATOR.EVALUATE_CLASSAWITION (Y_Test, PREDICTIONS)

Print (F "Final Results:")
Print (F "Accuration): {EVAL_RESULTS [account]: 4f}))
Print (F "Precision: {EVAL_RESULTS ['Precision']: 4F}))
Print (F "Recall: {EVAL_RESULTS ['Recall']: 4F}))
Print (F "F1 Score: {EVAL_RESULTS ['F1'] :. 4F}))
Print (F "ROC-AUC: {EVAL_RESULTS ['ROC_AUC'] :. 4F}))

Print (F "Contest Mutrown:")
Print (EVAL_RESULTS ['Confusion_Matrix'])

# Step 8: Save the Form
From mltools.utils Import Save_model
save_model (classifier.best_model, 'student_sucace_mode.pkl')
Print (\ n8. Form ✓ ")

Print (\ n " + =" * 70)
Print ("The project was successfully completed!")
Print ("=" * 70)
``

## Example 2: Customer Assembly

### Screenplay: Divide the customer base

`python
"" ""
Full example: Customer assembly for targeted marketing campaigns
"" ""

From Mltools Import Clusteringsystem, Dataprocessor, Dataexplorer
Import Pandas as pd
Import Numby as NP

Print ("=" * 70)
Print (Project: Customer Assembly ")
Print ("=" * 70)

# Step 1: Create customer data
Print ("\ n1. Download customer data ...")
np.random.seed (42)

n_Customeers = 500
CUSTOMERS = pd.dataframe ({
'Customer_id': Range (1, N_Customers + 1),
'Age': np.random.randint (18, 70, n_Customeers),
'Annual_income': np.random.randint (20000, 150000, n_Customeers),
'spending_score': np.random.randint (1, 100, n_Customeers),
'Purchase_frequness': np.random.randint (1, 50, n_Customeers),
'AVG_Transction': np.random.randint (50, 500, n_Customers),
'Years_customeer': np.random.randint (0, 10, n_Customeers),
'Products_owned': np.random.randINT (1, 20, n_Customeers)
}))

Print (F "Number of Customers: {Len (Customers)}))

# Step 2: Data Explore
Print ("\ n2. Data Explore ...")
Explorer = Dataexplorer (Customers.drop ('Customer_ID', Axis = 1))
Summary = Explorer.GET_SUMMARY_STISTICS ()

Print ("basic statistics:")
Print (F "Average age: {Customers ['AGE'].
Print (F "average income: {Customers ['Annual_income']. Mean (): 0f}))
Print (F "average spending: {Customers ['Spending_score'].

# Step 3: Data processing
Print ("\ n3. Treatment and normalization of data ...")
Features_for_clustering = Customers.drop ('Customer_ID', Axis = 1)
Processor = Dataprocessor (Features_for_Clustering)
Processor.preprocs ()

Print ("Data is normalized")

# Step 4: Searching for the number of optimal groups
Print ("\ n4. Search for the optimum number of groups ...")
clustering = clusteringsystem ()
Labels, optimal_k = clustering.find_Optimal_clusters (
Processor.data,
Algorithm = 'Kmeans',
min_clusters = 2,
max_clusters = 8
))

Print (F "The best number of groups: {optimal_k}"))
Print (F "Claus: {clustering.silhouette_score :.4f}))

# Step 5: Groups Analysis
Print (\ n5. Customer Slices Analysis:))
Customers ['SEGMENT'] = Labels

For Segment in Range (Optimal_K):
Segment_data = Customers [Customers ['Segment'] == Segment]
Print (F "\ n Slide {Segment + 1} ({Len (Segment_Data)} Customer):
Print (F "Average age: {Segment_data ['Age'].
Print (F "average income: {Segment_data ['Annual_income'].
Print (F "Spending Points: {Segment_data ['Spending_score'].
Print (F "Repeated purchase: {Segment_data ['purchase_frequness'].
Print (F "Average Treatment: {Segment_Data ['Avg_Transction'].

# Step 6: Naming slides
Print (\ n6. Lamb for slides:))
Segment_names = {
0: "VIP customers (high income, high spending)",
1: "Promising agents (average income, increased spending)",
2: "Customer clients (good income, low spending)",
3: "New customers (low loyalty)"
}}

For sex
If sexment_id <optimal_k:
Count = (Customers ['Segment'] == Segment_id) .sum ()
Print (F "Slide {Segment_ID + 1}: {NEME} ({count} customer)))

# Step 7: Marketing recommendations
Print (\ n7. Marketing recommendations: ")
Print ( - Slide 1 (VIP): exclusive loyalty programs, special offers ")
Print ( - Slide 2 (Wagoon): Promotional Offers, Rewards Programs ")
Print ( - Slide 3 (Contemporary): Discounts, awareness campaigns ")
Print ( - Slide 4 (New): welcome offers, identification programs ")

# Step 8: Save Results
CUSTOMERS.TO_CSV ('Customer_Segments.csv', Index = False, Encoding = 'UTF-8-Sig')
Print (\ n8. Assembly results ✓ ")

Print (\ n " + =" * 70)
Print ("The assembly analysis is successfully completed!")
Print ("=" * 70)
``

## Example 3: An integrated production line

### Screenplay: A comprehensive prediction system

`python
"" ""
Advanced example: a full prediction system from start to end
It includes all stages of machine learning
"" ""

From Mltools Import *
Import Pandas as pd
Import Numby as NP
From Sklearn.datasets Import Load_breast_cancer

Class PREDICTIONPELINE:
"A complete production line for prediction" "

Def __ _init __ (Self, Data_Path = None, target_column = none):
Self.Data_Path = data_path
Self.target_column = target_column
Self.config = Self._Creat_config ()
Self.processor = None
Self.enGineer = None
Self.classifier = None
Self.evaltuator = Modelvaluator ()

Def _create_config (Self):
“Create improved settings”
Config = Config ()
config.random_state = 42
config.n_jobs = -1
Config.verbose = True
con
con
Config.preprocssing ['Remove_utliers'] = True
Config.splitting ['Test_Size'] = 0.2
Config.splitting ['Stratify'] = True
Config.modeling [screen '] =' f1_weight ''
Config.modeling ['cv'] = 5
RTURN Config

Def Load_data (Self, DF = None):
"Data Download"
Print (1. Download data ... ")
If DF is not none:
Self.df = DF
Elif Self.Data_Path:
Self.df = pd.read_csv (self.data_path)
Else:
# Use experimental data
Data = load_breast_cancer ()
Self.df = pd.dataframe (data.data, columns = data.faature_names)
Self.df ['target'] = data.target
Self.target_column = 'target'

Print (F "Data Size: {Self.df.shape}))
Return Self

Def Explore (Self):
“Data Explore”
Print ("\ n2. Data Explore ...")
Explorer = Dataexplorer (Self.df)

# summary
Summary = Explorer.GET_SUMMARY_STISTICS ()
Print (F "Number of Features: {Len (Summary)}))

# Lost values
Missing = Self.df.isnull (). SUM (). Sum ()
Print (F "missing values: {missing}"))

# Categories
Features = Self.df.drop (Self.TARGET_COLUMN, Axis = 1)
Corr_with_target = features.corrwith (Self.df [Self.target_column])
Top_features = corr_with_target.abs ().
Print (F "The 5 most important features: {List (top_features.index)}))

Return Self

Def Preprocess (Self):
“Data processing”
Print (\ n3. Data processing ... ")
Self.processor = Dataprocessor (
Self.df,
target_column = self.target_column,
Config = Self.config
))
Self.processor.preprocs ()
Self.x_train, Self.x_Test, Self.y_train, Self.y_Test = \
Self.processor.split_data ()

Print (F Training: {Self.x_TRAIN.SHAPE}))
Print (F Test: {Self.x_Test.shape}))
Return Self

Def Feature_ENGineERING (Self, Engineer_features = True):
“Feature Engineering”
If not Engineer_features:
Return Self

Print ("\ n4. Feature Engineering ...")
Self.enGineer = Featuringineer ()
Self.x_train = Self.enGineer.create_intection_features (
Self.x_train, max_interaces = 10
))
Self.x_test = Self.engineer.transform (Self.x_Test)

Print (F "Features after Engineering: {Self.x_train.shape [1]}))
Return Self

Def Train (Self, models = none):
“Models Training” ”
Print ("\ n5. Models training ...")
If models is none:
Models = [RandomForest ',' GradientBoSting ',' Logisticregression ']

Self.classifier = Classifier (Config = Self.config)
Self.classifier.fit (
Self.x_train, Self.y_train,
Models = models,
Tune_hyperparameters = False # Fast to clarify
))

Print (F "Best Form: {Self.classifier.best_MODEL_NAME}))
Print (F "Best degree: {Self.classifier.best_score :.4f}))
Return Self

Def Evaluate (Self):
“Form Evaluation”
Print ("\ n6. Form ...")
Self.predcasts = Self.classifier.predict (Self.x_Test)
Self.results = Self.evaltuator.evaluate_classification (
Self.y_test, Self.predges
))

Print (\ n Results:)
For Metric in [account ',' Precision ',' Recall ',' F1 ',' ROC_AUC ']:
Print (F "{Metric: 12S}: {Self.results [Metric] :. 4F}))

Return Self

Def Save (Self, Model_Path = 'Model.pkl'):
"Keep the Form" "
Print (F "\ n7. Save the model in {model_path} ...")
From mltools.utils Import Save_model
Save_model (Self.classifier.best_model, Model_path)
PRINT ("March ✓")
Return Self

Def Run (Self, Engineer_features = True):
"Running the Full Production Line" "
Print ("=" * 70)
PRINT ("Full Production Line")
Print ("=" * 70)

(Self.load_Data ()
.explore ()
.process ()
.FEATURE_ENGENEERING (Engineer_FEATERES)
.train ()
evaluate ()
.save ())

Print (\ n " + =" * 70)
Print ("The production line successfully completed!")
Print ("=" * 70)

Return Self

# Use the production line
If ___Name__ == "__main__":
PIPELINE = PREDICTIONPELINE ()
pipline.run (English_FEATERES = True)

# Now you can use the preserved model for prediction
Print (\ n " + =" * 70)
Print ("Serving Model Test")
Print ("=" * 70)

From mltools.utils Import Load_model
Loaded_model = Load_model ('Model.pkl')
test
Print (F "Experimental predictions: {Test_predectes}"))
Print ("Form is ready for production! ✓")
``

## Example 4: Analysis of time chains

### Screenplay: Fading sales

`python
"" ""
Example: Predicting sales using historical data
"" ""

From Mltools Import Dataprocessor, Classifier, Modevaluator
Import Pandas as pd
Import Numby as NP

Print ("=" * 70)
Print (Project: Few of Sales ")
Print ("=" * 70)

# Create time sales data
Dates = pd.date_Range ('2020-01-01', '2023-12-31', freq = 'D')
n_days = len (dates)

sales_data = pd.dataframe ({
'Date': Dates,
'Sales': np.random.poisson (100, n_days) + \
np.sin (np.arange (n_days) * 2 * np.pi / 365) * 30, annual seasonal
'Tempeature': np.random.normal (25, 10, n_days),
'is_wekend': Dates. Dayofweek> = 5,
'is_holideay': np.random.chical ([0, 1], n_days, P = [0.95, 0.05]),
'Promotions': np.random.chical ([0, 1], n_days, P = [0.8, 0.2])
}))

Print (F "\ n1. Data: {Len (Sales_data)} a day of sales))

# Time Feature Engineering
Print ("\ n2. Time Feature Engineering ...")
Sale
Sale
Sale
Sale

# Lag Features
For lag in [1, 7, 30]:
Sale

# Animated averages
Sales_data ['sales_ma_7'] = Sale
Sales_data ['sales_ma_30'] = Sale

# Delete the lost values ​​of delay
sales_data = sales_data.dropna ()

Print (F “Number of Features: {Len (Sales_Data.Columns) - 2}”)

# Transfer for classification problem: high or low sales?
Median_sales = sales_data ['sales']. Median ()
Sale

# Treatment and training
Print (\ n3. Data processing ... ")
Features = Sales_data.drop (['Date', 'Sales', 'High_Sales'], Axis = 1)
target = sales_data ['hight_sales']

From Sklearn.model_Selection Import Train_Test_Split
X_train, x_test, y_train, y_test = train_test_split (
Features, target, test_size = 0.2, shuffle = False # Without mixing time data!
))

Print (F Training: {LEN (x_train)}))
Print (F Test: {Len (x_test)}))

# training
Print ("\ n4. Training the form ...")
Classifier = classifier ()
Classifier.fit (x_train, y_train,
Models = [RandomForest ',' GradientBoSting ']
Tune_hyperparameters = FALSE)

# evaluation
Print ("\ n5, evaluation ...")
PREDITIONS = Classifier.predict (x_test)
Evaluator = Modlevaltuator ()
Results = evalurat.evaluate_classification (y_test, predictions)

Print (F "\ n Results:")
Print (F "accuracy: {results ['accountance']: 4f}))
Print (F "F1: {Results ['F1']: 4f}))

Print (\ n " + =" * 70)
Print ("Future sales can now be predicted!")
Print ("=" * 70)
``

## Tips for professional projects

### 1. Planning first

`python
# Write a clear plan before starting
"" ""
Project: Predicting with X
Objective: Achieving accuracy> 85%
Data: CSV file contains a sample
Steps:
1. Exploration analysis
2. Data processing
3. Feature Engineering
4. Experience 3-5 models
5. Choose the best
6. Save the model
"" ""
``

### 2. Continuous documentation

`python
# Docuate every important step
Print (1. Download data ... ")
# [Code]
Print ("✓ 1000 samples")

Print (2. Treating lost values ​​... ")
# [Code]
Print (✓ 50 missing value has been treated ")
``

### 3. Continuous memorization

`python
# Save results and models at each stage
DF.TO_CSV ('DATA_PROCESSED.CSV', Index = False)
Config.save ('config.json')
Save_model (Model, 'Model_V1.pkl')
``

### 4. Experience and comparison

`python
# Try different settings and methods
Experiments = {
'Baseline': {'scale': 'Standard', 'Features': FALSE},
'Robust': {'scale': 'Robust', 'Features': FALSE},
'Engineted': {'scale': 'Robust', 'Features': True}
}}

For Name, Settings in Experiments.items ():
Print (F "\ n experiment: {name}"))
# Training and evaluating
# Save the results for comparison
``

### 5. Monitoring and optimization

`python
# Watch the form of the model constantly
Metrics_history = []

For version in rang (1, 6):
# Model training
# evaluation
Metrics_history.app ({
'version': version,
'Accuration': Accuration,
'F1': F1
}))

# Improvement analysis
Metric_df = pd.dataframe (metrics_history)
Print (\ n Review of improvements: ")
Print (Metrics_df)
``

---

** Previous: ** [Settings and Customization] (08_ Configuration.MD) | ** Next: ** [API reference] (10_API_renderCE.MD)
