# Settings and customization

## Overview

The Mltools Library provides a flexible settings system across the `Config 'category that allows you to customize the behavior of all library components.

## Create basic settings

`python
From Mltools Import Config

# Create settings with virtual values
Config = Config ()

# View current settings
Print ("General Settings:")
Print (F "Random_state: {Config.random_state}))
Print (F "n_jobs: {Config.n_jobs})))
Print (F "Verbose: {Config.verbose}))
``

## General settings

`python
Config = Config ()

# Random Seed (to repeat the results)
config.random_state = 42

# Number of processors used
config.n_jobs = -1 # -1 = Use all processors
config.n_jobs = 4 # Use 4 treatments

# Activation/stop detailed messages
Config.verbose = True # View Details
Config.verbose = FALSE
``

## Treatment settings

### Treating lost values

`python
Config = Config ()

# Treatment Strategy
con
con
con
con
con
con

# Limited lost values ​​(deleting the columns that go beyond)
con
``

### Normalization

`python
Config = Config ()

# Method of Normalization
con
con
con
con

# Normalization can also be stopped
con
``

### Converting factional data

`python
Config = Config ()

# The conversion method
con
con
con
``

### Treating abnormal values

`python
Config = Config ()

# Activation/stopping the treatment of abnormal values
Config.preprocssing ['Remove_utliers'] = True # Treatment
Config.preprocsesing ['Remove_utliers'] = FALSE # ignore

# Limit abnormal values
con
con
``

### Choose features

`python
Config = Config ()

# Feature selection strategy
Config.preprocssing ['Feature_Selection'] = 'Comprehesives' # Comprehensive (Virtual)
con
con
con

# Determine the number of features
con

# PCA
con
``

## Data division settings

`python
Config = Config ()

# Test data ratio
con
Config.splitting ['Test_Size'] = 0.3 # 30% for the test

# Verification data ratio
con

# Class Division (to maintain the distribution of categories)
con
con

# Random confusion
con
Config.splitting ['Shuffle'] = False # without mixing

# The number of users of verification
con
Config.splitting ['cV_folds'] = 10 # 10 fold

# Cross verification strategy
con
con
``

## modeling settings

`python
Config = Config ()

# Evaluation scale
con
Config.modeling ['scoring'] = 'accountance' # accuracy
Config.modeling ['scoring']
Config.modeling [scoring '] =' Precision ' # Precision
con

# The number of CV folds for modeling
config.modeling ['cv'] = 5 # 5 folds (default)

# Number of repetitions in Randomsearchcv
con

# How to improve
Config.modeling ['Optimization_method'] = 'Optuna' # Optuuna (default)
con
con

# ENSEMLE)
con
con

# The maximum time for each model (seconds)
con
con
``

## Evaluation settings

`python
Config = Config ()

# The required measures
con

# Genealogy of graphics
Config.evalation ['geneate_plots'] = true # generation
Config.evalation ['geneate_plots'] = FALSE # without fees

# Save Results
Config.evalation ['Save_ARTIFACTS'] = True # Save
con

# Calculate the periods of confidence
Config.evalation ['Compute_confidence_intervals'] = True # Account
Config.evalation ['Compute_confidence_intervals'] = FALSE # without
``

## Graphics settings

`python
Config = Config ()

# Interactive fees (Plotly)
Config.visualization ['Inacive'] = True # Interactive
Config.visualization ['interactive'] = FALSE # MATPLOTLIB)

# Save the fees
con
Config.visualization ['safety_plots'] = False

# Food style
con
Config.visualization ['plot_style'] = 'default' # default
Config.visualization ['plot_style'] = 'GGPLOT'

# Line size
Config.visualization ['font_size'] = 12 # 12 (default)

# DPI Resolution (DPI)
Config.visualization ['dpi'] = 300 # 300 (default)

# Fees Save Folder
Config.visualization ['Output_dir'] = 'Plots/' # default
``

## Save and restore settings

### Save Settings

`python
Config = Config ()

# Customize settings
config.random_state = 42
config.n_jobs = 4
con
Config.splitting ['Test_Size'] = 0.3

# Save in Json file
Config.save ('My_config.json')
Print (Settings ✓ ")
``

### Restore settings

`python
# Download reserved settings
Config = Config.load ('My_config.json')
Print ("Settings Uploaded")

# Use settings
From Mltools Import Dataprocessor
Processor = dataprocessor (DF, target_column = 'target', config = config)
``

## Ready Settings (Prests)

### Quick settings (for experience)

`python
Def Quick_config ():
“Settings for fast experience”
Config = Config ()
config.n_jobs = -1
con
Config.splitting ['Test_Size'] = 0.2
config.modeling ['cv'] = 3
RTURN Config

Config = Quick_config ()
``

### Micro -settings (Production)

`python
Def Production_config ():
“Settings for Production”
Config = Config ()
config.random_state = 42
config.n_jobs = -1
con
con
Config.preprocssing ['Remove_utliers'] = True
Config.splitting ['Test_Size'] = 0.2
Config.splitting ['Stratify'] = True
config.modeling ['cv'] = 10
Config.modeling ['Optimization_THOD']
Config.evalation ['Save_ARTIFACTS'] = True
RTURN Config

Config = Production_config ()
``

### Settings for big data

`python
Def Big_data_config ():
“Settings for big data”
Config = Config ()
config.n_jobs = -1
con
con
con
con
con
RTURN Config

Config = big_data_config ()
``

## An example of a comprehensive use

`python
From Mltools Import Config, Dataprocessor, Classifier, Modelvaltuator
Import Pandas as pd
From Sklearn.datasets Import Make_classification

# 1. Create dedicated settings
Config = Config ()

# General settings
config.random_state = 42
config.n_jobs = 4
Config.verbose = True

# Processing settings
con
con
Config.preprocssing ['Remove_utliers'] = True
con

# Partition settings
Config.splitting ['Test_Size'] = 0.25
Config.splitting ['Stratify'] = True
Config.splitting ['cV_folds'] = 10

# Modeling settings
Config.modeling ['scoring']
Config.modeling ['cv'] = 5
con

# 2. Save Settings
Config.save ('project_config.json')
Print ("Settings has been saved")

# 3. Use settings in the project
X, y = make_classification (n_samples = 1000, n_features = 20, random_state = 42)
DF = pd.dataframe (x)
Df ['target'] = y

# Data processing
Processor = dataprocessor (DF, target_column = 'target', config = config)
Processor.preprocs ()
X_train, x_test, y_train, y_test = processor.split_data ()

# Model training
Classifier = Classifier (Config = Config)
Classifier.fit (x_train, y_train, models = [RandomForest '])

# evaluation
PREDITIONS = Classifier.predict (x_test)
Evaluator = Modlevaltuator ()
Results = evalurat.evaluate_classification (y_test, predictions)

Print (F "\ n Results Using Settings:")
Print (F "ROC-AUC: {RESULTS [ROC_AUC ']: 4F}))
``

## Tips for settings

### 1. Start by default

`python
# Virtual settings are suitable for most cases
Config = Config ()
# Use it as it is first
``

### 2. Set as much as needed

`python
# Change just what you need to change
Config = Config ()
config.n_jobs = -1 # only this
# The rest remains default
``

### 3. Save your settings

`python
# Save settings for important projects
Config.save ('project_config.json')
# You can recover it later
``

### 4. Test different settings

`python
# Try different settings and compare
Configs = {
'Fast': Quick_config (),
'Accurate': Production_config (),
'big_data': big_data_config ()
}}

For Name, CFG in Configs.items ():
# Try all preparation and compare the results
pass
``

## Advanced settings

### Very custom settings

`python
Config = Config ()

# You can access all settings
Print ("All processing settings:")
For Key, Value in Config.preprocsesing.items ():
Print (F "{KEY}: {Value}”)

# Modify any setting
con
``

### Settings for special cases

`python
# For unbalanced data
Config = Config ()
Config.splitting ['Stratify'] = True
Config.modeling [screen '] =' f1_weight ''

# For text data
Config = Config ()
con

# For maximum precision
Config = Config ()
config.modeling ['cv'] = 10
config.modeling ['n_iteer'] = 200
Config.modeling ['Optimization_THOD']
``

---

** Previous: ** [Data Explix] (07_ Explography.MD) | ** Next: ** [Advanced examples] (09_ Advanced_examples.MD)
