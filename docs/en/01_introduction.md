# Introduction to the Mltools Library

## What is the Mltools Library?

Mltools is a professional and comprehensive PyTOLS library, designed to facilitate and accelerate the process of building and developing machine learning models. The library is based on Scikit-Learn and provides a uniform and easy to use interface to carry out common machine learning tasks.

## Main Features

### 1. Advanced data processing
- Download data from multiple formulas (CSV, Excel, Json, Parquet, Feather)
Automatic treatment of lost values
- Normalizing and transferring data smartly
Advanced feature engineering

### 2. Classification forms
9 compact classification algorithms
- Automatic adjustment of transactions
Cross-Validation
- Automatic comparison between the forms

### 3. Assembly forms
5 assembly algorithms
- Automatic identification of the optimum group of groups
Assembly assessment assessment

### 4. A comprehensive evaluation of the forms
Multiple performance measures
Confusion matrix
Detailed reports
Impressive graphs

### 5. Data explore
Comprehensive descriptive statistics
Categories Analysis
Interactive graphs
Distribution analysis

## Architectural structure

``
Mltools/
Preprocessing/ # Data processing and preparation
├── models/ # classification and assembly forms
├── Evallation/ # Models Assessment
├── exploration/ # data exploration
└── UTILS/ # Help tools
``

## Operating requirements

### basic requirements
- Python 3.7 or newer
OS: Windows, MacOS, or Linux

### The required libraries
These libraries will be installed automatically:
- Numby> = 1.21.0
Pandas> = 1.3.0
- Scikit-learn> = 1.0.0
- Matplotlib> = 3.4.0
- Seaborn> = 0.11.0
- Scipy> = 1.7.0
- Joblib> = 1.0.0

## Installation

### method 1: direct installation

`bash
# Download or copy the project
CD Mltools

# Install the requirements
PIP Install -r Requirements.txt

# Install the library
PIP install -E.
``

### Method 2: Install for Development

`bash
# Install the library in development mode
PIP install -E.

# Installing additional development tools
PIP Install Pytest Pytest-COV Black Flake8
``

## Check the installation

After installation, you can check the library's work by running:

`bash
# Run the tests
Python Test_mltools.py
``

Or through python:

`python
# Import the library
Import Mltools

# Display the version
Print (F "Mltools Version: {Mltools .__ Version__))

# View available ingredients
Print ("Available Components:" Dir (Mltools))
``

You must see a confirmation message that all the tests succeeded ✓

## The following steps

After successful installation:
1. Read [Quick Start Guide] (02_ Quick_start.MD)
2. Try examples in the `Examples/` folder
3. Readme.MD for each component

## Help and support

If you face installation problems:
Ensure that Python 3.7 or newer version
Make sure there is an internet connection to download libraries
Try PIP: `PIP Install -UpGrade PIP'
- Review the 'Requirements.txt' file for full requirements

---

** Next: ** [Quick Start Guide] (02_ Quick_start.MD)
