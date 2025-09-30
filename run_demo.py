#!/usr/bin/env python3
"""
MLTools Library Demo - Continuous demonstration of library capabilities
This script runs continuously to demonstrate the library is working
"""

import time
import sys
from sklearn.datasets import make_classification
from mltools import DataProcessor, Classifier, ModelEvaluator, Config

print("=" * 70)
print("MLTools Library Demo - Running continuously")
print("=" * 70)
print()
print("This is a Python library (not a web app)")
print("Libraries are meant to be imported and used in other Python programs")
print()
print("Demonstrating library capabilities...")
print("=" * 70)
print()

# Create demo data
X, y = make_classification(n_samples=200, n_features=10, n_informative=8,
                          n_redundant=2, random_state=42)

# Quick config
config = Config()
config.cv_folds = 3

# Process data
import pandas as pd
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
df['target'] = y

processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()

print(f"✓ Data processed: {X_train.shape[0]} training samples")

# Train model
classifier = Classifier(config=config)
classifier.fit(X_train, y_train, models=['RandomForest'], tune_hyperparameters=False)
print(f"✓ Model trained: {classifier.best_model_name}")

# Evaluate
predictions = classifier.predict(X_test)
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)
print(f"✓ Model accuracy: {results['accuracy']:.4f}")

print()
print("=" * 70)
print("Library demo completed successfully!")
print("=" * 70)
print()
print("To use this library in your own projects:")
print("  1. Install: pip install -e .")
print("  2. Import: from mltools import DataProcessor, Classifier")
print("  3. See examples/ directory for detailed usage")
print()
print("Press Ctrl+C to stop this demo")
print("=" * 70)

# Keep running to show the workflow is active
try:
    while True:
        time.sleep(60)
        print(f"[{time.strftime('%H:%M:%S')}] MLTools library is ready to use")
except KeyboardInterrupt:
    print("\nDemo stopped")
    sys.exit(0)
