"""
Example: Classification with MLTools
=====================================

This example demonstrates how to use MLTools for classification tasks.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

from mltools import DataProcessor, Classifier, ModelEvaluator, Config

def main():
    print("="*60)
    print("MLTools Classification Example")
    print("="*60)
    
    # 1. Generate sample data
    print("\n1. Generating sample classification data...")
    X, y = make_classification(
        n_samples=1000,
        n_features=20,
        n_informative=15,
        n_redundant=5,
        n_classes=3,
        random_state=42
    )
    
    data = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    data['target'] = y
    
    print(f"   Data shape: {data.shape}")
    
    # 2. Initialize DataProcessor
    print("\n2. Preprocessing data...")
    config = Config()
    processor = DataProcessor(data=data, target_column='target', config=config)
    
    # Preprocess and split
    processor.preprocess()
    X_train, X_test, y_train, y_test = processor.split_data()
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Test samples: {len(X_test)}")
    
    # 3. Train classifiers
    print("\n3. Training classification models...")
    classifier = Classifier(config=config)
    classifier.fit(
        X_train, y_train,
        models=['RandomForest', 'LogisticRegression'],
        tune_hyperparameters=False  # Fast training for demo
    )
    
    # 4. Get results
    print("\n4. Model comparison:")
    results = classifier.get_results()
    for model_name, result in results.items():
        print(f"   {model_name}: CV Score = {result['cv_score_mean']:.4f} "
              f"(+/- {result['cv_score_std']:.4f})")
    
    # 5. Make predictions
    print("\n5. Making predictions with best model...")
    best_name, best_model = classifier.get_best_model()
    print(f"   Best model: {best_name}")
    
    y_pred = classifier.predict(X_test)
    y_pred_proba = classifier.predict_proba(X_test)
    
    # 6. Evaluate
    print("\n6. Evaluating model performance...")
    evaluator = ModelEvaluator(config=config)
    metrics = evaluator.evaluate_classification(y_test, y_pred, y_pred_proba)
    
    evaluator.print_report()
    
    print("\n" + "="*60)
    print("Classification example completed successfully!")
    print("="*60)

if __name__ == '__main__':
    main()
