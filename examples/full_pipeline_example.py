"""
Example: Complete ML Pipeline with MLTools
===========================================

This example demonstrates a complete end-to-end ML workflow.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris

from mltools import (
    DataProcessor,
    Classifier,
    ModelEvaluator,
    DataExplorer,
    FeatureEngineer,
    Config,
    save_model,
    load_model
)

def main():
    print("="*60)
    print("MLTools Complete Pipeline Example")
    print("="*60)
    
    # 1. Load data
    print("\n1. Loading Iris dataset...")
    iris = load_iris()
    data = pd.DataFrame(iris.data, columns=iris.feature_names)
    data['target'] = iris.target
    
    print(f"   Data shape: {data.shape}")
    
    # 2. Exploratory Data Analysis
    print("\n2. Performing EDA...")
    explorer = DataExplorer(data.drop(columns=['target']))
    
    print("\n   Summary Statistics:")
    summary = explorer.summary_statistics()
    print(summary[['mean', 'std', 'missing_pct']].head())
    
    print("\n   Missing Values Analysis:")
    missing = explorer.analyze_missing_values()
    if missing.empty:
        print("   No missing values found")
    else:
        print(missing)
    
    # 3. Data Preprocessing
    print("\n3. Preprocessing data...")
    config = Config()
    config.preprocessing['scale_numerical'] = 'standard'
    
    processor = DataProcessor(data=data, target_column='target', config=config)
    processor.preprocess()
    X_train, X_test, y_train, y_test = processor.split_data(test_size=0.3)
    
    print(f"   Training set: {X_train.shape}")
    print(f"   Test set: {X_test.shape}")
    
    # 4. Feature Engineering (optional)
    print("\n4. Engineering features...")
    engineer = FeatureEngineer(polynomial_degree=2)
    X_train_engineered = engineer.fit_transform(
        X_train,
        enable_polynomial=False,  # Keep it simple for this small dataset
        enable_interaction=True,
        enable_statistical=True
    )
    X_test_engineered = engineer.transform(
        X_test,
        enable_polynomial=False,
        enable_interaction=True,
        enable_statistical=True
    )
    
    print(f"   Features after engineering: {X_train_engineered.shape[1]}")
    
    # 5. Model Training
    print("\n5. Training models...")
    classifier = Classifier(config=config)
    classifier.fit(
        X_train_engineered,
        y_train,
        models=['RandomForest', 'LogisticRegression'],
        tune_hyperparameters=False  # Fast training for demo
    )
    
    # 6. Model Comparison
    print("\n6. Model comparison:")
    results = classifier.get_results()
    for model_name, result in results.items():
        print(f"   {model_name}:")
        print(f"      CV Score: {result['cv_score_mean']:.4f} (+/- {result['cv_score_std']:.4f})")
        print(f"      Training time: {result['training_time']:.2f}s")
    
    # 7. Predictions
    print("\n7. Making predictions...")
    best_name, best_model = classifier.get_best_model()
    print(f"   Using best model: {best_name}")
    
    y_pred = classifier.predict(X_test_engineered)
    y_pred_proba = classifier.predict_proba(X_test_engineered)
    
    # 8. Evaluation
    print("\n8. Model evaluation:")
    evaluator = ModelEvaluator(config=config)
    metrics = evaluator.evaluate_classification(y_test, y_pred, y_pred_proba)
    
    print(f"   Accuracy: {metrics['accuracy']:.4f}")
    print(f"   F1 Score: {metrics['f1']:.4f}")
    print(f"   Precision: {metrics['precision']:.4f}")
    print(f"   Recall: {metrics['recall']:.4f}")
    
    # 9. Save model
    print("\n9. Saving model...")
    save_model(best_model, 'models/best_classifier.pkl')
    print("   Model saved to: models/best_classifier.pkl")
    
    # 10. Load and test
    print("\n10. Loading and testing saved model...")
    loaded_model = load_model('models/best_classifier.pkl')
    test_pred = loaded_model.predict(X_test_engineered)
    test_accuracy = np.mean(test_pred == y_test)
    print(f"   Loaded model accuracy: {test_accuracy:.4f}")
    
    print("\n" + "="*60)
    print("Complete pipeline example finished successfully!")
    print("="*60)

if __name__ == '__main__':
    main()
