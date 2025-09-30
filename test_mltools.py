"""Quick test script to verify MLTools library functionality"""

import sys
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

print("="*60)
print("Testing MLTools Library")
print("="*60)

# Test imports
print("\n1. Testing imports...")
try:
    from mltools import DataProcessor, Classifier, ModelEvaluator, DataExplorer, Config
    from mltools.preprocessing import FeatureEngineer
    from mltools.utils import save_model, optimize_memory
    print("   ✓ All imports successful")
except Exception as e:
    print(f"   ✗ Import error: {e}")
    sys.exit(1)

# Test data generation
print("\n2. Generating test data...")
try:
    X, y = make_classification(
        n_samples=200,
        n_features=10,
        n_informative=7,
        n_redundant=3,
        n_classes=2,
        random_state=42
    )
    data = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    data['target'] = y
    print(f"   ✓ Generated data with shape {data.shape}")
except Exception as e:
    print(f"   ✗ Data generation error: {e}")
    sys.exit(1)

# Test DataProcessor
print("\n3. Testing DataProcessor...")
try:
    config = Config()
    processor = DataProcessor(data=data, target_column='target', config=config)
    processor.preprocess()
    X_train, X_test, y_train, y_test = processor.split_data(test_size=0.3)
    print(f"   ✓ DataProcessor working - Train: {X_train.shape}, Test: {X_test.shape}")
except Exception as e:
    print(f"   ✗ DataProcessor error: {e}")
    sys.exit(1)

# Test Classifier
print("\n4. Testing Classifier...")
try:
    classifier = Classifier(config=config)
    classifier.fit(
        X_train, y_train,
        models=['RandomForest', 'LogisticRegression'],
        tune_hyperparameters=False
    )
    y_pred = classifier.predict(X_test)
    print(f"   ✓ Classifier working - Predictions: {len(y_pred)}")
    print(f"   ✓ Best model: {classifier.best_model_name}")
except Exception as e:
    print(f"   ✗ Classifier error: {e}")
    sys.exit(1)

# Test ModelEvaluator
print("\n5. Testing ModelEvaluator...")
try:
    evaluator = ModelEvaluator(config=config)
    metrics = evaluator.evaluate_classification(y_test, y_pred)
    print(f"   ✓ ModelEvaluator working - Accuracy: {metrics['accuracy']:.4f}")
except Exception as e:
    print(f"   ✗ ModelEvaluator error: {e}")
    sys.exit(1)

# Test DataExplorer
print("\n6. Testing DataExplorer...")
try:
    explorer = DataExplorer(data.drop(columns=['target']))
    summary = explorer.summary_statistics()
    corr = explorer.correlation_analysis()
    print(f"   ✓ DataExplorer working - Summary stats: {len(summary)} features")
except Exception as e:
    print(f"   ✗ DataExplorer error: {e}")
    sys.exit(1)

# Test FeatureEngineer
print("\n7. Testing FeatureEngineer...")
try:
    engineer = FeatureEngineer()
    X_engineered = engineer.fit_transform(
        X_train,
        enable_polynomial=False,
        enable_interaction=True,
        enable_statistical=True
    )
    print(f"   ✓ FeatureEngineer working - Original: {X_train.shape[1]}, Engineered: {X_engineered.shape[1]}")
except Exception as e:
    print(f"   ✗ FeatureEngineer error: {e}")
    sys.exit(1)

# Test Config
print("\n8. Testing Config...")
try:
    config_test = Config()
    config_test.preprocessing['scale_numerical'] = 'standard'
    config_test.save('test_config.json')
    loaded_config = Config.load('test_config.json')
    print(f"   ✓ Config working - Save/load successful")
except Exception as e:
    print(f"   ✗ Config error: {e}")
    sys.exit(1)

print("\n" + "="*60)
print("✓ All tests passed successfully!")
print("MLTools library is ready to use!")
print("="*60)
