API Reference

Overview

This reference contains detailed documentation for all classes and functions in the MLTools library.

---

mltools.preprocessing

DataProcessor

Comprehensive data processor for loading, cleaning, and transforming data.

Parameters

```python
DataProcessor(
    data: Union[pd.DataFrame, str, None] = None,
    target_column: Optional[str] = None,
    config: Optional[Config] = None
)
```

· data: DataFrame or file path (CSV, Excel, JSON, Parquet)
· target_column: Name of target column
· config: Configuration object

Main Methods

preprocess()

```python
preprocess() -> None
```

Comprehensive data processing including:

· Missing value handling
· Categorical data transformation
· Numerical data normalization
· Outlier processing
· Feature selection

Example:

```python
processor = DataProcessor(df, target_column='target')
processor.preprocess()
```

split_data()

```python
split_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

Split data into training and testing sets.

Returns:

· X_train, X_test, y_train, y_test

Example:

```python
X_train, X_test, y_train, y_test = processor.split_data()
```

analyze_data()

```python
analyze_data() -> Dict[str, Any]
```

Comprehensive data analysis.

Returns:

· Dictionary containing statistics and analyses

---

FeatureEngineer

Advanced feature engineering.

Parameters

```python
FeatureEngineer(config: Optional[Config] = None)
```

Main Methods

create_polynomial_features()

```python
create_polynomial_features(
    X: pd.DataFrame,
    degree: int = 2,
    include_interaction: bool = True
) -> pd.DataFrame
```

Create polynomial features.

Parameters:

· X: Data
· degree: Polynomial degree (default: 2)
· include_interaction: Include feature interactions

Example:

```python
engineer = FeatureEngineer()
X_poly = engineer.create_polynomial_features(X, degree=2)
```

create_interaction_features()

```python
create_interaction_features(
    X: pd.DataFrame,
    max_interactions: int = 10
) -> pd.DataFrame
```

Create feature interactions.

transform()

```python
transform(X: pd.DataFrame) -> pd.DataFrame
```

Apply transformation to new data.

---

mltools.models

Classifier

Unified classifier for multiple classification models.

Parameters

```python
Classifier(config: Optional[Config] = None)
```

Main Methods

fit()

```python
fit(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    models: List[str] = None,
    tune_hyperparameters: bool = False
) -> None
```

Train classification models.

Parameters:

· X: Training data
· y: Labels
· models: List of algorithms ['RandomForest', 'LogisticRegression', ...]
· tune_hyperparameters: Automatic parameter tuning

Available Algorithms:

· RandomForest
· GradientBoosting
· AdaBoost
· ExtraTrees
· LogisticRegression
· SVM
· KNN
· DecisionTree
· NaiveBayes

Example:

```python
classifier = Classifier()
classifier.fit(X_train, y_train, 
              models=['RandomForest', 'SVM'],
              tune_hyperparameters=True)
```

predict()

```python
predict(X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray
```

Predict classes.

predict_proba()

```python
predict_proba(X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray
```

Predict class probabilities.

get_results()

```python
get_results() -> Dict[str, float]
```

Get comparison results.

Returns:

· Dictionary: {model_name: score}

Properties

· best_model: Best trained model
· best_model_name: Best model name
· best_score: Best score
· models: Dictionary of all trained models
· cv_scores_: Cross-validation scores

---

ClusteringSystem

Advanced clustering system.

Parameters

```python
ClusteringSystem(config: Optional[Config] = None)
```

Main Methods

fit_predict()

```python
fit_predict(
    X: Union[pd.DataFrame, np.ndarray],
    n_clusters: int = 3,
    algorithm: str = 'kmeans',
    **kwargs
) -> np.ndarray
```

Cluster data.

Parameters:

· X: Data
· n_clusters: Number of clusters
· algorithm: Algorithm ('kmeans', 'dbscan', 'agglomerative', 'spectral', 'gaussian_mixture')

Returns:

· Label array

Example:

```python
clustering = ClusteringSystem()
labels = clustering.fit_predict(X, n_clusters=3, algorithm='kmeans')
```

find_optimal_clusters()

```python
find_optimal_clusters(
    X: Union[pd.DataFrame, np.ndarray],
    algorithm: str = 'kmeans',
    min_clusters: int = 2,
    max_clusters: int = 10
) -> Tuple[np.ndarray, int]
```

Find optimal number of clusters.

Returns:

· (Labels, optimal number of clusters)

predict_proba()

```python
predict_proba(X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray
```

Get membership probabilities (for algorithms that support it).

Properties

· silhouette_score: Silhouette score
· calinski_harabasz: Calinski-Harabasz index
· davies_bouldin: Davies-Bouldin index

---

mltools.evaluation

ModelEvaluator

Comprehensive model evaluation.

Parameters

```python
ModelEvaluator()
```

Main Methods

evaluate_classification()

```python
evaluate_classification(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, Any]
```

Evaluate classification model.

Parameters:

· y_true: Actual values
· y_pred: Predictions
· y_proba: Probabilities (optional)

Returns:
Dictionary containing:

· accuracy: Accuracy
· precision: Precision
· recall: Recall
· f1: F1 Score
· roc_auc: ROC-AUC (if available)
· confusion_matrix: Confusion matrix
· classification_report: Detailed report

Example:

```python
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)
print(f"Accuracy: {results['accuracy']:.4f}")
```

evaluate_regression()

```python
evaluate_regression(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray]
) -> Dict[str, float]
```

Evaluate regression model.

Returns:
Dictionary containing:

· mse: Mean Squared Error
· rmse: Root Mean Squared Error
· mae: Mean Absolute Error
· r2: R-squared
· mape: Mean Absolute Percentage Error

---

mltools.exploration

DataExplorer

Data exploration and analysis.

Parameters

```python
DataExplorer(
    data: pd.DataFrame,
    config: Optional[Config] = None
)
```

Main Methods

get_summary_statistics()

```python
get_summary_statistics() -> pd.DataFrame
```

Comprehensive descriptive statistics.

Returns:

· DataFrame containing statistics for each column

Example:

```python
explorer = DataExplorer(df)
summary = explorer.get_summary_statistics()
print(summary)
```

get_correlation_matrix()

```python
get_correlation_matrix(
    method: str = 'pearson'
) -> pd.DataFrame
```

Correlation matrix.

Parameters:

· method: Calculation method ('pearson', 'spearman', 'kendall')

Returns:

· DataFrame correlation matrix

---

mltools.utils

Config

Configuration system.

Parameters

```python
Config(
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True
)
```

Properties

· random_state: Random seed
· n_jobs: Number of processors
· verbose: Show details
· preprocessing: Preprocessing settings dictionary
· splitting: Splitting settings dictionary
· modeling: Modeling settings dictionary
· evaluation: Evaluation settings dictionary
· visualization: Visualization settings dictionary

Methods

save()

```python
save(filepath: str) -> None
```

Save settings to JSON file.

load()

```python
@classmethod
load(cls, filepath: str) -> Config
```

Load settings from JSON file.

Example:

```python
config = Config()
config.n_jobs = 4
config.save('config.json')

# Later
loaded_config = Config.load('config.json')
```

---

Helper Functions

save_model()

```python
save_model(
    model: Any,
    filepath: str,
    compress: int = 3
) -> None
```

Save model.

Parameters:

· model: Model
· filepath: File path
· compress: Compression level (0-9)

Example:

```python
from mltools.utils import save_model
save_model(classifier.best_model, 'model.pkl')
```

load_model()

```python
load_model(filepath: str) -> Any
```

Load saved model.

Example:

```python
from mltools.utils import load_model
model = load_model('model.pkl')
predictions = model.predict(X_test)
```

get_logger()

```python
get_logger(name: str) -> logging.Logger
```

Get logger.

Example:

```python
from mltools.utils import get_logger
logger = get_logger('MyModule')
logger.info('Information message')
```

optimize_memory()

```python
optimize_memory(df: pd.DataFrame) -> pd.DataFrame
```

Optimize memory usage.

Example:

```python
from mltools.utils import optimize_memory
df = optimize_memory(df)
```

detect_feature_types()

```python
detect_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]
```

Detect feature types.

Returns:

```python
{
    'numerical': [...],
    'categorical': [...],
    'datetime': [...],
    'text': [...],
    'boolean': [...]
}
```

---

Quick Examples

Example 1: Complete Classification

```python
from mltools import DataProcessor, Classifier, ModelEvaluator

# Processing
processor = DataProcessor('data.csv', target_column='target')
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()

# Training
classifier = Classifier()
classifier.fit(X_train, y_train, models=['RandomForest'])

# Evaluation
predictions = classifier.predict(X_test)
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)
print(results['accuracy'])
```

Example 2: Clustering

```python
from mltools import ClusteringSystem

clustering = ClusteringSystem()
labels = clustering.fit_predict(X, n_clusters=3, algorithm='kmeans')
print(f"Silhouette: {clustering.silhouette_score:.4f}")
```

Example 3: Exploration

```python
from mltools import DataExplorer

explorer = DataExplorer(df)
summary = explorer.get_summary_statistics()
correlation = explorer.get_correlation_matrix()
```

---

Data Types

Accepted Input Types

· DataFrame: pd.DataFrame
· Array: np.ndarray
· Series: pd.Series
· List: List[Any]
· File paths: str (CSV, Excel, JSON, Parquet, Feather)

Return Types

· Arrays: np.ndarray
· DataFrames: pd.DataFrame
· Dictionaries: Dict[str, Any]
· Tuples: Tuple[...]

---

Version

Current Version: 1.0.0

---

Previous: Advanced Examples | Back to: Index