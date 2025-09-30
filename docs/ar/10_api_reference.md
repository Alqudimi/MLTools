# مرجع API

## نظرة عامة

هذا المرجع يحتوي على توثيق تفصيلي لجميع الفئات والدوال في مكتبة MLTools.

---

## mltools.preprocessing

### DataProcessor

معالج بيانات شامل للتحميل والتنظيف والتحويل.

#### المعاملات

```python
DataProcessor(
    data: Union[pd.DataFrame, str, None] = None,
    target_column: Optional[str] = None,
    config: Optional[Config] = None
)
```

- **data**: DataFrame أو مسار ملف (CSV, Excel, JSON, Parquet)
- **target_column**: اسم عمود الهدف
- **config**: كائن الإعدادات

#### الطرق الرئيسية

##### preprocess()

```python
preprocess() -> None
```

معالجة شاملة للبيانات تشمل:
- معالجة القيم المفقودة
- تحويل البيانات الفئوية
- تطبيع البيانات الرقمية
- معالجة القيم الشاذة
- اختيار الميزات

**مثال:**
```python
processor = DataProcessor(df, target_column='target')
processor.preprocess()
```

##### split_data()

```python
split_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

تقسيم البيانات إلى تدريب واختبار.

**المُرجع:**
- X_train, X_test, y_train, y_test

**مثال:**
```python
X_train, X_test, y_train, y_test = processor.split_data()
```

##### analyze_data()

```python
analyze_data() -> Dict[str, Any]
```

تحليل شامل للبيانات.

**المُرجع:**
- قاموس يحتوي على إحصاءات وتحليلات

---

### FeatureEngineer

هندسة الميزات المتقدمة.

#### المعاملات

```python
FeatureEngineer(config: Optional[Config] = None)
```

#### الطرق الرئيسية

##### create_polynomial_features()

```python
create_polynomial_features(
    X: pd.DataFrame,
    degree: int = 2,
    include_interaction: bool = True
) -> pd.DataFrame
```

إنشاء ميزات متعددة الحدود.

**المعاملات:**
- **X**: البيانات
- **degree**: درجة المتعدد الحدود (2 افتراضياً)
- **include_interaction**: تضمين تفاعلات الميزات

**مثال:**
```python
engineer = FeatureEngineer()
X_poly = engineer.create_polynomial_features(X, degree=2)
```

##### create_interaction_features()

```python
create_interaction_features(
    X: pd.DataFrame,
    max_interactions: int = 10
) -> pd.DataFrame
```

إنشاء تفاعلات الميزات.

##### transform()

```python
transform(X: pd.DataFrame) -> pd.DataFrame
```

تطبيق التحويل على بيانات جديدة.

---

## mltools.models

### Classifier

مصنف موحد لنماذج تصنيف متعددة.

#### المعاملات

```python
Classifier(config: Optional[Config] = None)
```

#### الطرق الرئيسية

##### fit()

```python
fit(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, np.ndarray],
    models: List[str] = None,
    tune_hyperparameters: bool = False
) -> None
```

تدريب نماذج التصنيف.

**المعاملات:**
- **X**: بيانات التدريب
- **y**: التسميات
- **models**: قائمة الخوارزميات ['RandomForest', 'LogisticRegression', ...]
- **tune_hyperparameters**: ضبط المعاملات تلقائياً

**الخوارزميات المتاحة:**
- RandomForest
- GradientBoosting
- AdaBoost
- ExtraTrees
- LogisticRegression
- SVM
- KNN
- DecisionTree
- NaiveBayes

**مثال:**
```python
classifier = Classifier()
classifier.fit(X_train, y_train, 
              models=['RandomForest', 'SVM'],
              tune_hyperparameters=True)
```

##### predict()

```python
predict(X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray
```

التنبؤ بالفئات.

##### predict_proba()

```python
predict_proba(X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray
```

التنبؤ باحتمالات الفئات.

##### get_results()

```python
get_results() -> Dict[str, float]
```

الحصول على نتائج المقارنة.

**المُرجع:**
- قاموس: {اسم النموذج: الدرجة}

#### الخصائص

- **best_model**: أفضل نموذج مُدرّب
- **best_model_name**: اسم أفضل نموذج
- **best_score**: أفضل درجة
- **models**: قاموس جميع النماذج المُدرّبة
- **cv_scores_**: درجات التحقق المتقاطع

---

### ClusteringSystem

نظام تجميع متقدم.

#### المعاملات

```python
ClusteringSystem(config: Optional[Config] = None)
```

#### الطرق الرئيسية

##### fit_predict()

```python
fit_predict(
    X: Union[pd.DataFrame, np.ndarray],
    n_clusters: int = 3,
    algorithm: str = 'kmeans',
    **kwargs
) -> np.ndarray
```

تجميع البيانات.

**المعاملات:**
- **X**: البيانات
- **n_clusters**: عدد المجموعات
- **algorithm**: الخوارزمية ('kmeans', 'dbscan', 'agglomerative', 'spectral', 'gaussian_mixture')

**المُرجع:**
- مصفوفة التسميات

**مثال:**
```python
clustering = ClusteringSystem()
labels = clustering.fit_predict(X, n_clusters=3, algorithm='kmeans')
```

##### find_optimal_clusters()

```python
find_optimal_clusters(
    X: Union[pd.DataFrame, np.ndarray],
    algorithm: str = 'kmeans',
    min_clusters: int = 2,
    max_clusters: int = 10
) -> Tuple[np.ndarray, int]
```

البحث عن عدد المجموعات الأمثل.

**المُرجع:**
- (التسميات، أفضل عدد مجموعات)

##### predict_proba()

```python
predict_proba(X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray
```

الحصول على احتمالات الانتماء (للخوارزميات التي تدعم ذلك).

#### الخصائص

- **silhouette_score**: درجة السيلويت
- **calinski_harabasz**: مؤشر Calinski-Harabasz
- **davies_bouldin**: مؤشر Davies-Bouldin

---

## mltools.evaluation

### ModelEvaluator

تقييم شامل للنماذج.

#### المعاملات

```python
ModelEvaluator()
```

#### الطرق الرئيسية

##### evaluate_classification()

```python
evaluate_classification(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray],
    y_proba: Optional[np.ndarray] = None
) -> Dict[str, Any]
```

تقييم نموذج تصنيف.

**المعاملات:**
- **y_true**: القيم الفعلية
- **y_pred**: التنبؤات
- **y_proba**: الاحتمالات (اختياري)

**المُرجع:**
قاموس يحتوي على:
- accuracy: الدقة
- precision: الدقة (Precision)
- recall: الاستدعاء
- f1: F1 Score
- roc_auc: ROC-AUC (إن وجد)
- confusion_matrix: مصفوفة الارتباك
- classification_report: تقرير مفصل

**مثال:**
```python
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)
print(f"الدقة: {results['accuracy']:.4f}")
```

##### evaluate_regression()

```python
evaluate_regression(
    y_true: Union[pd.Series, np.ndarray],
    y_pred: Union[pd.Series, np.ndarray]
) -> Dict[str, float]
```

تقييم نموذج انحدار.

**المُرجع:**
قاموس يحتوي على:
- mse: Mean Squared Error
- rmse: Root Mean Squared Error
- mae: Mean Absolute Error
- r2: R-squared
- mape: Mean Absolute Percentage Error

---

## mltools.exploration

### DataExplorer

استكشاف وتحليل البيانات.

#### المعاملات

```python
DataExplorer(
    data: pd.DataFrame,
    config: Optional[Config] = None
)
```

#### الطرق الرئيسية

##### get_summary_statistics()

```python
get_summary_statistics() -> pd.DataFrame
```

إحصاءات وصفية شاملة.

**المُرجع:**
- DataFrame يحتوي على الإحصاءات لكل عمود

**مثال:**
```python
explorer = DataExplorer(df)
summary = explorer.get_summary_statistics()
print(summary)
```

##### get_correlation_matrix()

```python
get_correlation_matrix(
    method: str = 'pearson'
) -> pd.DataFrame
```

مصفوفة الارتباط.

**المعاملات:**
- **method**: طريقة الحساب ('pearson', 'spearman', 'kendall')

**المُرجع:**
- DataFrame مصفوفة الارتباط

---

## mltools.utils

### Config

نظام الإعدادات.

#### المعاملات

```python
Config(
    random_state: int = 42,
    n_jobs: int = -1,
    verbose: bool = True
)
```

#### الخصائص

- **random_state**: البذرة العشوائية
- **n_jobs**: عدد المعالجات
- **verbose**: عرض التفاصيل
- **preprocessing**: قاموس إعدادات المعالجة
- **splitting**: قاموس إعدادات التقسيم
- **modeling**: قاموس إعدادات النمذجة
- **evaluation**: قاموس إعدادات التقييم
- **visualization**: قاموس إعدادات الرسوم

#### الطرق

##### save()

```python
save(filepath: str) -> None
```

حفظ الإعدادات في ملف JSON.

##### load()

```python
@classmethod
load(cls, filepath: str) -> Config
```

تحميل الإعدادات من ملف JSON.

**مثال:**
```python
config = Config()
config.n_jobs = 4
config.save('config.json')

# لاحقاً
loaded_config = Config.load('config.json')
```

---

### دوال مساعدة

#### save_model()

```python
save_model(
    model: Any,
    filepath: str,
    compress: int = 3
) -> None
```

حفظ نموذج.

**المعاملات:**
- **model**: النموذج
- **filepath**: مسار الملف
- **compress**: مستوى الضغط (0-9)

**مثال:**
```python
from mltools.utils import save_model
save_model(classifier.best_model, 'model.pkl')
```

#### load_model()

```python
load_model(filepath: str) -> Any
```

تحميل نموذج محفوظ.

**مثال:**
```python
from mltools.utils import load_model
model = load_model('model.pkl')
predictions = model.predict(X_test)
```

#### get_logger()

```python
get_logger(name: str) -> logging.Logger
```

الحصول على مسجل.

**مثال:**
```python
from mltools.utils import get_logger
logger = get_logger('MyModule')
logger.info('رسالة معلومات')
```

#### optimize_memory()

```python
optimize_memory(df: pd.DataFrame) -> pd.DataFrame
```

تحسين استخدام الذاكرة.

**مثال:**
```python
from mltools.utils import optimize_memory
df = optimize_memory(df)
```

#### detect_feature_types()

```python
detect_feature_types(df: pd.DataFrame) -> Dict[str, List[str]]
```

اكتشاف أنواع الميزات.

**المُرجع:**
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

## أمثلة سريعة

### مثال 1: تصنيف كامل

```python
from mltools import DataProcessor, Classifier, ModelEvaluator

# معالجة
processor = DataProcessor('data.csv', target_column='target')
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()

# تدريب
classifier = Classifier()
classifier.fit(X_train, y_train, models=['RandomForest'])

# تقييم
predictions = classifier.predict(X_test)
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)
print(results['accuracy'])
```

### مثال 2: تجميع

```python
from mltools import ClusteringSystem

clustering = ClusteringSystem()
labels = clustering.fit_predict(X, n_clusters=3, algorithm='kmeans')
print(f"السيلويت: {clustering.silhouette_score:.4f}")
```

### مثال 3: استكشاف

```python
from mltools import DataExplorer

explorer = DataExplorer(df)
summary = explorer.get_summary_statistics()
correlation = explorer.get_correlation_matrix()
```

---

## أنواع البيانات

### أنواع المدخلات المقبولة

- **DataFrame**: `pd.DataFrame`
- **Array**: `np.ndarray`
- **Series**: `pd.Series`
- **List**: `List[Any]`
- **File paths**: `str` (CSV, Excel, JSON, Parquet, Feather)

### أنواع المُرجعات

- **Arrays**: `np.ndarray`
- **DataFrames**: `pd.DataFrame`
- **Dictionaries**: `Dict[str, Any]`
- **Tuples**: `Tuple[...]`

---

## الإصدار

**الإصدار الحالي**: 1.0.0

---

**السابق:** [أمثلة متقدمة](09_advanced_examples.md) | **العودة إلى:** [الفهرس](README.md)
