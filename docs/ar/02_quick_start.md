# دليل البدء السريع

## مثالك الأول مع MLTools

هذا الدليل سيأخذك خطوة بخطوة لبناء أول نموذج تعلم آلي باستخدام MLTools.

## مثال بسيط للتصنيف

### الخطوة 1: استيراد المكتبات

```python
from mltools import DataProcessor, Classifier, ModelEvaluator
import pandas as pd
from sklearn.datasets import make_classification
```

### الخطوة 2: تجهيز البيانات

```python
# إنشاء بيانات تجريبية
X, y = make_classification(n_samples=1000, n_features=20, 
                          n_informative=15, random_state=42)

# تحويل إلى DataFrame
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
df['target'] = y

print(f"شكل البيانات: {df.shape}")
```

### الخطوة 3: معالجة البيانات

```python
# إنشاء معالج البيانات
processor = DataProcessor(df, target_column='target')

# معالجة البيانات تلقائياً
processor.preprocess()

# تقسيم البيانات إلى تدريب واختبار
X_train, X_test, y_train, y_test = processor.split_data()

print(f"بيانات التدريب: {X_train.shape}")
print(f"بيانات الاختبار: {X_test.shape}")
```

### الخطوة 4: تدريب النموذج

```python
# إنشاء المصنف
classifier = Classifier()

# تدريب نماذج متعددة
classifier.fit(
    X_train, y_train,
    models=['RandomForest', 'LogisticRegression'],
    tune_hyperparameters=False  # سريع للتجربة
)

# عرض النتائج
results = classifier.get_results()
for model_name, score in results.items():
    print(f"{model_name}: {score:.4f}")

print(f"أفضل نموذج: {classifier.best_model_name}")
```

### الخطوة 5: التنبؤ والتقييم

```python
# التنبؤ
predictions = classifier.predict(X_test)

# تقييم الأداء
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)

# عرض النتائج
print("\nنتائج التقييم:")
for metric, value in results.items():
    if metric not in ['confusion_matrix', 'classification_report']:
        print(f"{metric}: {value:.4f}")
```

## مثال كامل في ملف واحد

```python
"""
مثال كامل للتصنيف باستخدام MLTools
"""

from mltools import DataProcessor, Classifier, ModelEvaluator, Config
import pandas as pd
from sklearn.datasets import make_classification

def main():
    print("=" * 60)
    print("مثال بسيط لاستخدام MLTools")
    print("=" * 60)
    
    # 1. إنشاء بيانات تجريبية
    print("\n1. إنشاء البيانات...")
    X, y = make_classification(n_samples=500, n_features=15, 
                              n_informative=10, random_state=42)
    df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])
    df['target'] = y
    print(f"   تم إنشاء {df.shape[0]} عينة بـ {df.shape[1]-1} ميزة")
    
    # 2. معالجة البيانات
    print("\n2. معالجة البيانات...")
    processor = DataProcessor(df, target_column='target')
    processor.preprocess()
    X_train, X_test, y_train, y_test = processor.split_data()
    print(f"   التدريب: {len(X_train)} عينة")
    print(f"   الاختبار: {len(X_test)} عينة")
    
    # 3. تدريب النموذج
    print("\n3. تدريب النموذج...")
    classifier = Classifier()
    classifier.fit(X_train, y_train, 
                  models=['RandomForest'], 
                  tune_hyperparameters=False)
    print(f"   تم التدريب بنجاح")
    
    # 4. التقييم
    print("\n4. تقييم النموذج...")
    predictions = classifier.predict(X_test)
    evaluator = ModelEvaluator()
    results = evaluator.evaluate_classification(y_test, predictions)
    
    print(f"\n   الدقة: {results['accuracy']:.4f}")
    print(f"   الدقة (Precision): {results['precision']:.4f}")
    print(f"   الاستدعاء (Recall): {results['recall']:.4f}")
    print(f"   F1 Score: {results['f1']:.4f}")
    
    print("\n" + "=" * 60)
    print("اكتمل المثال بنجاح!")
    print("=" * 60)

if __name__ == "__main__":
    main()
```

## مثال بسيط للتجميع

```python
"""
مثال بسيط للتجميع باستخدام MLTools
"""

from mltools import ClusteringSystem
import pandas as pd
from sklearn.datasets import make_blobs

# 1. إنشاء بيانات
X, _ = make_blobs(n_samples=300, n_features=4, centers=3, random_state=42)
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])

# 2. التجميع
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=3, algorithm='kmeans')

# 3. عرض النتائج
print(f"عدد المجموعات: {len(set(labels))}")
print(f"توزيع العينات: {pd.Series(labels).value_counts().to_dict()}")
print(f"معامل السيلويت: {clustering.silhouette_score:.4f}")
```

## نصائح للبدء

### 1. ابدأ بسيط
- استخدم بيانات صغيرة للتجربة أولاً
- جرب نموذج واحد قبل مقارنة عدة نماذج
- لا تفعّل ضبط المعاملات في البداية

### 2. راجع السجلات (Logs)
المكتبة تسجل جميع العمليات في مجلد `logs/`:
```python
# يمكنك رؤية تفاصيل المعالجة في السجلات
# راجع ملفات .log في مجلد logs/
```

### 3. استخدم الإعدادات الافتراضية
```python
# المكتبة تأتي بإعدادات ذكية افتراضية
processor = DataProcessor(df, target_column='target')
# لا حاجة لضبط معاملات في البداية
```

### 4. جرب الأمثلة الجاهزة
```bash
# المكتبة تحتوي على أمثلة جاهزة
python examples/classification_example.py
python examples/clustering_example.py
python examples/full_pipeline_example.py
```

## الأخطاء الشائعة وحلولها

### خطأ: ModuleNotFoundError
**الحل:** تأكد من تثبيت المكتبة
```bash
pip install -e .
```

### خطأ: البيانات تحتوي على قيم مفقودة
**الحل:** المكتبة تعالجها تلقائياً
```python
processor = DataProcessor(df, target_column='target')
processor.preprocess()  # يعالج القيم المفقودة تلقائياً
```

### خطأ: النموذج يأخذ وقتاً طويلاً
**الحل:** أوقف ضبط المعاملات للتجربة السريعة
```python
classifier.fit(X_train, y_train, tune_hyperparameters=False)
```

## الخطوات التالية

الآن وقد جربت المكتبة، يمكنك:
1. قراءة [دليل معالجة البيانات](03_preprocessing.md) التفصيلي
2. استكشاف [نماذج التصنيف](04_classification.md) المختلفة
3. تعلم [تقييم النماذج](06_evaluation.md) بشكل متقدم
4. مراجعة [الأمثلة المتقدمة](09_advanced_examples.md)

---

**السابق:** [المقدمة والتثبيت](01_introduction.md) | **التالي:** [معالجة البيانات](03_preprocessing.md)
