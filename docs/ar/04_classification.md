# نماذج التصنيف

## نظرة عامة

مكتبة MLTools توفر فئة `Classifier` التي تتيح لك استخدام 9 خوارزميات تصنيف مختلفة مع إمكانية ضبط المعاملات تلقائياً ومقارنة النتائج.

## الخوارزميات المتاحة

1. **RandomForest** - غابة عشوائية (موصى به)
2. **GradientBoosting** - تعزيز متدرج
3. **AdaBoost** - تعزيز تكيفي  
4. **ExtraTrees** - أشجار إضافية
5. **LogisticRegression** - انحدار لوجستي
6. **SVM** - آلة المتجهات الداعمة
7. **KNN** - أقرب الجيران
8. **DecisionTree** - شجرة القرار
9. **NaiveBayes** - بايز الساذج

## البدء السريع

### تدريب نموذج واحد

```python
from mltools import Classifier

# إنشاء مصنف
classifier = Classifier()

# تدريب نموذج واحد
classifier.fit(X_train, y_train, models=['RandomForest'])

# التنبؤ
predictions = classifier.predict(X_test)
```

### تدريب ومقارنة نماذج متعددة

```python
# تدريب عدة نماذج
classifier = Classifier()
classifier.fit(
    X_train, y_train,
    models=['RandomForest', 'LogisticRegression', 'SVM']
)

# عرض نتائج المقارنة
results = classifier.get_results()
for model_name, score in results.items():
    print(f"{model_name}: {score:.4f}")

# أفضل نموذج
print(f"\nأفضل نموذج: {classifier.best_model_name}")
print(f"أفضل درجة: {classifier.best_score:.4f}")
```

## ضبط المعاملات التلقائي

### التفعيل والإيقاف

```python
# بدون ضبط معاملات (سريع)
classifier.fit(
    X_train, y_train,
    models=['RandomForest'],
    tune_hyperparameters=False
)

# مع ضبط معاملات (أبطأ لكن أفضل)
classifier.fit(
    X_train, y_train,
    models=['RandomForest'],
    tune_hyperparameters=True
)
```

### طرق البحث

```python
from mltools import Config

config = Config()

# GridSearch - بحث شامل (بطيء لكن دقيق)
config.modeling['search_method'] = 'grid'

# RandomSearch - بحث عشوائي (أسرع)
config.modeling['search_method'] = 'random'

classifier = Classifier(config=config)
```

## التحقق المتقاطع (Cross-Validation)

```python
config = Config()

# عدد الطيات (Folds)
config.splitting['cv_folds'] = 5  # 5 افتراضياً

# نوع التحقق المتقاطع
config.splitting['cv_strategy'] = 'stratified'  # يحافظ على توزيع الفئات

classifier = Classifier(config=config)
classifier.fit(X_train, y_train, models=['RandomForest'])

# عرض نتائج CV
print(f"متوسط الدرجة: {classifier.cv_scores_['RandomForest'].mean():.4f}")
print(f"الانحراف المعياري: {classifier.cv_scores_['RandomForest'].std():.4f}")
```

## أمثلة تفصيلية لكل خوارزمية

### 1. Random Forest

```python
# أفضل للمشاكل المعقدة والبيانات الكبيرة
classifier = Classifier()
classifier.fit(X_train, y_train, models=['RandomForest'])

# مميزات:
# - دقة عالية
# - يتعامل مع البيانات غير الخطية
# - مقاوم للإفراط في التعلم
# - يعطي أهمية الميزات
```

### 2. Logistic Regression

```python
# أفضل للمشاكل الخطية البسيطة
classifier = Classifier()
classifier.fit(X_train, y_train, models=['LogisticRegression'])

# مميزات:
# - سريع جداً
# - سهل التفسير
# - يعمل جيداً مع البيانات الخطية
# - قليل الموارد
```

### 3. Support Vector Machine (SVM)

```python
# أفضل للبيانات متوسطة الحجم والمشاكل المعقدة
classifier = Classifier()
classifier.fit(X_train, y_train, models=['SVM'])

# مميزات:
# - فعال في الفضاءات عالية الأبعاد
# - يعمل جيداً مع البيانات غير الخطية
# - مقاوم للإفراط في التعلم
# - بطيء مع البيانات الكبيرة
```

### 4. Gradient Boosting

```python
# أفضل لأعلى دقة ممكنة
classifier = Classifier()
classifier.fit(X_train, y_train, models=['GradientBoosting'])

# مميزات:
# - دقة عالية جداً
# - يتعامل مع العلاقات المعقدة
# - يتطلب ضبط دقيق للمعاملات
# - بطيء نسبياً
```

### 5. K-Nearest Neighbors (KNN)

```python
# أفضل للبيانات الصغيرة والبسيطة
classifier = Classifier()
classifier.fit(X_train, y_train, models=['KNN'])

# مميزات:
# - بسيط وسهل الفهم
# - لا يحتاج تدريب
# - بطيء في التنبؤ
# - حساس للمقياس
```

## مثال مقارنة شاملة

```python
from mltools import Classifier, DataProcessor
from sklearn.datasets import make_classification
import pandas as pd

# 1. إنشاء بيانات
X, y = make_classification(n_samples=1000, n_features=20, 
                          n_informative=15, random_state=42)
df = pd.DataFrame(X)
df['target'] = y

# 2. معالجة البيانات
processor = DataProcessor(df, target_column='target')
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()

# 3. تدريب جميع النماذج
print("تدريب النماذج...")
classifier = Classifier()
classifier.fit(
    X_train, y_train,
    models=['RandomForest', 'LogisticRegression', 'SVM', 
            'GradientBoosting', 'KNN'],
    tune_hyperparameters=False  # سريع للمقارنة
)

# 4. عرض النتائج
print("\nنتائج المقارنة:")
print("-" * 50)
results = classifier.get_results()
for model_name, score in sorted(results.items(), 
                                key=lambda x: x[1], 
                                reverse=True):
    print(f"{model_name:20s}: {score:.4f}")

print("-" * 50)
print(f"أفضل نموذج: {classifier.best_model_name}")
print(f"أفضل درجة: {classifier.best_score:.4f}")
```

## التنبؤ باحتمالات الفئات

```python
# التنبؤ بالفئة
predictions = classifier.predict(X_test)
print("الفئات المتوقعة:", predictions[:5])

# التنبؤ بالاحتمالات
probabilities = classifier.predict_proba(X_test)
print("الاحتمالات:", probabilities[:5])
```

## حفظ واستعادة النماذج

```python
from mltools.utils import save_model, load_model

# حفظ النموذج
save_model(classifier.best_model, 'my_model.pkl')
print("تم حفظ النموذج ✓")

# استعادة النموذج
loaded_model = load_model('my_model.pkl')
predictions = loaded_model.predict(X_test)
print("تم تحميل النموذج واستخدامه ✓")
```

## استخراج أهمية الميزات

```python
# للنماذج التي تدعم أهمية الميزات
if hasattr(classifier.best_model, 'feature_importances_'):
    importances = classifier.best_model.feature_importances_
    
    # إنشاء DataFrame للأهمية
    feature_imp = pd.DataFrame({
        'feature': range(len(importances)),
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    print("\nأهم 5 ميزات:")
    print(feature_imp.head())
```

## إعدادات متقدمة

```python
from mltools import Config

config = Config()

# عدد عمليات المعالجة المتوازية
config.n_jobs = 4  # -1 لاستخدام جميع المعالجات

# مقياس التقييم
config.modeling['scoring'] = 'f1_weighted'  # f1, accuracy, roc_auc, etc.

# عدد التكرارات في RandomSearch
config.modeling['n_iter'] = 50

# الوقت الأقصى لكل نموذج (بالثواني)
config.modeling['timeout_per_model'] = 600

classifier = Classifier(config=config)
```

## نصائح لاختيار النموذج المناسب

### حسب حجم البيانات

```python
# بيانات صغيرة (< 1000 عينة)
models = ['LogisticRegression', 'KNN', 'DecisionTree']

# بيانات متوسطة (1000 - 100,000 عينة)
models = ['RandomForest', 'SVM', 'LogisticRegression']

# بيانات كبيرة (> 100,000 عينة)
models = ['LogisticRegression', 'RandomForest']
```

### حسب نوع المشكلة

```python
# مشكلة خطية بسيطة
models = ['LogisticRegression']

# مشكلة معقدة غير خطية
models = ['RandomForest', 'GradientBoosting', 'SVM']

# حاجة لدقة عالية جداً
models = ['GradientBoosting', 'RandomForest']

# حاجة لسرعة عالية
models = ['LogisticRegression', 'DecisionTree']
```

## مثال كامل متقدم

```python
from mltools import Classifier, ModelEvaluator, Config
from sklearn.datasets import load_breast_cancer
import pandas as pd

# تحميل بيانات حقيقية
data = load_breast_cancer()
X, y = data.data, data.target

# تقسيم البيانات
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# إعدادات مخصصة
config = Config()
config.n_jobs = -1
config.modeling['scoring'] = 'roc_auc'

# تدريب ومقارنة
classifier = Classifier(config=config)
classifier.fit(
    X_train, y_train,
    models=['RandomForest', 'LogisticRegression', 'SVM'],
    tune_hyperparameters=True  # ضبط معاملات
)

# التقييم التفصيلي
predictions = classifier.predict(X_test)
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)

print("\nالنتائج النهائية:")
print(f"أفضل نموذج: {classifier.best_model_name}")
print(f"الدقة: {results['accuracy']:.4f}")
print(f"F1 Score: {results['f1']:.4f}")
print(f"ROC-AUC: {results['roc_auc']:.4f}")
```

---

**السابق:** [معالجة البيانات](03_preprocessing.md) | **التالي:** [نماذج التجميع](05_clustering.md)
