# الإعدادات والتخصيص

## نظرة عامة

مكتبة MLTools توفر نظام إعدادات مرن عبر فئة `Config` يتيح لك تخصيص سلوك جميع مكونات المكتبة.

## إنشاء إعدادات أساسية

```python
from mltools import Config

# إنشاء إعدادات بالقيم الافتراضية
config = Config()

# عرض الإعدادات الحالية
print("الإعدادات العامة:")
print(f"  random_state: {config.random_state}")
print(f"  n_jobs: {config.n_jobs}")
print(f"  verbose: {config.verbose}")
```

## الإعدادات العامة

```python
config = Config()

# البذرة العشوائية (لتكرار النتائج)
config.random_state = 42

# عدد المعالجات المستخدمة
config.n_jobs = -1  # -1 = استخدم جميع المعالجات
config.n_jobs = 4   # استخدم 4 معالجات

# تفعيل/إيقاف الرسائل التفصيلية
config.verbose = True   # عرض تفاصيل
config.verbose = False  # عرض الأساسيات فقط
```

## إعدادات المعالجة

### معالجة القيم المفقودة

```python
config = Config()

# استراتيجية المعالجة
config.preprocessing['handle_missing'] = 'smart'     # ذكية (افتراضي)
config.preprocessing['handle_missing'] = 'mean'      # المتوسط
config.preprocessing['handle_missing'] = 'median'    # الوسيط
config.preprocessing['handle_missing'] = 'mode'      # القيمة الأكثر تكراراً
config.preprocessing['handle_missing'] = 'knn'       # KNN Imputer
config.preprocessing['handle_missing'] = 'drop'      # حذف الصفوف

# حد القيم المفقودة (حذف الأعمدة التي تتجاوزه)
config.preprocessing['missing_threshold'] = 0.8  # 80%
```

### التطبيع

```python
config = Config()

# طريقة التطبيع
config.preprocessing['scale_numerical'] = 'robust'    # Robust Scaler (افتراضي)
config.preprocessing['scale_numerical'] = 'standard'  # Standard Scaler
config.preprocessing['scale_numerical'] = 'minmax'    # MinMax Scaler
config.preprocessing['scale_numerical'] = 'smart'     # اختيار ذكي

# يمكن أيضاً إيقاف التطبيع
config.preprocessing['scale_numerical'] = None
```

### تحويل البيانات الفئوية

```python
config = Config()

# طريقة التحويل
config.preprocessing['encode_categorical'] = 'smart'   # ذكي (افتراضي)
config.preprocessing['encode_categorical'] = 'label'   # Label Encoding
config.preprocessing['encode_categorical'] = 'onehot'  # One-Hot Encoding
```

### معالجة القيم الشاذة

```python
config = Config()

# تفعيل/إيقاف معالجة القيم الشاذة
config.preprocessing['remove_outliers'] = True   # معالجة
config.preprocessing['remove_outliers'] = False  # تجاهل

# حد القيم الشاذة
config.preprocessing['outlier_threshold'] = 0.02  # 2%
config.preprocessing['outlier_threshold'] = 0.05  # 5%
```

### اختيار الميزات

```python
config = Config()

# استراتيجية اختيار الميزات
config.preprocessing['feature_selection'] = 'comprehensive'  # شامل (افتراضي)
config.preprocessing['feature_selection'] = 'aggressive'     # عدواني
config.preprocessing['feature_selection'] = 'conservative'   # محافظ
config.preprocessing['feature_selection'] = None             # بدون اختيار

# تحديد عدد الميزات
config.preprocessing['n_features'] = 10  # أفضل 10 ميزات

# نسبة التباين للـ PCA
config.preprocessing['pca_variance'] = 0.95  # 95% من التباين
```

## إعدادات تقسيم البيانات

```python
config = Config()

# نسبة بيانات الاختبار
config.splitting['test_size'] = 0.2   # 20% للاختبار (افتراضي)
config.splitting['test_size'] = 0.3   # 30% للاختبار

# نسبة بيانات التحقق
config.splitting['validation_size'] = 0.1  # 10% للتحقق

# التقسيم الطبقي (للحفاظ على توزيع الفئات)
config.splitting['stratify'] = True   # مع تقسيم طبقي (افتراضي)
config.splitting['stratify'] = False  # بدون

# الخلط العشوائي
config.splitting['shuffle'] = True   # خلط (افتراضي)
config.splitting['shuffle'] = False  # بدون خلط

# عدد طيات التحقق المتقاطع
config.splitting['cv_folds'] = 5  # 5 طيات (افتراضي)
config.splitting['cv_folds'] = 10 # 10 طيات

# استراتيجية التحقق المتقاطع
config.splitting['cv_strategy'] = 'stratified'  # طبقي (افتراضي)
config.splitting['cv_strategy'] = 'kfold'       # عادي
```

## إعدادات النمذجة

```python
config = Config()

# مقياس التقييم
config.modeling['scoring'] = 'f1_weighted'  # F1 موزون (افتراضي)
config.modeling['scoring'] = 'accuracy'     # الدقة
config.modeling['scoring'] = 'roc_auc'      # ROC-AUC
config.modeling['scoring'] = 'precision'    # Precision
config.modeling['scoring'] = 'recall'       # Recall

# عدد طيات CV للنمذجة
config.modeling['cv'] = 5  # 5 طيات (افتراضي)

# عدد التكرارات في RandomSearchCV
config.modeling['n_iter'] = 100  # 100 تكرار (افتراضي)

# طريقة التحسين
config.modeling['optimization_method'] = 'optuna'  # Optuna (افتراضي)
config.modeling['optimization_method'] = 'grid'    # Grid Search
config.modeling['optimization_method'] = 'random'  # Random Search

# تفعيل النماذج الجماعية (Ensemble)
config.modeling['enable_ensemble'] = True   # تفعيل
config.modeling['enable_ensemble'] = False  # إيقاف

# الوقت الأقصى لكل نموذج (بالثواني)
config.modeling['timeout_per_model'] = 3600  # ساعة واحدة (افتراضي)
config.modeling['timeout_per_model'] = 600   # 10 دقائق
```

## إعدادات التقييم

```python
config = Config()

# المقاييس المطلوبة
config.evaluation['metrics'] = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

# توليد الرسوم البيانية
config.evaluation['generate_plots'] = True   # توليد
config.evaluation['generate_plots'] = False  # بدون رسوم

# حفظ النتائج
config.evaluation['save_artifacts'] = True   # حفظ
config.evaluation['save_artifacts'] = False  # بدون حفظ

# حساب فترات الثقة
config.evaluation['compute_confidence_intervals'] = True   # حساب
config.evaluation['compute_confidence_intervals'] = False  # بدون
```

## إعدادات الرسوم البيانية

```python
config = Config()

# رسوم تفاعلية (Plotly)
config.visualization['interactive'] = True   # تفاعلية
config.visualization['interactive'] = False  # ثابتة (Matplotlib)

# حفظ الرسوم
config.visualization['save_plots'] = True   # حفظ
config.visualization['save_plots'] = False  # عرض فقط

# نمط الرسوم
config.visualization['plot_style'] = 'seaborn'   # Seaborn (افتراضي)
config.visualization['plot_style'] = 'default'   # افتراضي
config.visualization['plot_style'] = 'ggplot'    # GGPlot

# حجم الخط
config.visualization['font_size'] = 12  # 12 (افتراضي)

# دقة الصور (DPI)
config.visualization['dpi'] = 300  # 300 (افتراضي)

# مجلد حفظ الرسوم
config.visualization['output_dir'] = 'plots/'  # افتراضي
```

## حفظ واستعادة الإعدادات

### حفظ الإعدادات

```python
config = Config()

# تخصيص الإعدادات
config.random_state = 42
config.n_jobs = 4
config.preprocessing['scale_numerical'] = 'standard'
config.splitting['test_size'] = 0.3

# حفظ في ملف JSON
config.save('my_config.json')
print("تم حفظ الإعدادات ✓")
```

### استعادة الإعدادات

```python
# تحميل الإعدادات المحفوظة
config = Config.load('my_config.json')
print("تم تحميل الإعدادات ✓")

# استخدام الإعدادات
from mltools import DataProcessor
processor = DataProcessor(df, target_column='target', config=config)
```

## إعدادات جاهزة (Presets)

### إعدادات سريعة (للتجربة)

```python
def quick_config():
    """إعدادات للتجربة السريعة"""
    config = Config()
    config.n_jobs = -1
    config.preprocessing['scale_numerical'] = 'robust'
    config.splitting['test_size'] = 0.2
    config.modeling['cv'] = 3
    return config

config = quick_config()
```

### إعدادات دقيقة (للإنتاج)

```python
def production_config():
    """إعدادات للإنتاج"""
    config = Config()
    config.random_state = 42
    config.n_jobs = -1
    config.preprocessing['handle_missing'] = 'smart'
    config.preprocessing['scale_numerical'] = 'robust'
    config.preprocessing['remove_outliers'] = True
    config.splitting['test_size'] = 0.2
    config.splitting['stratify'] = True
    config.modeling['cv'] = 10
    config.modeling['optimization_method'] = 'optuna'
    config.evaluation['save_artifacts'] = True
    return config

config = production_config()
```

### إعدادات للبيانات الكبيرة

```python
def big_data_config():
    """إعدادات للبيانات الكبيرة"""
    config = Config()
    config.n_jobs = -1
    config.preprocessing['scale_numerical'] = 'standard'  # أسرع
    config.splitting['test_size'] = 0.1  # أقل للتوفير
    config.modeling['cv'] = 3  # أقل للسرعة
    config.modeling['n_iter'] = 20  # أقل تكرارات
    config.modeling['timeout_per_model'] = 300  # وقت أقل
    return config

config = big_data_config()
```

## مثال استخدام شامل

```python
from mltools import Config, DataProcessor, Classifier, ModelEvaluator
import pandas as pd
from sklearn.datasets import make_classification

# 1. إنشاء إعدادات مخصصة
config = Config()

# إعدادات عامة
config.random_state = 42
config.n_jobs = 4
config.verbose = True

# إعدادات المعالجة
config.preprocessing['handle_missing'] = 'knn'
config.preprocessing['scale_numerical'] = 'robust'
config.preprocessing['remove_outliers'] = True
config.preprocessing['outlier_threshold'] = 0.05

# إعدادات التقسيم
config.splitting['test_size'] = 0.25
config.splitting['stratify'] = True
config.splitting['cv_folds'] = 10

# إعدادات النمذجة
config.modeling['scoring'] = 'roc_auc'
config.modeling['cv'] = 5
config.modeling['optimization_method'] = 'random'

# 2. حفظ الإعدادات
config.save('project_config.json')
print("تم حفظ الإعدادات")

# 3. استخدام الإعدادات في المشروع
X, y = make_classification(n_samples=1000, n_features=20, random_state=42)
df = pd.DataFrame(X)
df['target'] = y

# معالجة البيانات
processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()

# تدريب النموذج
classifier = Classifier(config=config)
classifier.fit(X_train, y_train, models=['RandomForest'])

# تقييم
predictions = classifier.predict(X_test)
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)

print(f"\nالنتائج باستخدام الإعدادات المخصصة:")
print(f"ROC-AUC: {results['roc_auc']:.4f}")
```

## نصائح للإعدادات

### 1. ابدأ بالافتراضي

```python
# الإعدادات الافتراضية مناسبة لمعظم الحالات
config = Config()
# استخدمها كما هي أولاً
```

### 2. خصص حسب الحاجة

```python
# غيّر فقط ما تحتاج تغييره
config = Config()
config.n_jobs = -1  # فقط هذا
# الباقي يبقى افتراضي
```

### 3. احفظ إعداداتك

```python
# احفظ الإعدادات للمشاريع المهمة
config.save('project_config.json')
# يمكنك استعادتها لاحقاً
```

### 4. اختبر إعدادات مختلفة

```python
# جرب إعدادات مختلفة وقارن
configs = {
    'fast': quick_config(),
    'accurate': production_config(),
    'big_data': big_data_config()
}

for name, cfg in configs.items():
    # جرب كل إعداد وقارن النتائج
    pass
```

## الإعدادات المتقدمة

### إعدادات مخصصة جداً

```python
config = Config()

# يمكنك الوصول لجميع الإعدادات
print("جميع إعدادات المعالجة:")
for key, value in config.preprocessing.items():
    print(f"  {key}: {value}")

# تعديل أي إعداد
config.preprocessing['custom_param'] = 'custom_value'
```

### إعدادات لحالات خاصة

```python
# للبيانات غير المتوازنة
config = Config()
config.splitting['stratify'] = True
config.modeling['scoring'] = 'f1_weighted'

# للبيانات النصية
config = Config()
config.preprocessing['encode_categorical'] = 'label'

# للدقة القصوى
config = Config()
config.modeling['cv'] = 10
config.modeling['n_iter'] = 200
config.modeling['optimization_method'] = 'optuna'
```

---

**السابق:** [استكشاف البيانات](07_exploration.md) | **التالي:** [أمثلة متقدمة](09_advanced_examples.md)
