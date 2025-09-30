# معالجة البيانات

## نظرة عامة

معالجة البيانات هي الخطوة الأولى والأهم في أي مشروع تعلم آلي. المكتبة توفر فئة `DataProcessor` التي تتعامل مع جميع مهام المعالجة بذكاء وسهولة.

## تحميل البيانات

### من ملفات مختلفة

```python
from mltools import DataProcessor

# من ملف CSV
processor = DataProcessor('data.csv', target_column='target')

# من ملف Excel
processor = DataProcessor('data.xlsx', target_column='target')

# من ملف JSON
processor = DataProcessor('data.json', target_column='target')

# من ملف Parquet
processor = DataProcessor('data.parquet', target_column='target')
```

### من DataFrame مباشرة

```python
import pandas as pd

# إنشاء DataFrame
df = pd.DataFrame({
    'age': [25, 30, 35, 40],
    'salary': [50000, 60000, 70000, 80000],
    'city': ['القاهرة', 'الرياض', 'دبي', 'بيروت'],
    'bought': [0, 1, 1, 0]
})

# إنشاء المعالج
processor = DataProcessor(df, target_column='bought')
```

## التحليل الأولي للبيانات

```python
# تحليل تلقائي للبيانات
processor.analyze_data()

# سيعرض:
# - شكل البيانات (عدد الصفوف والأعمدة)
# - أنواع الميزات (رقمية، فئوية، نصية، تواريخ)
# - عدد القيم المفقودة
# - الإحصاءات الأساسية
```

## معالجة البيانات

### المعالجة التلقائية الشاملة

```python
# معالجة شاملة بإعدادات افتراضية ذكية
processor.preprocess()

# هذا يقوم بـ:
# 1. معالجة القيم المفقودة
# 2. تحويل البيانات الفئوية إلى أرقام
# 3. تطبيع البيانات الرقمية
# 4. معالجة القيم الشاذة
# 5. اختيار الميزات المهمة
```

### المعالجة المخصصة

```python
from mltools import Config

# إنشاء إعدادات مخصصة
config = Config()

# تخصيص معالجة القيم المفقودة
config.preprocessing['handle_missing'] = 'mean'  # mean, median, knn, drop

# تخصيص التطبيع
config.preprocessing['scale_numerical'] = 'standard'  # standard, robust, minmax

# تخصيص معالجة القيم الشاذة
config.preprocessing['remove_outliers'] = True
config.preprocessing['outlier_threshold'] = 0.05

# استخدام الإعدادات المخصصة
processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
```

## معالجة القيم المفقودة

### الاستراتيجيات المتاحة

```python
config = Config()

# 1. التعبئة بالمتوسط (للأعمدة الرقمية)
config.preprocessing['handle_missing'] = 'mean'

# 2. التعبئة بالوسيط (أفضل مع البيانات الشاذة)
config.preprocessing['handle_missing'] = 'median'

# 3. التعبئة بالقيمة الأكثر تكراراً
config.preprocessing['handle_missing'] = 'mode'

# 4. التعبئة باستخدام KNN (ذكية ودقيقة)
config.preprocessing['handle_missing'] = 'knn'

# 5. حذف الصفوف التي تحتوي على قيم مفقودة
config.preprocessing['handle_missing'] = 'drop'

# 6. ذكية (تختار الطريقة الأنسب تلقائياً)
config.preprocessing['handle_missing'] = 'smart'  # افتراضي
```

### مثال عملي

```python
import pandas as pd
import numpy as np

# إنشاء بيانات بها قيم مفقودة
df = pd.DataFrame({
    'age': [25, np.nan, 35, 40, np.nan],
    'salary': [50000, 60000, np.nan, 80000, 90000],
    'city': ['القاهرة', 'الرياض', None, 'بيروت', 'دبي'],
    'target': [0, 1, 1, 0, 1]
})

print("قبل المعالجة:")
print(df.isnull().sum())

# معالجة القيم المفقودة
processor = DataProcessor(df, target_column='target')
processor.preprocess()

print("\nبعد المعالجة:")
print("تم معالجة جميع القيم المفقودة ✓")
```

## تحويل البيانات الفئوية

### تحويل تلقائي

```python
# المكتبة تكتشف الأعمدة الفئوية وتحولها تلقائياً
df = pd.DataFrame({
    'city': ['القاهرة', 'الرياض', 'دبي', 'القاهرة'],
    'gender': ['ذكر', 'أنثى', 'ذكر', 'أنثى'],
    'age': [25, 30, 35, 40],
    'target': [0, 1, 1, 0]
})

processor = DataProcessor(df, target_column='target')
processor.preprocess()
# سيتم تحويل city و gender إلى أرقام تلقائياً
```

### تحويل مخصص

```python
config = Config()

# استخدام Label Encoding (للأعمدة ثنائية أو ترتيبية)
config.preprocessing['encode_categorical'] = 'label'

# استخدام One-Hot Encoding (للأعمدة متعددة القيم)
config.preprocessing['encode_categorical'] = 'onehot'

# تلقائي ذكي (يختار الأنسب)
config.preprocessing['encode_categorical'] = 'smart'  # افتراضي
```

## تطبيع البيانات

### أنواع التطبيع المتاحة

```python
config = Config()

# 1. Standard Scaler (المتوسط=0، الانحراف=1)
config.preprocessing['scale_numerical'] = 'standard'

# 2. Robust Scaler (مقاوم للقيم الشاذة) - مُوصى به
config.preprocessing['scale_numerical'] = 'robust'

# 3. MinMax Scaler (قيم بين 0 و 1)
config.preprocessing['scale_numerical'] = 'minmax'

# 4. ذكي تلقائي (يختار الأنسب حسب البيانات)
config.preprocessing['scale_numerical'] = 'smart'  # افتراضي
```

### مثال مقارنة

```python
import pandas as pd

# بيانات قبل التطبيع
df = pd.DataFrame({
    'age': [20, 25, 30, 35, 40, 100],  # لاحظ القيمة الشاذة 100
    'salary': [30000, 40000, 50000, 60000, 70000, 200000],
    'target': [0, 0, 1, 1, 1, 0]
})

# تطبيع بطريقة Robust (أفضل للبيانات الشاذة)
config = Config()
config.preprocessing['scale_numerical'] = 'robust'

processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
```

## معالجة القيم الشاذة

```python
config = Config()

# تفعيل معالجة القيم الشاذة
config.preprocessing['remove_outliers'] = True

# تحديد نسبة القيم الشاذة المقبولة (2% افتراضياً)
config.preprocessing['outlier_threshold'] = 0.02

processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
```

### كيف تعمل معالجة القيم الشاذة؟

```python
# المكتبة تستخدم طريقة IQR (Interquartile Range)
# 1. تحسب الربيع الأول (Q1) والربيع الثالث (Q3)
# 2. تحسب IQR = Q3 - Q1
# 3. القيم خارج [Q1 - 1.5*IQR, Q3 + 1.5*IQR] تُعتبر شاذة
# 4. تُعالج بالتعويض أو الحذف حسب الإعدادات
```

## تقسيم البيانات

### تقسيم أساسي

```python
# تقسيم إلى تدريب واختبار (80/20 افتراضياً)
X_train, X_test, y_train, y_test = processor.split_data()

print(f"بيانات التدريب: {X_train.shape}")
print(f"بيانات الاختبار: {X_test.shape}")
```

### تقسيم مخصص

```python
config = Config()

# تحديد نسبة بيانات الاختبار
config.splitting['test_size'] = 0.3  # 30% للاختبار

# تفعيل التقسيم الطبقي (للحفاظ على توزيع الفئات)
config.splitting['stratify'] = True

# تفعيل الخلط العشوائي
config.splitting['shuffle'] = True

processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()
```

## اختيار الميزات

```python
config = Config()

# تفعيل اختيار الميزات المهمة
config.preprocessing['feature_selection'] = 'comprehensive'

# أو تحديد عدد الميزات
config.preprocessing['n_features'] = 10  # أفضل 10 ميزات

processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()
```

## تحسين الذاكرة

```python
# المكتبة تحسن استخدام الذاكرة تلقائياً
processor = DataProcessor('large_data.csv', target_column='target')

# تحسين أنواع البيانات لتقليل الذاكرة
processor.optimize_memory()

# عرض الذاكرة المستخدمة
memory_mb = processor.data.memory_usage(deep=True).sum() / 1024**2
print(f"الذاكرة المستخدمة: {memory_mb:.2f} MB")
```

## مثال شامل

```python
from mltools import DataProcessor, Config
import pandas as pd

# إنشاء بيانات معقدة
df = pd.DataFrame({
    'age': [25, None, 35, 40, 200],  # قيمة مفقودة + قيمة شاذة
    'salary': [50000, 60000, None, 80000, 90000],
    'city': ['القاهرة', 'الرياض', 'دبي', None, 'بيروت'],
    'experience': [2, 5, 7, 10, 15],
    'target': [0, 1, 1, 0, 1]
})

print("البيانات الأصلية:")
print(df)
print(f"\nقيم مفقودة: {df.isnull().sum().sum()}")

# معالجة شاملة مخصصة
config = Config()
config.preprocessing['handle_missing'] = 'smart'
config.preprocessing['scale_numerical'] = 'robust'
config.preprocessing['remove_outliers'] = True
config.preprocessing['encode_categorical'] = 'smart'

processor = DataProcessor(df, target_column='target', config=config)
processor.preprocess()

print("\n✓ تمت المعالجة بنجاح")
print(f"شكل البيانات بعد المعالجة: {processor.data.shape}")

# تقسيم البيانات
X_train, X_test, y_train, y_test = processor.split_data()
print(f"\nالتدريب: {X_train.shape}, الاختبار: {X_test.shape}")
```

---

**السابق:** [البدء السريع](02_quick_start.md) | **التالي:** [نماذج التصنيف](04_classification.md)
