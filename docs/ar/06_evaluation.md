# تقييم النماذج

## نظرة عامة

تقييم النموذج هو خطوة حاسمة لفهم أداء نموذج التعلم الآلي. مكتبة MLTools توفر فئة `ModelEvaluator` لتقييم شامل ومفصل.

## مقاييس التصنيف

### التقييم الأساسي

```python
from mltools import ModelEvaluator

# إنشاء مقيّم
evaluator = ModelEvaluator()

# تقييم تصنيف
results = evaluator.evaluate_classification(y_test, predictions)

# عرض جميع المقاييس
for metric, value in results.items():
    if metric not in ['confusion_matrix', 'classification_report']:
        print(f"{metric}: {value:.4f}")
```

### المقاييس المتاحة

#### 1. الدقة (Accuracy)

```python
# نسبة التنبؤات الصحيحة من إجمالي التنبؤات
accuracy = results['accuracy']
print(f"الدقة: {accuracy:.4f}")

# متى تستخدمها:
# - عندما تكون الفئات متوازنة
# - عندما تريد مقياس عام بسيط
```

#### 2. الدقة (Precision)

```python
# من كل ما تنبأنا بأنه إيجابي، كم كان فعلاً إيجابي؟
precision = results['precision']
print(f"Precision: {precision:.4f}")

# متى تستخدمها:
# - عندما تريد تقليل الإيجابيات الخاطئة (False Positives)
# - مثال: تشخيص طبي (لا نريد تشخيص خاطئ بمرض)
```

#### 3. الاستدعاء (Recall)

```python
# من كل الحالات الإيجابية الفعلية، كم اكتشفنا؟
recall = results['recall']
print(f"Recall: {recall:.4f}")

# متى تستخدمها:
# - عندما تريد تقليل السلبيات الخاطئة (False Negatives)
# - مثال: كشف الاحتيال (لا نريد تفويت حالة احتيال)
```

#### 4. F1 Score

```python
# متوسط توافقي بين Precision و Recall
f1 = results['f1']
print(f"F1 Score: {f1:.4f}")

# متى تستخدمها:
# - عندما تريد توازن بين Precision و Recall
# - مع البيانات غير المتوازنة
```

#### 5. ROC-AUC

```python
# مساحة تحت منحنى ROC
roc_auc = results['roc_auc']
print(f"ROC-AUC: {roc_auc:.4f}")

# التفسير:
# 0.5 = عشوائي (سيء)
# 0.7-0.8 = مقبول
# 0.8-0.9 = جيد
# 0.9-1.0 = ممتاز

# متى تستخدمها:
# - لتقييم قدرة النموذج على التمييز بين الفئات
# - مع مشاكل التصنيف الثنائي
```

## مصفوفة الارتباك (Confusion Matrix)

```python
import pandas as pd

# الحصول على مصفوفة الارتباك
cm = results['confusion_matrix']
print("مصفوفة الارتباك:")
print(cm)

# تحويل لجدول أجمل
cm_df = pd.DataFrame(
    cm,
    index=[f'فعلي {i}' for i in range(len(cm))],
    columns=[f'متوقع {i}' for i in range(len(cm))]
)
print(cm_df)
```

### فهم مصفوفة الارتباك

```
                متوقع 0    متوقع 1
فعلي 0            TN         FP
فعلي 1            FN         TP

TN = True Negative  (سلبي صحيح)
FP = False Positive (إيجابي خاطئ)
FN = False Negative (سلبي خاطئ)
TP = True Positive  (إيجابي صحيح)
```

### مثال توضيحي

```python
from mltools import ModelEvaluator
import numpy as np

# تنبؤات مثالية
y_true = np.array([0, 0, 1, 1, 0, 1, 1, 0])
y_pred = np.array([0, 0, 1, 1, 0, 1, 1, 0])

evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_true, y_pred)

print("نموذج مثالي:")
print(f"الدقة: {results['accuracy']:.4f}")  # 1.0
print(f"F1: {results['f1']:.4f}")  # 1.0

# تنبؤات سيئة
y_pred_bad = np.array([1, 1, 0, 0, 1, 0, 0, 1])
results_bad = evaluator.evaluate_classification(y_true, y_pred_bad)

print("\nنموذج سيء:")
print(f"الدقة: {results_bad['accuracy']:.4f}")  # 0.0
print(f"F1: {results_bad['f1']:.4f}")  # 0.0
```

## تقرير التصنيف التفصيلي

```python
# تقرير شامل لكل فئة
report = results['classification_report']
print("\nتقرير التصنيف:")
print(report)

# يعرض لكل فئة:
# - Precision
# - Recall  
# - F1-score
# - Support (عدد العينات)
```

## مقاييس الانحدار (Regression)

```python
# لمشاكل الانحدار
results = evaluator.evaluate_regression(y_test, predictions)

print("مقاييس الانحدار:")
print(f"MSE: {results['mse']:.4f}")     # Mean Squared Error
print(f"RMSE: {results['rmse']:.4f}")   # Root Mean Squared Error
print(f"MAE: {results['mae']:.4f}")     # Mean Absolute Error
print(f"R²: {results['r2']:.4f}")       # R-squared
print(f"MAPE: {results['mape']:.4f}")   # Mean Absolute Percentage Error
```

### فهم مقاييس الانحدار

```python
# MSE - متوسط مربع الخطأ
# أعلى = أسوأ، 0 = مثالي
# حساس جداً للقيم الشاذة

# RMSE - جذر متوسط مربع الخطأ  
# بنفس وحدة البيانات الأصلية
# سهل التفسير

# MAE - متوسط الخطأ المطلق
# أقل حساسية للقيم الشاذة من MSE
# سهل الفهم

# R² - معامل التحديد
# من 0 إلى 1، أعلى = أفضل
# 1.0 = تنبؤ مثالي
# 0.0 = بنفس جودة المتوسط

# MAPE - متوسط النسبة المئوية للخطأ المطلق
# نسبة مئوية، أقل = أفضل
# سهل التفسير (مثلاً 5% خطأ)
```

## مقارنة نماذج متعددة

```python
from mltools import Classifier, ModelEvaluator
import pandas as pd

# تدريب نماذج متعددة
classifier = Classifier()
classifier.fit(X_train, y_train, 
              models=['RandomForest', 'LogisticRegression', 'SVM'])

# تقييم كل نموذج
evaluator = ModelEvaluator()
comparison = []

for model_name in ['RandomForest', 'LogisticRegression', 'SVM']:
    # الحصول على النموذج
    model = classifier.models[model_name]
    predictions = model.predict(X_test)
    
    # تقييم
    results = evaluator.evaluate_classification(y_test, predictions)
    
    comparison.append({
        'النموذج': model_name,
        'الدقة': results['accuracy'],
        'Precision': results['precision'],
        'Recall': results['recall'],
        'F1': results['f1'],
        'ROC-AUC': results['roc_auc']
    })

# عرض المقارنة
comparison_df = pd.DataFrame(comparison)
comparison_df = comparison_df.round(4)
print("\nمقارنة النماذج:")
print(comparison_df.to_string(index=False))

# ترتيب حسب F1
comparison_df = comparison_df.sort_values('F1', ascending=False)
print(f"\nأفضل نموذج: {comparison_df.iloc[0]['النموذج']}")
```

## التقييم المتقدم

### التحقق المتقاطع (Cross-Validation)

```python
from sklearn.model_selection import cross_val_score

# تقييم مع التحقق المتقاطع
scores = cross_val_score(model, X, y, cv=5, scoring='f1_weighted')

print("نتائج التحقق المتقاطع:")
print(f"المتوسط: {scores.mean():.4f}")
print(f"الانحراف المعياري: {scores.std():.4f}")
print(f"النطاق: [{scores.min():.4f}, {scores.max():.4f}]")
```

### منحنى ROC

```python
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# حساب منحنى ROC
y_proba = classifier.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

# رسم المنحنى
plt.figure(figsize=(10, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('منحنى ROC')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()
```

### منحنى Precision-Recall

```python
from sklearn.metrics import precision_recall_curve

# حساب المنحنى
precision, recall, thresholds = precision_recall_curve(y_test, y_proba)

# رسم المنحنى
plt.figure(figsize=(10, 6))
plt.plot(recall, precision, color='blue', lw=2)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('منحنى Precision-Recall')
plt.grid(True)
plt.show()
```

## مثال تطبيقي كامل

```python
from mltools import DataProcessor, Classifier, ModelEvaluator
from sklearn.datasets import load_breast_cancer
import pandas as pd

print("=" * 70)
print("مثال تقييم شامل لنموذج تشخيص طبي")
print("=" * 70)

# 1. تحميل البيانات
data = load_breast_cancer()
X, y = data.data, data.target

# 2. معالجة وتقسيم
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nحجم البيانات:")
print(f"  التدريب: {len(X_train)} عينة")
print(f"  الاختبار: {len(X_test)} عينة")
print(f"  توزيع الفئات: {pd.Series(y_train).value_counts().to_dict()}")

# 3. تدريب النموذج
print("\n3. تدريب النماذج...")
classifier = Classifier()
classifier.fit(X_train, y_train, 
              models=['RandomForest', 'LogisticRegression'])

# 4. التقييم الشامل
print("\n4. تقييم النماذج:")
print("-" * 70)

evaluator = ModelEvaluator()

for model_name in ['RandomForest', 'LogisticRegression']:
    model = classifier.models[model_name]
    predictions = model.predict(X_test)
    results = evaluator.evaluate_classification(y_test, predictions)
    
    print(f"\n{model_name}:")
    print(f"  الدقة (Accuracy): {results['accuracy']:.4f}")
    print(f"  الدقة (Precision): {results['precision']:.4f}")
    print(f"  الاستدعاء (Recall): {results['recall']:.4f}")
    print(f"  F1 Score: {results['f1']:.4f}")
    print(f"  ROC-AUC: {results['roc_auc']:.4f}")
    
    print(f"\n  مصفوفة الارتباك:")
    print(results['confusion_matrix'])

print("\n" + "=" * 70)
print(f"أفضل نموذج: {classifier.best_model_name}")
print(f"أفضل درجة: {classifier.best_score:.4f}")
print("=" * 70)
```

## نصائح لتفسير النتائج

### متى يكون النموذج جيد؟

```python
# تصنيف ثنائي
if accuracy > 0.85 and f1 > 0.80 and roc_auc > 0.85:
    print("نموذج ممتاز ✓")
elif accuracy > 0.75 and f1 > 0.70:
    print("نموذج جيد")
elif accuracy > 0.65:
    print("نموذج مقبول")
else:
    print("نموذج يحتاج تحسين")
```

### إشارات تحذيرية

```python
# 1. فرق كبير بين Precision و Recall
if abs(precision - recall) > 0.2:
    print("⚠️ النموذج غير متوازن")

# 2. دقة عالية لكن F1 منخفض
if accuracy > 0.9 and f1 < 0.7:
    print("⚠️ البيانات غير متوازنة، لا تثق بالدقة فقط")

# 3. أداء مثالي جداً
if accuracy > 0.99:
    print("⚠️ قد يكون هناك تسرب للبيانات أو إفراط في التعلم")
```

## حفظ نتائج التقييم

```python
import json

# حفظ النتائج
results_to_save = {
    'model_name': 'RandomForest',
    'accuracy': float(results['accuracy']),
    'precision': float(results['precision']),
    'recall': float(results['recall']),
    'f1': float(results['f1']),
    'roc_auc': float(results['roc_auc'])
}

with open('evaluation_results.json', 'w', encoding='utf-8') as f:
    json.dump(results_to_save, f, indent=2, ensure_ascii=False)

print("تم حفظ نتائج التقييم ✓")
```

---

**السابق:** [نماذج التجميع](05_clustering.md) | **التالي:** [استكشاف البيانات](07_exploration.md)
