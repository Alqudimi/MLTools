# نماذج التجميع (Clustering)

## نظرة عامة

التجميع هو أسلوب تعلم غير مُشرف عليه يقوم بتجميع البيانات المتشابهة معاً. مكتبة MLTools توفر فئة `ClusteringSystem` مع 5 خوارزميات متقدمة.

## الخوارزميات المتاحة

1. **KMeans** - كي مينز (الأكثر شيوعاً)
2. **DBSCAN** - تجميع كثافة
3. **AgglomerativeClustering** - تجميع هرمي
4. **SpectralClustering** - تجميع طيفي
5. **GaussianMixture** - خليط غاوسي

## البدء السريع

```python
from mltools import ClusteringSystem
import pandas as pd

# إنشاء بيانات
from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=300, n_features=4, centers=3, random_state=42)
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])

# تجميع بسيط
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=3, algorithm='kmeans')

print(f"عدد المجموعات: {len(set(labels))}")
print(f"توزيع العينات: {pd.Series(labels).value_counts().to_dict()}")
```

## تحديد عدد المجموعات التلقائي

```python
# البحث عن أفضل عدد مجموعات
clustering = ClusteringSystem()
labels, best_n = clustering.find_optimal_clusters(
    df, 
    algorithm='kmeans',
    min_clusters=2,
    max_clusters=10
)

print(f"أفضل عدد مجموعات: {best_n}")
print(f"درجة السيلويت: {clustering.silhouette_score:.4f}")
```

## خوارزمية KMeans

### الاستخدام الأساسي

```python
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=3, algorithm='kmeans')

# خصائص:
# - سريع وفعال
# - يحتاج لتحديد عدد المجموعات
# - يعمل جيداً مع المجموعات الكروية
# - حساس للقيم الشاذة
```

### مثال متقدم

```python
from mltools import ClusteringSystem
import pandas as pd
from sklearn.datasets import make_blobs

# إنشاء بيانات
X, true_labels = make_blobs(
    n_samples=500, 
    n_features=5, 
    centers=4, 
    random_state=42
)
df = pd.DataFrame(X)

# تجميع KMeans
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=4, algorithm='kmeans')

# تقييم
print(f"درجة السيلويت: {clustering.silhouette_score:.4f}")
print(f"مؤشر Calinski-Harabasz: {clustering.calinski_harabasz:.4f}")
print(f"مؤشر Davies-Bouldin: {clustering.davies_bouldin:.4f}")

# توزيع العينات
print("\nتوزيع العينات على المجموعات:")
distribution = pd.Series(labels).value_counts().sort_index()
for cluster_id, count in distribution.items():
    print(f"  المجموعة {cluster_id}: {count} عينة")
```

## خوارزمية DBSCAN

```python
# تجميع قائم على الكثافة (لا يحتاج لتحديد عدد المجموعات)
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, algorithm='dbscan')

# خصائص:
# - لا يحتاج لتحديد عدد المجموعات
# - يكتشف أشكال مجموعات معقدة
# - يتعامل مع الضوضاء والقيم الشاذة
# - حساس لمعاملات eps و min_samples

# عرض النتائج
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_noise = list(labels).count(-1)
print(f"عدد المجموعات: {n_clusters}")
print(f"نقاط الضوضاء: {n_noise}")
```

## خوارزمية Hierarchical (Agglomerative)

```python
# تجميع هرمي
clustering = ClusteringSystem()
labels = clustering.fit_predict(
    df, 
    n_clusters=3, 
    algorithm='agglomerative'
)

# خصائص:
# - يبني تسلسل هرمي للمجموعات
# - يمكن تصوره بشجرة (dendrogram)
# - لا يحتاج لتحديد عدد المجموعات مسبقاً
# - بطيء مع البيانات الكبيرة
```

## خوارزمية Spectral Clustering

```python
# تجميع طيفي (للمجموعات غير التقليدية)
clustering = ClusteringSystem()
labels = clustering.fit_predict(
    df, 
    n_clusters=3, 
    algorithm='spectral'
)

# خصائص:
# - ممتاز للمجموعات ذات الأشكال المعقدة
# - يستخدم نظرية الرسوم البيانية
# - بطيء مع البيانات الكبيرة
# - يعطي نتائج جيدة مع البيانات غير الخطية
```

## خوارزمية Gaussian Mixture

```python
# خليط غاوسي (احتمالي)
clustering = ClusteringSystem()
labels = clustering.fit_predict(
    df, 
    n_clusters=3, 
    algorithm='gaussian_mixture'
)

# الحصول على الاحتمالات
probabilities = clustering.predict_proba(df)
print("احتمالات الانتماء للمجموعات:")
print(probabilities[:5])

# خصائص:
# - يعطي احتمالات للانتماء
# - مرن في أشكال المجموعات
# - نموذج احتمالي كامل
# - يحتاج لمعاملات دقيقة
```

## تقييم جودة التجميع

### مقاييس التقييم

```python
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=3, algorithm='kmeans')

# 1. درجة السيلويت (Silhouette Score)
# القيم من -1 إلى 1، أعلى = أفضل
print(f"السيلويت: {clustering.silhouette_score:.4f}")

# 2. مؤشر Calinski-Harabasz
# أعلى = أفضل
print(f"Calinski-Harabasz: {clustering.calinski_harabasz:.4f}")

# 3. مؤشر Davies-Bouldin  
# أقل = أفضل
print(f"Davies-Bouldin: {clustering.davies_bouldin:.4f}")
```

### مقارنة الخوارزميات

```python
from mltools import ClusteringSystem
import pandas as pd

# إنشاء بيانات
from sklearn.datasets import make_blobs
X, _ = make_blobs(n_samples=400, n_features=4, centers=3, random_state=42)
df = pd.DataFrame(X)

algorithms = ['kmeans', 'agglomerative', 'spectral', 'gaussian_mixture']
results = {}

print("مقارنة الخوارزميات:")
print("-" * 60)

for algo in algorithms:
    clustering = ClusteringSystem()
    labels = clustering.fit_predict(df, n_clusters=3, algorithm=algo)
    
    results[algo] = {
        'silhouette': clustering.silhouette_score,
        'calinski': clustering.calinski_harabasz,
        'davies': clustering.davies_bouldin
    }
    
    print(f"\n{algo}:")
    print(f"  السيلويت: {clustering.silhouette_score:.4f}")
    print(f"  Calinski: {clustering.calinski_harabasz:.2f}")
    print(f"  Davies: {clustering.davies_bouldin:.4f}")

# أفضل خوارزمية حسب السيلويت
best_algo = max(results.items(), key=lambda x: x[1]['silhouette'])
print(f"\nأفضل خوارزمية: {best_algo[0]}")
```

## البحث عن عدد المجموعات الأمثل

### طريقة Elbow (الكوع)

```python
import matplotlib.pyplot as plt

clustering = ClusteringSystem()

# اختبار أعداد مجموعات مختلفة
scores = []
k_range = range(2, 11)

for k in k_range:
    labels = clustering.fit_predict(df, n_clusters=k, algorithm='kmeans')
    scores.append(clustering.silhouette_score)

# رسم النتائج
plt.figure(figsize=(10, 6))
plt.plot(k_range, scores, 'bo-')
plt.xlabel('عدد المجموعات')
plt.ylabel('درجة السيلويت')
plt.title('تحديد عدد المجموعات الأمثل')
plt.grid(True)
plt.show()

# أفضل عدد
best_k = k_range[scores.index(max(scores))]
print(f"أفضل عدد مجموعات: {best_k}")
```

### البحث التلقائي

```python
# البحث التلقائي عن أفضل عدد
clustering = ClusteringSystem()
labels, best_k = clustering.find_optimal_clusters(
    df,
    algorithm='kmeans',
    min_clusters=2,
    max_clusters=10
)

print(f"أفضل عدد مجموعات: {best_k}")
print(f"درجة السيلويت: {clustering.silhouette_score:.4f}")
```

## إضافة نتائج التجميع للبيانات

```python
# التجميع
clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=3, algorithm='kmeans')

# إضافة المجموعات للبيانات الأصلية
df['cluster'] = labels

# تحليل المجموعات
print("\nخصائص كل مجموعة:")
for cluster_id in range(3):
    cluster_data = df[df['cluster'] == cluster_id]
    print(f"\nالمجموعة {cluster_id}:")
    print(f"  عدد العينات: {len(cluster_data)}")
    print(f"  المتوسطات:")
    print(cluster_data.mean())
```

## مثال تطبيقي: تجميع العملاء

```python
from mltools import ClusteringSystem, DataProcessor
import pandas as pd

# بيانات عملاء (مثال)
df = pd.DataFrame({
    'age': [25, 30, 22, 35, 28, 40, 45, 50, 23, 27],
    'income': [30000, 50000, 25000, 60000, 45000, 80000, 90000, 100000, 28000, 40000],
    'spending': [200, 400, 150, 500, 350, 700, 800, 900, 180, 300]
})

# معالجة البيانات (تطبيع)
processor = DataProcessor(df)
processor.preprocess()

# التجميع
clustering = ClusteringSystem()
labels = clustering.find_optimal_clusters(
    processor.data,
    algorithm='kmeans',
    min_clusters=2,
    max_clusters=5
)

# إضافة التسميات
df['segment'] = labels[0]

# تحليل الشرائح
print("\nتحليل شرائح العملاء:")
for segment in range(max(labels[0]) + 1):
    segment_data = df[df['segment'] == segment]
    print(f"\nالشريحة {segment} ({len(segment_data)} عميل):")
    print(f"  متوسط العمر: {segment_data['age'].mean():.1f}")
    print(f"  متوسط الدخل: {segment_data['income'].mean():.0f}")
    print(f"  متوسط الإنفاق: {segment_data['spending'].mean():.0f}")
```

## نصائح لاختيار الخوارزمية المناسبة

### حسب البيانات

```python
# بيانات كروية متساوية الحجم
algorithm = 'kmeans'

# بيانات ذات كثافات متفاوتة
algorithm = 'dbscan'

# بيانات ذات أشكال معقدة
algorithm = 'spectral'

# حاجة لاحتمالات الانتماء
algorithm = 'gaussian_mixture'

# تحليل هرمي
algorithm = 'agglomerative'
```

### حسب الحجم

```python
# بيانات صغيرة (< 1000)
# جميع الخوارزميات مناسبة

# بيانات متوسطة (1000 - 10,000)
algorithms = ['kmeans', 'dbscan', 'agglomerative']

# بيانات كبيرة (> 10,000)
algorithms = ['kmeans']  # الأسرع
```

## معالجة الأخطاء الشائعة

### خطأ: عدد المجموعات أكبر من العينات

```python
# تأكد من أن n_clusters < n_samples
n_samples = len(df)
n_clusters = min(5, n_samples - 1)

clustering = ClusteringSystem()
labels = clustering.fit_predict(df, n_clusters=n_clusters, algorithm='kmeans')
```

### خطأ: DBSCAN لا يجد مجموعات

```python
# اضبط معاملات eps و min_samples
clustering = ClusteringSystem()

# جرب قيم مختلفة
for eps in [0.3, 0.5, 1.0, 2.0]:
    labels = clustering.fit_predict(df, algorithm='dbscan', eps=eps)
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    print(f"eps={eps}: {n_clusters} مجموعات")
```

## مثال شامل متقدم

```python
from mltools import ClusteringSystem, DataProcessor, DataExplorer
from sklearn.datasets import make_blobs
import pandas as pd

# 1. إنشاء بيانات معقدة
X, _ = make_blobs(n_samples=600, n_features=6, centers=4, 
                  cluster_std=1.5, random_state=42)
df = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(X.shape[1])])

print("=" * 60)
print("تحليل تجميع متقدم")
print("=" * 60)

# 2. استكشاف أولي
explorer = DataExplorer(df)
summary = explorer.get_summary_statistics()
print(f"\nحجم البيانات: {df.shape}")

# 3. معالجة البيانات
processor = DataProcessor(df)
processor.preprocess()

# 4. البحث عن أفضل عدد مجموعات
clustering = ClusteringSystem()
labels, best_k = clustering.find_optimal_clusters(
    processor.data,
    algorithm='kmeans',
    min_clusters=2,
    max_clusters=8
)

print(f"\nأفضل عدد مجموعات: {best_k}")
print(f"درجة السيلويت: {clustering.silhouette_score:.4f}")

# 5. مقارنة خوارزميات
print("\nمقارنة الخوارزميات:")
for algo in ['kmeans', 'agglomerative', 'gaussian_mixture']:
    c = ClusteringSystem()
    l = c.fit_predict(processor.data, n_clusters=best_k, algorithm=algo)
    print(f"  {algo:20s}: {c.silhouette_score:.4f}")

# 6. تحليل المجموعات
df['cluster'] = labels
print("\nتوزيع العينات:")
print(df['cluster'].value_counts().sort_index())

print("\n" + "=" * 60)
print("اكتمل التحليل بنجاح!")
print("=" * 60)
```

---

**السابق:** [نماذج التصنيف](04_classification.md) | **التالي:** [تقييم النماذج](06_evaluation.md)
