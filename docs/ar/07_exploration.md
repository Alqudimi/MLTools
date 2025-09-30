# استكشاف البيانات

## نظرة عامة

استكشاف البيانات (EDA - Exploratory Data Analysis) هو خطوة أساسية لفهم بياناتك قبل بناء النماذج. مكتبة MLTools توفر فئة `DataExplorer` لتسهيل هذه العملية.

## البدء السريع

```python
from mltools import DataExplorer
import pandas as pd

# إنشاء بيانات
df = pd.DataFrame({
    'age': [25, 30, 35, 40, 45, 50],
    'salary': [50000, 60000, 70000, 80000, 90000, 100000],
    'experience': [2, 5, 7, 10, 12, 15]
})

# إنشاء مستكشف البيانات
explorer = DataExplorer(df)

# الحصول على ملخص شامل
summary = explorer.get_summary_statistics()
print(summary)
```

## الإحصاءات الوصفية

### ملخص إحصائي شامل

```python
# احصاءات تفصيلية لكل عمود
summary = explorer.get_summary_statistics()

# يتضمن:
# - count: عدد القيم
# - mean: المتوسط
# - std: الانحراف المعياري
# - min: أصغر قيمة
# - 25%: الربيع الأول
# - 50%: الوسيط
# - 75%: الربيع الثالث
# - max: أكبر قيمة
# - missing: عدد القيم المفقودة
# - missing_percent: نسبة القيم المفقودة

print(summary)
```

### إحصاءات مخصصة

```python
# احصاءات محددة
stats = {
    'المتوسط': df.mean(),
    'الوسيط': df.median(),
    'الانحراف': df.std(),
    'الأصغر': df.min(),
    'الأكبر': df.max()
}

for stat_name, values in stats.items():
    print(f"\n{stat_name}:")
    print(values)
```

## تحليل القيم المفقودة

```python
import numpy as np

# إنشاء بيانات بها قيم مفقودة
df = pd.DataFrame({
    'age': [25, np.nan, 35, 40, np.nan],
    'salary': [50000, 60000, np.nan, 80000, 90000],
    'city': ['القاهرة', 'الرياض', None, 'بيروت', 'دبي']
})

explorer = DataExplorer(df)

# تحليل القيم المفقودة
print("تحليل القيم المفقودة:")
print(f"إجمالي القيم المفقودة: {df.isnull().sum().sum()}")
print(f"\nلكل عمود:")
print(df.isnull().sum())
print(f"\nالنسب المئوية:")
print((df.isnull().sum() / len(df) * 100).round(2))
```

## تحليل الارتباطات

### مصفوفة الارتباط

```python
# حساب الارتباط بين الأعمدة الرقمية
correlation = explorer.get_correlation_matrix()

print("مصفوفة الارتباط:")
print(correlation)

# القيم من -1 إلى 1:
# 1.0: ارتباط إيجابي تام
# 0.0: لا يوجد ارتباط
# -1.0: ارتباط سلبي تام
```

### رسم مصفوفة الارتباط

```python
import matplotlib.pyplot as plt
import seaborn as sns

# رسم خريطة حرارية للارتباط
plt.figure(figsize=(10, 8))
sns.heatmap(correlation, annot=True, cmap='coolwarm', 
            center=0, fmt='.2f', square=True)
plt.title('مصفوفة الارتباط')
plt.tight_layout()
plt.show()
```

### إيجاد أقوى الارتباطات

```python
# البحث عن الارتباطات القوية
def find_strong_correlations(corr_matrix, threshold=0.7):
    strong_corr = []
    
    for i in range(len(corr_matrix)):
        for j in range(i+1, len(corr_matrix)):
            if abs(corr_matrix.iloc[i, j]) > threshold:
                strong_corr.append({
                    'var1': corr_matrix.index[i],
                    'var2': corr_matrix.columns[j],
                    'correlation': corr_matrix.iloc[i, j]
                })
    
    return pd.DataFrame(strong_corr)

correlation = explorer.get_correlation_matrix()
strong = find_strong_correlations(correlation, threshold=0.7)
print("الارتباطات القوية:")
print(strong)
```

## تحليل التوزيعات

### توزيع متغير واحد

```python
import matplotlib.pyplot as plt

# رسم توزيع
column = 'age'
plt.figure(figsize=(10, 6))
plt.hist(df[column], bins=20, edgecolor='black', alpha=0.7)
plt.xlabel(column)
plt.ylabel('التكرار')
plt.title(f'توزيع {column}')
plt.grid(True, alpha=0.3)
plt.show()

# إحصاءات التوزيع
print(f"\nإحصاءات {column}:")
print(f"  الوسط: {df[column].mean():.2f}")
print(f"  الوسيط: {df[column].median():.2f}")
print(f"  الانحراف: {df[column].std():.2f}")
print(f"  الالتواء: {df[column].skew():.2f}")
```

### رسم box plot

```python
# صندوق وخطوط (Box Plot)
plt.figure(figsize=(10, 6))
df.boxplot(column=['age', 'salary', 'experience'])
plt.ylabel('القيمة')
plt.title('توزيع المتغيرات')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
```

## الرسوم البيانية

### رسم مبعثر (Scatter Plot)

```python
# العلاقة بين متغيرين
plt.figure(figsize=(10, 6))
plt.scatter(df['experience'], df['salary'], alpha=0.6)
plt.xlabel('سنوات الخبرة')
plt.ylabel('الراتب')
plt.title('العلاقة بين الخبرة والراتب')
plt.grid(True, alpha=0.3)
plt.show()
```

### مصفوفة رسوم مبعثرة

```python
# رسم العلاقات بين جميع المتغيرات
pd.plotting.scatter_matrix(df, figsize=(12, 12), 
                          diagonal='hist', alpha=0.6)
plt.tight_layout()
plt.show()
```

### رسوم Pair Plot

```python
import seaborn as sns

# رسم متقدم باستخدام seaborn
sns.pairplot(df, diag_kind='kde', corner=True)
plt.tight_layout()
plt.show()
```

## تحليل المتغيرات الفئوية

```python
# بيانات بمتغيرات فئوية
df_cat = pd.DataFrame({
    'city': ['القاهرة', 'الرياض', 'دبي', 'القاهرة', 'الرياض', 
             'بيروت', 'دبي', 'القاهرة'],
    'gender': ['ذكر', 'أنثى', 'ذكر', 'أنثى', 'ذكر', 'أنثى', 'ذكر', 'أنثى'],
    'bought': [1, 0, 1, 1, 0, 1, 1, 0]
})

# تكرار القيم
print("توزيع المدن:")
print(df_cat['city'].value_counts())

# رسم بياني
df_cat['city'].value_counts().plot(kind='bar')
plt.xlabel('المدينة')
plt.ylabel('العدد')
plt.title('توزيع العينات حسب المدينة')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

## تحليل العلاقات المتقاطعة

```python
# جدول تقاطعي
crosstab = pd.crosstab(df_cat['city'], df_cat['bought'])
print("جدول تقاطعي:")
print(crosstab)

# رسم الجدول التقاطعي
crosstab.plot(kind='bar', stacked=True)
plt.xlabel('المدينة')
plt.ylabel('العدد')
plt.title('العلاقة بين المدينة والشراء')
plt.legend(['لم يشتر', 'اشترى'])
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
```

## اكتشاف القيم الشاذة

### طريقة IQR

```python
def find_outliers_iqr(data, column):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = data[(data[column] < lower_bound) | 
                   (data[column] > upper_bound)]
    
    return outliers, lower_bound, upper_bound

# اكتشاف القيم الشاذة
outliers, lower, upper = find_outliers_iqr(df, 'salary')
print(f"نطاق القيم الطبيعية: [{lower:.0f}, {upper:.0f}]")
print(f"عدد القيم الشاذة: {len(outliers)}")
if len(outliers) > 0:
    print("القيم الشاذة:")
    print(outliers)
```

### طريقة Z-Score

```python
from scipy import stats

def find_outliers_zscore(data, column, threshold=3):
    z_scores = np.abs(stats.zscore(data[column].dropna()))
    outliers = data[z_scores > threshold]
    return outliers

outliers = find_outliers_zscore(df, 'salary', threshold=3)
print(f"عدد القيم الشاذة (Z-score): {len(outliers)}")
```

## تقرير استكشافي شامل

```python
from mltools import DataExplorer
import pandas as pd

def comprehensive_eda(df):
    """تقرير استكشافي شامل"""
    
    print("=" * 70)
    print("تقرير استكشاف البيانات الشامل")
    print("=" * 70)
    
    # 1. معلومات عامة
    print("\n1. معلومات عامة:")
    print(f"   عدد الصفوف: {len(df)}")
    print(f"   عدد الأعمدة: {len(df.columns)}")
    print(f"   الذاكرة المستخدمة: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # 2. أنواع البيانات
    print("\n2. أنواع البيانات:")
    print(df.dtypes.value_counts())
    
    # 3. القيم المفقودة
    print("\n3. القيم المفقودة:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("   لا توجد قيم مفقودة ✓")
    
    # 4. الإحصاءات الوصفية
    print("\n4. الإحصاءات الوصفية:")
    explorer = DataExplorer(df)
    summary = explorer.get_summary_statistics()
    print(summary)
    
    # 5. القيم المكررة
    duplicates = df.duplicated().sum()
    print(f"\n5. الصفوف المكررة: {duplicates}")
    
    # 6. القيم الفريدة للأعمدة الفئوية
    print("\n6. القيم الفريدة:")
    for col in df.select_dtypes(include=['object']).columns:
        print(f"   {col}: {df[col].nunique()} قيمة فريدة")
    
    # 7. الارتباطات القوية
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        print("\n7. الارتباطات القوية (> 0.7):")
        corr = explorer.get_correlation_matrix()
        for i in range(len(corr)):
            for j in range(i+1, len(corr)):
                if abs(corr.iloc[i, j]) > 0.7:
                    print(f"   {corr.index[i]} <-> {corr.columns[j]}: {corr.iloc[i, j]:.2f}")
    
    print("\n" + "=" * 70)
    print("انتهى التقرير")
    print("=" * 70)

# استخدام
comprehensive_eda(df)
```

## مثال تطبيقي كامل

```python
from mltools import DataExplorer
from sklearn.datasets import load_iris
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# تحميل بيانات حقيقية
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target
df['species_name'] = df['species'].map({0: 'Setosa', 1: 'Versicolor', 2: 'Virginica'})

print("=" * 70)
print("استكشاف بيانات Iris")
print("=" * 70)

# 1. نظرة عامة
print("\n1. نظرة عامة:")
print(df.head())
print(f"\nالشكل: {df.shape}")

# 2. إحصاءات وصفية
print("\n2. الإحصاءات الوصفية:")
explorer = DataExplorer(df.drop(['species', 'species_name'], axis=1))
summary = explorer.get_summary_statistics()
print(summary)

# 3. توزيع الأنواع
print("\n3. توزيع الأنواع:")
print(df['species_name'].value_counts())

# 4. الارتباطات
print("\n4. مصفوفة الارتباط:")
correlation = explorer.get_correlation_matrix()
print(correlation)

# 5. رسوم بيانية
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# Histogram
df['sepal length (cm)'].hist(ax=axes[0, 0], bins=20, edgecolor='black')
axes[0, 0].set_title('توزيع طول السبلة')
axes[0, 0].set_xlabel('طول السبلة (cm)')
axes[0, 0].set_ylabel('التكرار')

# Box plot
df.boxplot(column=['sepal length (cm)', 'sepal width (cm)', 
                   'petal length (cm)', 'petal width (cm)'], 
          ax=axes[0, 1])
axes[0, 1].set_title('صندوق وخطوط للميزات')
axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=45)

# Scatter plot
for species in df['species_name'].unique():
    species_data = df[df['species_name'] == species]
    axes[1, 0].scatter(species_data['sepal length (cm)'], 
                      species_data['petal length (cm)'], 
                      label=species, alpha=0.6)
axes[1, 0].set_xlabel('طول السبلة')
axes[1, 0].set_ylabel('طول البتلة')
axes[1, 0].set_title('العلاقة بين طول السبلة والبتلة')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Correlation heatmap
sns.heatmap(correlation, annot=True, cmap='coolwarm', 
            center=0, fmt='.2f', ax=axes[1, 1])
axes[1, 1].set_title('خريطة حرارية للارتباط')

plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("اكتمل الاستكشاف!")
print("=" * 70)
```

## نصائح للاستكشاف الفعال

### 1. ابدأ بنظرة عامة

```python
# دائماً ابدأ بهذه الأوامر
print(df.shape)
print(df.info())
print(df.describe())
print(df.head())
```

### 2. افحص القيم المفقودة أولاً

```python
# القيم المفقودة يمكن أن تؤثر على التحليل
missing = df.isnull().sum()
if missing.sum() > 0:
    print("⚠️ يوجد قيم مفقودة")
    print(missing[missing > 0])
```

### 3. افهم التوزيعات

```python
# التوزيعات تخبرك الكثير عن البيانات
df.hist(figsize=(15, 10), bins=20)
plt.tight_layout()
plt.show()
```

### 4. ابحث عن العلاقات

```python
# الارتباطات تكشف عن علاقات مخفية
correlation = df.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.show()
```

### 5. اكتشف القيم الشاذة

```python
# القيم الشاذة قد تؤثر على النموذج
df.boxplot(figsize=(15, 6))
plt.xticks(rotation=45)
plt.show()
```

---

**السابق:** [تقييم النماذج](06_evaluation.md) | **التالي:** [الإعدادات والتخصيص](08_configuration.md)
