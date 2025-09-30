# أمثلة متقدمة

## نظرة عامة

هذا الفصل يحتوي على أمثلة تطبيقية كاملة ومتقدمة توضح كيفية استخدام جميع مكونات المكتبة معاً في سيناريوهات واقعية.

## مثال 1: مسار عمل كامل للتصنيف

### السيناريو: التنبؤ بنجاح الطلاب

```python
"""
مثال كامل: التنبؤ بنجاح الطلاب الدراسي
"""

from mltools import (DataProcessor, Classifier, ModelEvaluator, 
                     DataExplorer, FeatureEngineer, Config)
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

print("=" * 70)
print("مشروع: التنبؤ بنجاح الطلاب")
print("=" * 70)

# الخطوة 1: إنشاء/تحميل البيانات
print("\n1. تحميل البيانات...")
# في الواقع، ستقوم بتحميل من ملف CSV
# df = pd.read_csv('students_data.csv')
# للتوضيح، سنستخدم بيانات تجريبية
X, y = make_classification(
    n_samples=1000, 
    n_features=15, 
    n_informative=12,
    n_redundant=2,
    random_state=42
)

df = pd.DataFrame(X, columns=[
    'attendance', 'study_hours', 'prev_grade', 'assignments',
    'participation', 'quiz_scores', 'midterm', 'homework',
    'projects', 'extra_credit', 'absences', 'tardiness',
    'parent_support', 'tutoring', 'sleep_hours'
])
df['passed'] = y

print(f"   حجم البيانات: {df.shape}")
print(f"   الطلاب الناجحون: {(y == 1).sum()}")
print(f"   الطلاب الراسبون: {(y == 0).sum()}")

# الخطوة 2: استكشاف البيانات
print("\n2. استكشاف البيانات...")
explorer = DataExplorer(df)

# إحصاءات أساسية
summary = explorer.get_summary_statistics()
print("   تم إنشاء الإحصاءات الوصفية")

# الارتباطات
correlation = explorer.get_correlation_matrix()
top_corr = correlation['attendance'].sort_values(ascending=False)[1:4]
print(f"   أكثر الميزات ارتباطاً بالحضور: {list(top_corr.index)}")

# الخطوة 3: إعداد الإعدادات
print("\n3. إعداد الإعدادات...")
config = Config()
config.random_state = 42
config.n_jobs = -1
config.preprocessing['scale_numerical'] = 'robust'
config.preprocessing['remove_outliers'] = True
config.splitting['test_size'] = 0.2
config.splitting['stratify'] = True
config.modeling['scoring'] = 'f1_weighted'
print("   تم إعداد الإعدادات المخصصة")

# الخطوة 4: معالجة البيانات
print("\n4. معالجة البيانات...")
processor = DataProcessor(df, target_column='passed', config=config)
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()
print(f"   التدريب: {X_train.shape[0]} عينة")
print(f"   الاختبار: {X_test.shape[0]} عينة")

# الخطوة 5: هندسة الميزات
print("\n5. هندسة الميزات...")
engineer = FeatureEngineer()
X_train_eng = engineer.create_polynomial_features(
    X_train, degree=2, include_interaction=True
)
X_test_eng = engineer.transform(X_test)
print(f"   الميزات بعد الهندسة: {X_train_eng.shape[1]}")

# الخطوة 6: تدريب النماذج
print("\n6. تدريب ومقارنة النماذج...")
classifier = Classifier(config=config)
classifier.fit(
    X_train_eng, y_train,
    models=['RandomForest', 'GradientBoosting', 'LogisticRegression'],
    tune_hyperparameters=True
)

# عرض المقارنة
results = classifier.get_results()
print("\n   نتائج المقارنة:")
for model_name, score in sorted(results.items(), 
                                key=lambda x: x[1], 
                                reverse=True):
    print(f"     {model_name:20s}: {score:.4f}")

print(f"\n   أفضل نموذج: {classifier.best_model_name}")

# الخطوة 7: التنبؤ والتقييم
print("\n7. التقييم على بيانات الاختبار...")
predictions = classifier.predict(X_test_eng)
evaluator = ModelEvaluator()
eval_results = evaluator.evaluate_classification(y_test, predictions)

print(f"\n   النتائج النهائية:")
print(f"     الدقة (Accuracy): {eval_results['accuracy']:.4f}")
print(f"     الدقة (Precision): {eval_results['precision']:.4f}")
print(f"     الاستدعاء (Recall): {eval_results['recall']:.4f}")
print(f"     F1 Score: {eval_results['f1']:.4f}")
print(f"     ROC-AUC: {eval_results['roc_auc']:.4f}")

print(f"\n   مصفوفة الارتباك:")
print(eval_results['confusion_matrix'])

# الخطوة 8: حفظ النموذج
from mltools.utils import save_model
save_model(classifier.best_model, 'student_success_model.pkl')
print("\n8. تم حفظ النموذج ✓")

print("\n" + "=" * 70)
print("اكتمل المشروع بنجاح!")
print("=" * 70)
```

## مثال 2: تجميع العملاء

### السيناريو: تقسيم قاعدة العملاء

```python
"""
مثال كامل: تجميع العملاء لحملات تسويقية مستهدفة
"""

from mltools import ClusteringSystem, DataProcessor, DataExplorer
import pandas as pd
import numpy as np

print("=" * 70)
print("مشروع: تجميع العملاء")
print("=" * 70)

# الخطوة 1: إنشاء بيانات العملاء
print("\n1. تحميل بيانات العملاء...")
np.random.seed(42)

n_customers = 500
customers = pd.DataFrame({
    'customer_id': range(1, n_customers + 1),
    'age': np.random.randint(18, 70, n_customers),
    'annual_income': np.random.randint(20000, 150000, n_customers),
    'spending_score': np.random.randint(1, 100, n_customers),
    'purchase_frequency': np.random.randint(1, 50, n_customers),
    'avg_transaction': np.random.randint(50, 500, n_customers),
    'years_customer': np.random.randint(0, 10, n_customers),
    'products_owned': np.random.randint(1, 20, n_customers)
})

print(f"   عدد العملاء: {len(customers)}")

# الخطوة 2: استكشاف البيانات
print("\n2. استكشاف البيانات...")
explorer = DataExplorer(customers.drop('customer_id', axis=1))
summary = explorer.get_summary_statistics()

print("   الإحصاءات الأساسية:")
print(f"     متوسط العمر: {customers['age'].mean():.1f}")
print(f"     متوسط الدخل: {customers['annual_income'].mean():.0f}")
print(f"     متوسط الإنفاق: {customers['spending_score'].mean():.1f}")

# الخطوة 3: معالجة البيانات
print("\n3. معالجة وتطبيع البيانات...")
features_for_clustering = customers.drop('customer_id', axis=1)
processor = DataProcessor(features_for_clustering)
processor.preprocess()

print("   تم تطبيع البيانات")

# الخطوة 4: البحث عن عدد المجموعات الأمثل
print("\n4. البحث عن عدد المجموعات الأمثل...")
clustering = ClusteringSystem()
labels, optimal_k = clustering.find_optimal_clusters(
    processor.data,
    algorithm='kmeans',
    min_clusters=2,
    max_clusters=8
)

print(f"   أفضل عدد مجموعات: {optimal_k}")
print(f"   درجة السيلويت: {clustering.silhouette_score:.4f}")

# الخطوة 5: تحليل المجموعات
print("\n5. تحليل شرائح العملاء:")
customers['segment'] = labels

for segment in range(optimal_k):
    segment_data = customers[customers['segment'] == segment]
    print(f"\n   الشريحة {segment + 1} ({len(segment_data)} عميل):")
    print(f"     متوسط العمر: {segment_data['age'].mean():.1f} سنة")
    print(f"     متوسط الدخل: {segment_data['annual_income'].mean():.0f} ريال")
    print(f"     نقاط الإنفاق: {segment_data['spending_score'].mean():.1f}")
    print(f"     تكرار الشراء: {segment_data['purchase_frequency'].mean():.1f}")
    print(f"     متوسط المعاملة: {segment_data['avg_transaction'].mean():.0f} ريال")

# الخطوة 6: تسمية الشرائح
print("\n6. تسمية الشرائح:")
segment_names = {
    0: "عملاء VIP (دخل عالي، إنفاق عالي)",
    1: "عملاء واعدون (دخل متوسط، إنفاق متزايد)",
    2: "عملاء مقتصدون (دخل جيد، إنفاق منخفض)",
    3: "عملاء جدد (منخفضو الولاء)"
}

for segment_id, name in segment_names.items():
    if segment_id < optimal_k:
        count = (customers['segment'] == segment_id).sum()
        print(f"   الشريحة {segment_id + 1}: {name} ({count} عميل)")

# الخطوة 7: التوصيات التسويقية
print("\n7. التوصيات التسويقية:")
print("   - الشريحة 1 (VIP): برامج ولاء حصرية، عروض مميزة")
print("   - الشريحة 2 (واعدون): عروض ترويجية، برامج مكافآت")
print("   - الشريحة 3 (مقتصدون): خصومات، حملات توعوية")
print("   - الشريحة 4 (جدد): عروض الترحيب، برامج التعريف")

# الخطوة 8: حفظ النتائج
customers.to_csv('customer_segments.csv', index=False, encoding='utf-8-sig')
print("\n8. تم حفظ نتائج التجميع ✓")

print("\n" + "=" * 70)
print("اكتمل تحليل التجميع بنجاح!")
print("=" * 70)
```

## مثال 3: خط إنتاج متكامل

### السيناريو: نظام تنبؤ شامل

```python
"""
مثال متقدم: نظام تنبؤ كامل من البداية للنهاية
يتضمن جميع مراحل التعلم الآلي
"""

from mltools import *
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer

class PredictionPipeline:
    """خط إنتاج كامل للتنبؤ"""
    
    def __init__(self, data_path=None, target_column=None):
        self.data_path = data_path
        self.target_column = target_column
        self.config = self._create_config()
        self.processor = None
        self.engineer = None
        self.classifier = None
        self.evaluator = ModelEvaluator()
        
    def _create_config(self):
        """إنشاء إعدادات مُحسّنة"""
        config = Config()
        config.random_state = 42
        config.n_jobs = -1
        config.verbose = True
        config.preprocessing['handle_missing'] = 'smart'
        config.preprocessing['scale_numerical'] = 'robust'
        config.preprocessing['remove_outliers'] = True
        config.splitting['test_size'] = 0.2
        config.splitting['stratify'] = True
        config.modeling['scoring'] = 'f1_weighted'
        config.modeling['cv'] = 5
        return config
    
    def load_data(self, df=None):
        """تحميل البيانات"""
        print("1. تحميل البيانات...")
        if df is not None:
            self.df = df
        elif self.data_path:
            self.df = pd.read_csv(self.data_path)
        else:
            # استخدام بيانات تجريبية
            data = load_breast_cancer()
            self.df = pd.DataFrame(data.data, columns=data.feature_names)
            self.df['target'] = data.target
            self.target_column = 'target'
        
        print(f"   حجم البيانات: {self.df.shape}")
        return self
    
    def explore(self):
        """استكشاف البيانات"""
        print("\n2. استكشاف البيانات...")
        explorer = DataExplorer(self.df)
        
        # ملخص
        summary = explorer.get_summary_statistics()
        print(f"   عدد الميزات: {len(summary)}")
        
        # القيم المفقودة
        missing = self.df.isnull().sum().sum()
        print(f"   القيم المفقودة: {missing}")
        
        # الارتباطات
        features = self.df.drop(self.target_column, axis=1)
        corr_with_target = features.corrwith(self.df[self.target_column])
        top_features = corr_with_target.abs().sort_values(ascending=False)[:5]
        print(f"   أهم 5 ميزات: {list(top_features.index)}")
        
        return self
    
    def preprocess(self):
        """معالجة البيانات"""
        print("\n3. معالجة البيانات...")
        self.processor = DataProcessor(
            self.df, 
            target_column=self.target_column, 
            config=self.config
        )
        self.processor.preprocess()
        self.X_train, self.X_test, self.y_train, self.y_test = \
            self.processor.split_data()
        
        print(f"   التدريب: {self.X_train.shape}")
        print(f"   الاختبار: {self.X_test.shape}")
        return self
    
    def feature_engineering(self, engineer_features=True):
        """هندسة الميزات"""
        if not engineer_features:
            return self
            
        print("\n4. هندسة الميزات...")
        self.engineer = FeatureEngineer()
        self.X_train = self.engineer.create_interaction_features(
            self.X_train, max_interactions=10
        )
        self.X_test = self.engineer.transform(self.X_test)
        
        print(f"   الميزات بعد الهندسة: {self.X_train.shape[1]}")
        return self
    
    def train(self, models=None):
        """تدريب النماذج"""
        print("\n5. تدريب النماذج...")
        if models is None:
            models = ['RandomForest', 'GradientBoosting', 'LogisticRegression']
        
        self.classifier = Classifier(config=self.config)
        self.classifier.fit(
            self.X_train, self.y_train,
            models=models,
            tune_hyperparameters=False  # سريع للتوضيح
        )
        
        print(f"   أفضل نموذج: {self.classifier.best_model_name}")
        print(f"   أفضل درجة: {self.classifier.best_score:.4f}")
        return self
    
    def evaluate(self):
        """تقييم النموذج"""
        print("\n6. تقييم النموذج...")
        self.predictions = self.classifier.predict(self.X_test)
        self.results = self.evaluator.evaluate_classification(
            self.y_test, self.predictions
        )
        
        print("\n   النتائج:")
        for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
            print(f"     {metric:12s}: {self.results[metric]:.4f}")
        
        return self
    
    def save(self, model_path='model.pkl'):
        """حفظ النموذج"""
        print(f"\n7. حفظ النموذج في {model_path}...")
        from mltools.utils import save_model
        save_model(self.classifier.best_model, model_path)
        print("   تم الحفظ ✓")
        return self
    
    def run(self, engineer_features=True):
        """تشغيل خط الإنتاج الكامل"""
        print("=" * 70)
        print("تشغيل خط الإنتاج الكامل")
        print("=" * 70)
        
        (self.load_data()
             .explore()
             .preprocess()
             .feature_engineering(engineer_features)
             .train()
             .evaluate()
             .save())
        
        print("\n" + "=" * 70)
        print("اكتمل خط الإنتاج بنجاح!")
        print("=" * 70)
        
        return self

# استخدام خط الإنتاج
if __name__ == "__main__":
    pipeline = PredictionPipeline()
    pipeline.run(engineer_features=True)
    
    # الآن يمكنك استخدام النموذج المحفوظ للتنبؤ
    print("\n" + "=" * 70)
    print("اختبار النموذج المحفوظ")
    print("=" * 70)
    
    from mltools.utils import load_model
    loaded_model = load_model('model.pkl')
    test_predictions = loaded_model.predict(pipeline.X_test[:5])
    print(f"تنبؤات تجريبية: {test_predictions}")
    print("النموذج جاهز للإنتاج! ✓")
```

## مثال 4: تحليل سلاسل زمنية

### السيناريو: التنبؤ بالمبيعات

```python
"""
مثال: التنبؤ بالمبيعات باستخدام البيانات التاريخية
"""

from mltools import DataProcessor, Classifier, ModelEvaluator
import pandas as pd
import numpy as np

print("=" * 70)
print("مشروع: التنبؤ بالمبيعات")
print("=" * 70)

# إنشاء بيانات مبيعات زمنية
dates = pd.date_range('2020-01-01', '2023-12-31', freq='D')
n_days = len(dates)

sales_data = pd.DataFrame({
    'date': dates,
    'sales': np.random.poisson(100, n_days) + \
             np.sin(np.arange(n_days) * 2 * np.pi / 365) * 30,  # موسمية سنوية
    'temperature': np.random.normal(25, 10, n_days),
    'is_weekend': dates.dayofweek >= 5,
    'is_holiday': np.random.choice([0, 1], n_days, p=[0.95, 0.05]),
    'promotions': np.random.choice([0, 1], n_days, p=[0.8, 0.2])
})

print(f"\n1. البيانات: {len(sales_data)} يوم من المبيعات")

# هندسة ميزات زمنية
print("\n2. هندسة الميزات الزمنية...")
sales_data['day_of_week'] = sales_data['date'].dt.dayofweek
sales_data['month'] = sales_data['date'].dt.month
sales_data['quarter'] = sales_data['date'].dt.quarter
sales_data['day_of_year'] = sales_data['date'].dt.dayofyear

# ميزات متأخرة (lag features)
for lag in [1, 7, 30]:
    sales_data[f'sales_lag_{lag}'] = sales_data['sales'].shift(lag)

# متوسطات متحركة
sales_data['sales_ma_7'] = sales_data['sales'].rolling(window=7).mean()
sales_data['sales_ma_30'] = sales_data['sales'].rolling(window=30).mean()

# حذف القيم المفقودة من التأخير
sales_data = sales_data.dropna()

print(f"   عدد الميزات: {len(sales_data.columns) - 2}")

# تحويل لمشكلة تصنيف: مبيعات عالية أم منخفضة؟
median_sales = sales_data['sales'].median()
sales_data['high_sales'] = (sales_data['sales'] > median_sales).astype(int)

# معالجة وتدريب
print("\n3. معالجة البيانات...")
features = sales_data.drop(['date', 'sales', 'high_sales'], axis=1)
target = sales_data['high_sales']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, shuffle=False  # بدون خلط للبيانات الزمنية!
)

print(f"   التدريب: {len(X_train)}")
print(f"   الاختبار: {len(X_test)}")

# تدريب
print("\n4. تدريب النموذج...")
classifier = Classifier()
classifier.fit(X_train, y_train, 
              models=['RandomForest', 'GradientBoosting'],
              tune_hyperparameters=False)

# تقييم
print("\n5. التقييم...")
predictions = classifier.predict(X_test)
evaluator = ModelEvaluator()
results = evaluator.evaluate_classification(y_test, predictions)

print(f"\n   النتائج:")
print(f"     الدقة: {results['accuracy']:.4f}")
print(f"     F1: {results['f1']:.4f}")

print("\n" + "=" * 70)
print("يمكن الآن التنبؤ بالمبيعات المستقبلية!")
print("=" * 70)
```

## نصائح للمشاريع الاحترافية

### 1. التخطيط أولاً

```python
# اكتب خطة واضحة قبل البدء
"""
المشروع: التنبؤ بـ X
الهدف: تحقيق دقة > 85%
البيانات: ملف CSV يحتوي على Y عينة
الخطوات:
  1. تحليل استكشافي
  2. معالجة البيانات
  3. هندسة الميزات
  4. تجربة 3-5 نماذج
  5. اختيار الأفضل
  6. حفظ النموذج
"""
```

### 2. التوثيق المستمر

```python
# وثّق كل خطوة مهمة
print("1. تحميل البيانات...")
# [كود]
print("   ✓ تم تحميل 1000 عينة")

print("2. معالجة القيم المفقودة...")
# [كود]
print("   ✓ تم معالجة 50 قيمة مفقودة")
```

### 3. الحفظ المستمر

```python
# احفظ النتائج والنماذج في كل مرحلة
df.to_csv('data_processed.csv', index=False)
config.save('config.json')
save_model(model, 'model_v1.pkl')
```

### 4. التجربة والمقارنة

```python
# جرب إعدادات وأساليب مختلفة
experiments = {
    'baseline': {'scale': 'standard', 'features': False},
    'robust': {'scale': 'robust', 'features': False},
    'engineered': {'scale': 'robust', 'features': True}
}

for name, settings in experiments.items():
    print(f"\nتجربة: {name}")
    # قم بالتدريب والتقييم
    # احفظ النتائج للمقارنة
```

### 5. المراقبة والتحسين

```python
# راقب أداء النموذج باستمرار
metrics_history = []

for version in range(1, 6):
    # تدريب النموذج
    # تقييم
    metrics_history.append({
        'version': version,
        'accuracy': accuracy,
        'f1': f1
    })

# تحليل التحسن
metrics_df = pd.DataFrame(metrics_history)
print("\nتاريخ التحسينات:")
print(metrics_df)
```

---

**السابق:** [الإعدادات والتخصيص](08_configuration.md) | **التالي:** [مرجع API](10_api_reference.md)
