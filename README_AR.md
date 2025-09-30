MLTools - مكتبة شاملة للتعلم الآلي

مكتبة احترافية وقابلة للتوسع للتعلم الآلي مع بنية نمطية للمعالجة المسبقة، النمذجة، التقييم، التجميع، والاستكشاف.

الميزات

🔧 المعالجة المسبقة

· تحميل البيانات متعدد الصيغ (CSV, Excel, JSON, Parquet, Feather, إلخ)
· الكشف التلقائي عن نوع الميزات (رقمية، فئوية، تاريخ/وقت، نصوص، منطقية)
· معالجة القيم المفقودة بذكاء باستراتيجيات متعددة
· تحسين استخدام الذاكرة لمجموعات البيانات الكبيرة
· تحجيم تكيفي يختار الطريقة المثلى بناءً على توزيع البيانات
· هندسة الميزات مع ميزات متعددة الحدود، تفاعلات، وأكثر

🤖 النماذج

· التصنيف: خوارزميات متعددة مع ضبط تلقائي
  · الغابة العشوائية، تعزيز التدرج، الانحدار اللوجستي
  · SVM, KNN, شجرة القرار، الأشجار الإضافية، بايز الساذج
· التجميع: كشف تلقائي للمجموعات
  · KMeans, التجميع الهرمي، DBSCAN, الطيفي، خليط غاوسي
· تحسين المعاملات باستخدام البحث الشبكي والبحث العشوائي
· التحقق المتقاطع لاختيار النموذج بشكل قوي

📊 التقييم

· مقاييس شاملة للتصنيف والانحدار
· مصفوفات الارتباك وتقارير التصنيف
· ROC AUC ومقاييس متقدمة أخرى
· تتبع الأداء والمقارنة

🔍 الاستكشاف

· ملخصات إحصائية وتوصيف البيانات
· تحليل القيم المفقودة مع تصورات
· تحليل الارتباط مع خرائط حرارية
· مخططات التوزيع لجميع الميزات
· تقارير EDA آلية

التثبيت

من المصدر (وضع التطوير)

```bash
# استنسخ أو نزل المستودع
cd mltools

# ثبت التبعيات
pip install -r requirements.txt

# ثبت في وضع قابل للتعديل (موصى به للتطوير)
pip install -e .
```

تشغيل الأمثلة

بعد التثبيت، يمكنك تشغيل الأمثلة:

```bash
python examples/classification_example.py
python examples/clustering_example.py
python examples/full_pipeline_example.py
```

البدء السريع

مثال التصنيف

```python
from mltools import DataProcessor, Classifier, ModelEvaluator

# تحميل البيانات ومعالجتها مسبقاً
processor = DataProcessor(data='data.csv', target_column='target')
processor.preprocess()
X_train, X_test, y_train, y_test = processor.split_data()

# تدريب النماذج
classifier = Classifier()
classifier.fit(X_train, y_train, tune_hyperparameters=True)

# عمل التنبؤات
y_pred = classifier.predict(X_test)

# التقييم
evaluator = ModelEvaluator()
metrics = evaluator.evaluate_classification(y_test, y_pred)
evaluator.print_report()
```

مثال التجميع

```python
from mltools import DataProcessor, ClusteringSystem

# تحميل البيانات ومعالجتها مسبقاً
processor = DataProcessor(data='data.csv')
processor.preprocess()
data = processor.get_data()

# إجراء التجميع
clustering = ClusteringSystem()
clustering.fit(data, algorithms=['kmeans', 'hierarchical'])

# الحصول على أفضل نموذج
best_name, best_model = clustering.get_best_model()
labels = clustering.labels_
```

تحليل البيانات الاستكشافي

```python
from mltools import DataExplorer

# إنشاء المستكشف
explorer = DataExplorer(data)

# إنشاء الإحصائيات الموجزة
summary = explorer.summary_statistics()

# تحليل القيم المفقودة
missing = explorer.analyze_missing_values()

# رسم الارتباطات
explorer.plot_correlation_heatmap()

# إنشاء تقرير كامل
report = explorer.generate_report()
```

هيكل المكتبة

```
mltools/
├── __init__.py                 # واجهة الحزمة الرئيسية
├── preprocessing/              # المعالجة المسبقة للبيانات
│   ├── __init__.py
│   ├── data_processor.py      # فئة المعالجة المسبقة الرئيسية
│   ├── feature_engineering.py # أدوات هندسة الميزات
│   └── scalers.py             # محولات التحجيم التكيفية
├── models/                     # نماذج التعلم الآلي
│   ├── __init__.py
│   ├── classifier.py          # نماذج التصنيف
│   └── clustering.py          # نماذج التجميع
├── evaluation/                 # تقييم النماذج
│   ├── __init__.py
│   └── evaluator.py           # مقاييس التقييم
├── exploration/                # أدوات EDA
│   ├── __init__.py
│   └── explorer.py            # استكشاف البيانات
└── utils/                      # الأدوات المساعدة
    ├── __init__.py
    ├── config.py              # إدارة التكوين
    ├── logger.py              # أدوات التسجيل
    └── helpers.py             # الدوال المساعدة
```

التكوين

خصص السلوك باستخدام فئة Config:

```python
from mltools import Config

config = Config()
config.preprocessing['scale_numerical'] = 'robust'
config.modeling['cv'] = 10
config.random_state = 123

# الاستخدام مع أي مكون
processor = DataProcessor(data, config=config)
classifier = Classifier(config=config)
```

الأمثلة

راجع دليل examples/ للأمثلة الكاملة:

· classification_example.py - سير عمل التصنيف الكامل
· clustering_example.py - تحليل التجميع
· full_pipeline_example.py - خط أنابيب التعلم الآلي من البداية للنهاية

تصميم API

تتبع MLTools اتفاقيات API الخاصة بـ scikit-learn:

· .fit() - تدريب/ملاءمة النموذج أو المحول
· .transform() - تحويل البيانات باستخدام المعاملات المُدربة
· .predict() - عمل التنبؤات
· .fit_transform() - الملاءمة والتحويل في خطوة واحدة

المتطلبات

· Python >= 3.7
· numpy >= 1.21.0
· pandas >= 1.3.0
· scikit-learn >= 1.0.0
· matplotlib >= 3.4.0
· seaborn >= 0.11.0
· scipy >= 1.7.0
· joblib >= 1.0.0

الترخيص

ترخيص MIT

المساهمة

المساهمات مرحب بها! لا تتردد في تقديم طلب سحب (Pull Request).

الدعم

للإشكاليات والأسئلة، يرجى فتح issue في مستودع GitHub.