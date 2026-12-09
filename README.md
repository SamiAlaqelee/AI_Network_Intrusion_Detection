\# 🛡️ CyberGuard AI

\### AI-Powered Network Intrusion Detection System



CyberGuard AI is a Machine Learning-based cybersecurity application designed to detect and classify malicious network traffic using the \*\*UNSW-NB15 dataset\*\*.



The project aims to distinguish between normal network activity and different types of cyberattacks through machine learning models and an interactive web interface built with Streamlit.



\## 🚀 Project Overview



CyberGuard AI analyzes network traffic and identifies potential security threats using Machine Learning classification techniques.



\### Main Features



\- Network intrusion detection.

\- Binary classification: Normal vs Attack.

\- Multiclass attack classification.

\- Data preprocessing and feature engineering.

\- Model evaluation and comparison.

\- Confusion matrix and classification reports.

\- Interactive Streamlit dashboard.

\- Error analysis and performance evaluation.



\## 🧠 Dataset



This project uses the \*\*UNSW-NB15 Dataset\*\*, a cybersecurity dataset containing normal network traffic and multiple categories of modern network attacks.



Attack categories include:



\- DoS

\- Exploits

\- Fuzzers

\- Generic

\- Reconnaissance

\- Analysis

\- Backdoor

\- Shellcode

\- Worms



\## 🛠️ Technologies Used



| Technology | Purpose |

|---|---|

| Python | Main programming language |

| Pandas | Data processing |

| NumPy | Numerical computing |

| Scikit-learn | Machine Learning |

| Matplotlib | Data visualization |

| Seaborn | Statistical visualization |

| Streamlit | Web application interface |

| Jupyter Notebook | Data exploration and experimentation |



\## 📁 Project Structure



```text

CyberGuard-AI/

│

├── app/

│   ├── \_\_init\_\_.py

│   └── app.py

│

├── src/

│   ├── config.py

│   ├── inspect\_dataset.py

│   └── preprocess.py

│

├── notebooks/

│   └── 01\_Data\_Preprocessing.ipynb

│

├── results/

│   ├── dataset\_inspection\_report.txt

│   ├── multiclass\_error\_analysis.csv

│   ├── multiclass\_model\_comparison.csv

│   ├── multiclass\_test\_classification\_report.csv

│   └── multiclass\_test\_confusion\_matrix.csv

│

├── requirements.txt

├── .gitignore

└── README.md

```



\## ⚙️ Installation



\### 1. Clone the repository



```bash

git clone https://github.com/SamiAlaqelee/CyberGuard-AI.git

```



\### 2. Navigate to the project directory



```bash

cd CyberGuard-AI

```



\### 3. Create a virtual environment



```bash

python -m venv venv

```



\### 4. Activate the environment



Windows:



```bash

venv\\Scripts\\activate

```



\### 5. Install dependencies



```bash

pip install -r requirements.txt

```



\## ▶️ Run the Application



```bash

streamlit run app/app.py

```



Open your browser at:



```text

http://localhost:8501

```



\## 📊 Model Evaluation



The project includes evaluation outputs such as:



\- Accuracy

\- Precision

\- Recall

\- F1-score

\- Confusion Matrix

\- Multiclass Error Analysis



See the `results/` directory for the generated evaluation reports.



\## 🔬 Future Improvements



\- Improve multiclass classification performance.

\- Reduce confusion between similar attack categories.

\- Add real-time network traffic monitoring.

\- Integrate advanced Machine Learning models.

\- Add explainable AI (XAI) capabilities.

\- Improve dashboard visualizations.



\## 👨‍💻 Author



\*\*Sami Ismail Ali Al-Aqeeli\*\*



AI Student | Machine Learning | Computer Vision | Cybersecurity



GitHub: \[@SamiAlaqelee](https://github.com/SamiAlaqelee)



\---



⭐ If you find this project interesting, consider giving it a star!











\# 🛡️ CyberGuard AI



\### نظام ذكي لاكتشاف التسلل والهجمات على الشبكات باستخدام الذكاء الاصطناعي



\*\*CyberGuard AI\*\* هو تطبيق للأمن السيبراني يعتمد على تقنيات تعلم الآلة (Machine Learning)، ويهدف إلى اكتشاف حركة مرور الشبكات الضارة وتصنيفها باستخدام مجموعة بيانات \*\*UNSW-NB15\*\*.



يهدف المشروع إلى التمييز بين حركة مرور الشبكة الطبيعية وأنواع مختلفة من الهجمات السيبرانية، من خلال نماذج تعلم الآلة وواجهة ويب تفاعلية مبنية باستخدام Streamlit.



\## 🚀 نظرة عامة على المشروع



يقوم CyberGuard AI بتحليل حركة مرور الشبكات والتعرف على التهديدات الأمنية المحتملة باستخدام تقنيات التصنيف في تعلم الآلة.



\### المميزات الرئيسية



\- اكتشاف التسلل والهجمات على الشبكات.

\- التصنيف الثنائي: حركة مرور طبيعية مقابل هجوم.

\- التصنيف متعدد الفئات لأنواع الهجمات.

\- معالجة البيانات واستخراج الخصائص (Feature Engineering).

\- تقييم النماذج ومقارنتها.

\- إنشاء مصفوفة الالتباس (Confusion Matrix).

\- إنشاء تقارير تقييم أداء النماذج.

\- لوحة تحكم تفاعلية باستخدام Streamlit.

\- تحليل أخطاء التصنيف وتقييم الأداء.



\## 🧠 مجموعة البيانات



يستخدم المشروع مجموعة بيانات \*\*UNSW-NB15\*\*، وهي مجموعة بيانات متخصصة في الأمن السيبراني، تحتوي على حركة مرور شبكية طبيعية وأنواع متعددة من الهجمات الحديثة.



\### أنواع الهجمات التي تتضمنها البيانات



\- DoS

\- Exploits

\- Fuzzers

\- Generic

\- Reconnaissance

\- Analysis

\- Backdoor

\- Shellcode

\- Worms



\## 🛠️ التقنيات والأدوات المستخدمة



| التقنية | الاستخدام |

|---|---|

| Python | لغة البرمجة الأساسية |

| Pandas | معالجة البيانات وتحليلها |

| NumPy | العمليات الحسابية والبيانات العددية |

| Scikit-learn | بناء وتقييم نماذج تعلم الآلة |

| Matplotlib | عرض البيانات بصرياً |

| Seaborn | الرسوم البيانية والتحليلات الإحصائية |

| Streamlit | بناء واجهة التطبيق التفاعلية |

| Jupyter Notebook | استكشاف البيانات والتجارب العملية |



\## 📁 هيكل المشروع



```text

CyberGuard-AI/

│

├── app/

│   ├── \_\_init\_\_.py

│   └── app.py

│

├── src/

│   ├── config.py

│   ├── inspect\_dataset.py

│   └── preprocess.py

│

├── notebooks/

│   └── 01\_Data\_Preprocessing.ipynb

│

├── results/

│   ├── dataset\_inspection\_report.txt

│   ├── multiclass\_error\_analysis.csv

│   ├── multiclass\_model\_comparison.csv

│   ├── multiclass\_test\_classification\_report.csv

│   └── multiclass\_test\_confusion\_matrix.csv

│

├── requirements.txt

├── .gitignore

└── README.md

```



\## ⚙️ طريقة التثبيت والتشغيل



\### 1. استنساخ المشروع من GitHub



```bash

git clone https://github.com/SamiAlaqelee/CyberGuard-AI.git

```



\### 2. الدخول إلى مجلد المشروع



```bash

cd CyberGuard-AI

```



\### 3. إنشاء بيئة افتراضية



```bash

python -m venv venv

```



\### 4. تفعيل البيئة الافتراضية



على نظام Windows:



```bash

venv\\Scripts\\activate

```



\### 5. تثبيت المكتبات والمتطلبات



```bash

pip install -r requirements.txt

```



\## ▶️ تشغيل التطبيق



لتشغيل واجهة التطبيق التفاعلية، استخدم الأمر:



```bash

streamlit run app/app.py

```



ثم افتح المتصفح على العنوان التالي:



```text

http://localhost:8501

```



\*\*ملاحظة:\*\* يتطلب التشغيل توفير مجموعة البيانات وملفات النماذج المدربة إذا كانت واجهة التطبيق تعتمد عليها، وهي غير مضمنة ضمن الملفات المستبعدة من Git.



\## 📊 تقييم أداء النماذج



يتضمن المشروع مجموعة من أدوات ومقاييس تقييم أداء نماذج تعلم الآلة، ومنها:



\- Accuracy – الدقة الإجمالية.

\- Precision – دقة التنبؤ.

\- Recall – الاستدعاء.

\- F1-Score – مقياس التوازن بين Precision وRecall.

\- Confusion Matrix – مصفوفة الالتباس.

\- Multiclass Error Analysis – تحليل أخطاء التصنيف متعدد الفئات.



يمكن الاطلاع على تقارير ونتائج التقييم داخل مجلد `results/`.



\## 🔬 التطويرات المستقبلية



\- تحسين أداء التصنيف متعدد الفئات.

\- تقليل الخلط بين أنواع الهجمات المتشابهة.

\- إضافة مراقبة حركة مرور الشبكات في الوقت الفعلي.

\- دمج نماذج متقدمة في تعلم الآلة.

\- إضافة تقنيات الذكاء الاصطناعي القابل للتفسير (XAI).

\- تطوير الرسوم البيانية وتحسين لوحة التحكم.

\- تعزيز قدرات اكتشاف التهديدات الأمنية.



\## 👨‍💻 المطور



\*\*سامي إسماعيل علي علي العقيلي\*\*



طالب ذكاء اصطناعي | تعلم الآلة | الرؤية الحاسوبية | الأمن السيبراني

![وصف الصورة](IMAGES/app_ui.png)

GitHub: \[@SamiAlaqelee](https://github.com/SamiAlaqelee)

سس

\---



⭐ إذا أعجبك المشروع، لا تنسَ دعمه بإضافة نجمة (Star) إلى المستودع على GitHub.

