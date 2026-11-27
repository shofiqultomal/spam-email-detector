#  MailGuard AI – Spam Email Detector

A Machine Learning and Natural Language Processing (NLP) project that detects spam and legitimate emails using TF-IDF and LinearSVC.

The project includes a professional Streamlit dashboard for single email scanning, bulk email analysis, prediction analytics, prediction history, and model information.
## 🌐 Live Demo

Try the application here:

[ Launch MailGuard AI](https://spam-email-detector-pmsg3ym3hcmabk8ppy86jm.streamlit.app/)

##  Features

- Single Email Scanner
- Bulk Email Scanner using CSV
- Spam and Ham Classification
- Prediction Analytics
- Prediction History
- Downloadable CSV Prediction Results
- Model Information Dashboard
- Dark Theme User Interface

##  Machine Learning Model

The project uses a Scikit-learn Pipeline consisting of:

- **Feature Extraction:** TF-IDF Vectorizer
- **Classification Algorithm:** Linear Support Vector Classifier (LinearSVC)
- **Dataset:** Enron Email Dataset
- **Task:** Binary Text Classification

##  Model Evaluation

Previously reported test-set results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 99.02% |
| Precision | 98.52% |
| Recall | 99.44% |
| F1 Score | 98.98% |

These results represent evaluation on a held-out test dataset.

##  Technologies

- Python
- Pandas
- Scikit-learn
- TF-IDF
- LinearSVC
- Joblib
- Streamlit

##  Installation

### 1. Clone Repository

```bash
git clone https://github.com/shofiqultomal/spam-email-detector.git
```

### 2. Open Project Folder

```bash
cd spam-email-detector
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Application

```bash
streamlit run app.py
```

##  How to Use

### Single Email Scanner

1. Open Single Email Scanner.
2. Paste an email message.
3. Click Analyze Email.
4. View the Spam or Ham prediction.

### Bulk Email Scanner

1. Prepare a CSV file containing email messages.
2. Upload the CSV file.
3. Select the email text column.
4. Click Analyze All Emails.
5. View and download prediction results.



##  Project Objective

This project demonstrates practical Machine Learning skills, including:

- Data exploration and preprocessing
- Text feature extraction
- Model comparison
- Model training and evaluation
- Scikit-learn Pipeline
- Model serialization
- Streamlit application development

##  Author

**Shofiqul Islam**

GitHub: [@shofiqultomal](https://github.com/shofiqultomal)
