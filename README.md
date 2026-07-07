# 🤖 Customer Support Ticket Classification and Priority Prediction using NLP & Machine Learning

An NLP-based Machine Learning application that automatically classifies customer support tickets into categories and predicts their priority level. The project also includes a Flask web application for real-time ticket analysis and prediction.

---

## 📌 Project Overview

Customer support teams receive thousands of tickets every day. Manually categorizing and prioritizing these tickets is time-consuming and often delays issue resolution.

This project automates that process using **Natural Language Processing (NLP)** and **Machine Learning**. It predicts:

- 📂 Ticket Category
- 🔥 Ticket Priority

The application also provides a user-friendly Flask dashboard where users can enter a support ticket and instantly receive predictions.

---

## 🚀 Features

- ✅ Text Cleaning & Preprocessing
- ✅ Lowercasing
- ✅ Stopword Removal
- ✅ Punctuation Removal
- ✅ Lemmatization
- ✅ TF-IDF Feature Extraction
- ✅ Ticket Category Classification
- ✅ Ticket Priority Prediction
- ✅ Multiple ML Model Comparison
- ✅ Model Performance Evaluation
- ✅ Confusion Matrix Visualization
- ✅ Flask Web Application
- ✅ Ticket Prediction History using SQLite
- ✅ Modern Responsive User Interface

---

## 🛠 Technologies Used

- Python
- Flask
- Scikit-learn
- Pandas
- NumPy
- NLTK
- Matplotlib
- Seaborn
- SQLite
- HTML5
- CSS3

---

# 📂 Dataset

During the development of this project, two datasets were explored.

### Dataset Used for Final Model

**dataset.csv**

Columns:

- Document
- Topic_group

This dataset was selected because it produced significantly higher prediction accuracy for ticket classification.

### Additional Dataset

**customer_support_tickets.csv**

This dataset was explored during experimentation to understand real-world customer support ticket structures. However, it was not used for the final model because the ticket labels were inconsistent and resulted in poor prediction performance.

---

# 🧹 Text Preprocessing

The following NLP preprocessing techniques were applied:

- Convert text to lowercase
- Remove punctuation
- Remove numbers
- Remove stopwords
- Lemmatization
- Remove extra spaces

---

# 📊 Feature Extraction

The project uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert textual ticket data into numerical feature vectors for Machine Learning models.

---

# 🤖 Machine Learning Models

The following classification algorithms were implemented and compared:

- Logistic Regression
- Linear Support Vector Machine (Linear SVM)
- Multinomial Naive Bayes
- Random Forest Classifier

---

# 📈 Model Performance

## Ticket Category Classification

| Model | Accuracy |
|--------|----------|
| Logistic Regression | 85.41% |
| **Linear SVM** | **85.73%** |
| Random Forest | 84.66% |
| Naive Bayes | 78.55% |

---

## Ticket Priority Prediction

| Model | Accuracy |
|--------|----------|
| **Logistic Regression** | **87.77%** |
| Random Forest | 87.35% |
| Linear SVM | 87.33% |
| Naive Bayes | 82.42% |

---

# 📊 Evaluation Metrics

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Classification Report
- Confusion Matrix

---

# 🔄 Project Workflow

```text
Customer Support Ticket
           │
           ▼
Text Cleaning & Preprocessing
           │
           ▼
TF-IDF Vectorization
           │
           ▼
Machine Learning Model
      ┌───────────────┐
      │               │
      ▼               ▼
Category         Priority
Prediction       Prediction
      │               │
      └──────┬────────┘
             ▼
      Flask Web Application
             ▼
      Prediction Results
```

---

# 💻 Web Application

The Flask application provides the following features:

- Enter customer support ticket
- Predict ticket category
- Predict ticket priority
- Display prediction confidence
- Assign support department
- Recommend SLA (Response Time)
- Store prediction history using SQLite

---

# 📁 Project Structure

```text
FUTURE_ML_02/

│
├── dataset.csv
├── customer_support_tickets.csv
├── preprocess.py
├── train_category.py
├── train_priority.py
├── app.py
├── README.md
├── requirements.txt
├── ticket_history.db
│
├── models/
│   ├── category_model.pkl
│   └── priority_model.pkl
│
├── reports/
│   ├── category_confusion_matrix.png
│   └── priority_confusion_matrix.png
│
├── templates/
│   ├── index.html
│   └── history.html
│
├── static/
│   └── style.css
│
└── screenshots/
    ├── home.png
    ├── prediction.png
    ├── history.png
```

---

# ⚙️ Installation

## Clone the Repository

```bash
git clone https://github.com/AnanyaDevadiga2006/FUTURE_ML_02.git
```

Move into the project directory

```bash
cd FUTURE_ML_02
```

Install dependencies

```bash
pip install -r requirements.txt
```

Train the Category Model

```bash
python train_category.py
```

Train the Priority Model

```bash
python train_priority.py
```

Run the Flask Application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

# 📷 Screenshots

Add screenshots after running the application.

### Home Page

`screenshots/home.png`

---

### Prediction Result

`screenshots/prediction.png`

---

### Prediction History

`screenshots/history.png`

---

### Category Confusion Matrix

`reports/category_confusion_matrix.png`

---

### Priority Confusion Matrix

`reports/priority_confusion_matrix.png`

---

