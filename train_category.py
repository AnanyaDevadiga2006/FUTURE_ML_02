import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from preprocess import clean_text

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =====================================
# Load Dataset
# =====================================

df = pd.read_csv("dataset.csv")

print("\nDataset Shape:", df.shape)

print("\nMissing Values")
print(df.isnull().sum())

# Remove missing values

df = df.dropna(subset=["Document", "Topic_group"])

# =====================================
# Clean Text
# =====================================

print("\nCleaning text...")

df["Document"] = df["Document"].apply(clean_text)

X = df["Document"]

y = df["Topic_group"]

# =====================================
# Split Dataset
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# Models
# =====================================

models = {

    "Logistic Regression":
        LogisticRegression(max_iter=1000),

    "Naive Bayes":
        MultinomialNB(),

    "Linear SVM":
        LinearSVC(),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=200,
            random_state=42
        )

}

results = []

best_accuracy = 0

best_prediction = None

best_name = ""

logistic_pipeline = None

# =====================================
# Training
# =====================================

for name, clf in models.items():

    print("\n" + "=" * 60)

    print(name)

    print("=" * 60)

    pipeline = Pipeline([

        (

            "tfidf",

            TfidfVectorizer(

                max_features=7000,

                ngram_range=(1,2)

            )

        ),

        (

            "classifier",

            clf

        )

    ])

    pipeline.fit(X_train, y_train)

    prediction = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        prediction
    )

    precision = precision_score(
        y_test,
        prediction,
        average="weighted"
    )

    recall = recall_score(
        y_test,
        prediction,
        average="weighted"
    )

    f1 = f1_score(
        y_test,
        prediction,
        average="weighted"
    )

    print(classification_report(y_test, prediction))

    results.append([

        name,

        accuracy,

        precision,

        recall,

        f1

    ])

    if accuracy > best_accuracy:

        best_accuracy = accuracy

        best_prediction = prediction

        best_name = name

    if name == "Logistic Regression":

        logistic_pipeline = pipeline

# =====================================
# Comparison Table
# =====================================

result_df = pd.DataFrame(

    results,

    columns=[

        "Model",

        "Accuracy",

        "Precision",

        "Recall",

        "F1 Score"

    ]

)

print("\n")

print("=" * 70)

print("MODEL COMPARISON")

print("=" * 70)

print(result_df.sort_values("Accuracy", ascending=False))

# =====================================
# Save Logistic Regression
# =====================================

os.makedirs("models", exist_ok=True)

joblib.dump(

    logistic_pipeline,

    "models/category_model.pkl"

)

print("\nCategory model saved.")

# =====================================
# Confusion Matrix
# =====================================

cm = confusion_matrix(

    y_test,

    best_prediction

)

plt.figure(figsize=(10,8))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues"

)

plt.title(

    f"Confusion Matrix ({best_name})"

)

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

os.makedirs("reports", exist_ok=True)

plt.savefig(

    "reports/category_confusion_matrix.png"

)

plt.show()

print("\nConfusion Matrix saved.")

print("\nTraining Completed Successfully!")