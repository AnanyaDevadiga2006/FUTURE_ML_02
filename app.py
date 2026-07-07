from flask import Flask, render_template, request
import joblib
import sqlite3
from datetime import datetime
import os

app = Flask(__name__)

# ----------------------------
# Load Models
# ----------------------------

category_model = joblib.load("models/category_model.pkl")
priority_model = joblib.load("models/priority_model.pkl")

# ----------------------------
# Create Database
# ----------------------------

conn = sqlite3.connect("ticket_history.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS tickets(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket TEXT,
    category TEXT,
    priority TEXT,
    category_confidence REAL,
    priority_confidence REAL,
    department TEXT,
    sla TEXT,
    prediction_time TEXT
)
""")

conn.commit()

# ----------------------------
# Department Mapping
# ----------------------------

department_map = {
    "Hardware": "Hardware Support Team",
    "Access": "Account Access Team",
    "Storage": "Storage Team",
    "HR Support": "HR Department",
    "Administrative rights": "IT Administration",
    "Purchase": "Procurement Team",
    "Miscellaneous": "General Support",
    "Internal Project": "Project Management"
}

# ----------------------------
# SLA Mapping
# ----------------------------

sla_map = {
    "High": "Respond within 2 Hours",
    "Medium": "Respond within 8 Hours",
    "Low": "Respond within 24 Hours"
}

# ----------------------------
# Home Page
# ----------------------------

@app.route("/")
def home():
    return render_template("index.html")


# ----------------------------
# Predict
# ----------------------------

@app.route("/predict", methods=["POST"])
def predict():

    ticket = request.form["ticket"]

    # Category Prediction
    category = category_model.predict([ticket])[0]

    category_prob = round(
        max(category_model.predict_proba([ticket])[0]) * 100,
        2
    )

    # Priority Prediction
    priority = priority_model.predict([ticket])[0]

    priority_prob = round(
        max(priority_model.predict_proba([ticket])[0]) * 100,
        2
    )

    department = department_map.get(
        category,
        "Support Team"
    )

    sla = sla_map.get(
        priority,
        "24 Hours"
    )

    current_time = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

    cursor.execute("""
    INSERT INTO tickets(
        ticket,
        category,
        priority,
        category_confidence,
        priority_confidence,
        department,
        sla,
        prediction_time
    )
    VALUES (?,?,?,?,?,?,?,?)
    """, (
        ticket,
        category,
        priority,
        category_prob,
        priority_prob,
        department,
        sla,
        current_time
    ))

    conn.commit()

    return render_template(
        "index.html",
        ticket=ticket,
        category=category,
        priority=priority,
        category_prob=category_prob,
        priority_prob=priority_prob,
        department=department,
        sla=sla
    )


# ----------------------------
# History
# ----------------------------

@app.route("/history")
def history():

    cursor.execute("""
    SELECT
        ticket,
        category,
        priority,
        category_confidence,
        priority_confidence,
        department,
        sla,
        prediction_time
    FROM tickets
    ORDER BY id DESC
    """)

    rows = cursor.fetchall()

    return render_template(
        "history.html",
        rows=rows
    )


# ----------------------------
# Run
# ----------------------------

if __name__ == "__main__":
    app.run(debug=True)