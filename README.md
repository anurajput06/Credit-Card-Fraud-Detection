# Credit Card Fraud Detection System

An end-to-end Machine Learning powered web application for detecting fraudulent credit card transactions using a Random Forest classifier trained on highly imbalanced transaction data. The system supports both batch transaction analysis and real-time fraud assessment through an interactive web dashboard.

---

## Features

### Batch Transaction Analysis

* Upload transaction CSV files
* Detect fraudulent and genuine transactions
* Fraud probability scoring for each transaction
* Interactive analytics dashboard
* Fraud vs Genuine visualization using Chart.js
* Detailed transaction results table

### Real-Time Fraud Detection

* Live transaction risk assessment
* Location-based anomaly detection
* Device security verification
* VPN / Proxy detection simulation
* Dynamic fraud probability calculation
* Human-readable AI explanations

### Audit & Monitoring

* SQLite-based prediction logging
* Historical prediction records
* Batch and single transaction tracking
* Timestamped fraud detection reports

---

## Tech Stack

### Backend

* Python
* Flask
* Flask-SQLAlchemy

### Machine Learning

* Scikit-Learn
* Random Forest Classifier
* SMOTE Oversampling
* Joblib

### Frontend

* HTML5
* CSS3
* JavaScript
* Chart.js

### Database

* SQLite

---

## Project Structure

```text
CreditCardFraudDetection/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── templates/
│   └── index.html
│
├── dataset/
│   └── creditcard.csv
│
├── model/
│   └── fraud_model.pkl
│
└── instance/
    └── fraudguard.db
```

---

## Dataset

This project uses the publicly available Credit Card Fraud Detection Dataset.

Dataset Source:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download the dataset and place the file inside:

```text
dataset/creditcard.csv
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/anurajput06/Credit-Card-Fraud-Detection.git

cd CreditCardFraudDetection
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

Run:

```bash
python train.py
```

The training pipeline:

* Loads transaction dataset
* Splits data into train and test sets
* Applies SMOTE oversampling
* Trains Random Forest classifier
* Evaluates model performance
* Saves trained model

Generated file:

```text
model/fraud_model.pkl
```

---

## Run Application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

---

## Application Modules

### 1. File Uploader

Upload CSV transaction files containing:

```text
Time
V1-V28
Amount
```

The system returns:

* Total transactions
* Fraud count
* Genuine count
* Fraud probabilities
* Analytics dashboard

---

### 2. Live Check Terminal

Perform real-time transaction checks using:

* Transaction Amount
* Merchant Location
* Device Security Status
* Transaction Time Offset

The AI system generates:

* Fraud prediction
* Risk probability
* Security explanation

---

### 3. Saved Records

Stores prediction logs in SQLite database:

```text
instance/fraudguard.db
```

Each record contains:

* Timestamp
* Prediction Type
* Fraud Count
* Genuine Count

---

## API Endpoints

### Home

```http
GET /
```

Returns application dashboard.

---

### Batch Prediction

```http
POST /predict
```

Accepts CSV file upload.

Response:

```json
{
  "total": 100,
  "fraud": 12,
  "genuine": 88,
  "results": []
}
```

---

### Real-Time Prediction

```http
POST /predict_single
```

Response:

```json
{
  "prediction": "Fraud",
  "confidence": 91.45,
  "fraud": true,
  "reason": "High risk transaction detected."
}
```

---

### Prediction History

```http
GET /history
```

Returns recent prediction logs.

---

### Historical Logs

* SQLite audit records
* Prediction tracking dashboard

---

## Machine Learning Model

| Component          | Value                |
| ------------------ | -------------------- |
| Algorithm          | Random Forest        |
| Trees              | 100                  |
| Imbalance Handling | SMOTE                |
| Features           | Time, V1-V28, Amount |
| Target             | Class                |
| Output             | Fraud / Genuine      |

---

## Future Improvements

* User Authentication
* Multi-user Dashboard
* PDF Report Export
* Email Alerts
* Model Monitoring
* Real-Time Streaming Transactions
* Cloud Deployment
* Advanced Explainable AI (XAI)

---

## Author

Developed as a Machine Learning and Full Stack Fraud Detection Project using Flask, Scikit-Learn, SQLite, and Chart.js.

---

## License

This project is intended for educational and research purposes.
