import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)

from imblearn.over_sampling import SMOTE

DATASET_PATH = os.path.join(
    "dataset",
    "creditcard.csv"
)

MODEL_DIR = "model"

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "fraud_model.pkl"
)


def load_data():

    print("[1/5] Loading dataset...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print(
        f"Loaded {len(df):,} rows | "
        f"Fraud Rate: {df['Class'].mean()*100:.3f}%"
    )

    return df


def preprocess(df):

    print("[2/5] Preprocessing...")

    X = df.drop("Class", axis=1)
    y = df["Class"]

    return X, y


def apply_smote(X_train, y_train):

    print("[3/5] Applying SMOTE...")

    smote = SMOTE(random_state=42)

    X_resampled, y_resampled = smote.fit_resample(
        X_train,
        y_train
    )

    print(
        f"Genuine: {(y_resampled == 0).sum():,}"
    )

    print(
        f"Fraud: {(y_resampled == 1).sum():,}"
    )

    return X_resampled, y_resampled


def train_model(X_train, y_train):

    print("[4/5] Training Random Forest...")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    return model


def evaluate(model, X_test, y_test):

    print("[5/5] Evaluating Model...")

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, predictions))

    print(
        f"\nAccuracy : {accuracy_score(y_test, predictions):.4f}"
    )

    print(
        f"ROC-AUC : {roc_auc_score(y_test, probabilities):.4f}"
    )


if __name__ == "__main__":

    df = load_data()

    X, y = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    X_train_resampled, y_train_resampled = apply_smote(
        X_train,
        y_train
    )

    model = train_model(
        X_train_resampled,
        y_train_resampled
    )

    evaluate(
        model,
        X_test,
        y_test
    )

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        model,
        MODEL_PATH
    )

    print(f"\nModel saved: {MODEL_PATH}")
    print("\nTraining Complete")