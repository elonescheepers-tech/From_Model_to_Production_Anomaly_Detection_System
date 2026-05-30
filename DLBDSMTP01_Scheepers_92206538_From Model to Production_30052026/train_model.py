#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
====================================================
TRAIN ANOMALY DETECTION MODEL
====================================================

Purpose:
--------
This script:

1. Loads the AI4I dataset
2. Cleans and preprocesses the data
3. Trains an Isolation Forest model
4. Evaluates prediction performance
5. Saves the trained model for production use

Author:
-------
E-Lone Scheepers

====================================================
"""


# ==================================================
# IMPORTS
# ==================================================

import pandas as pd
import logging
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ==================================================
# LOGGING
# ==================================================

logging.basicConfig(level=logging.INFO)

# ==================================================
# DATA
# ==================================================


INPUT_PATH = "data/ai4i2020_cleaned.csv"


def load_data():
    logging.info("Loading dataset...")
    return pd.read_csv(INPUT_PATH)


def preprocess(df):
    """
    Prepares dataset for Isolation Forest.
    """

    logging.info("Preprocessing dataset...")

    features = [
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        "power",
        "temp_diff",
        "wear_rate"
    ]

    X = df[features]
    y = df["anomaly_label"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler

# ==================================================
# TRAINING
# ==================================================

def train_isolation_forest(X):
    logging.info("Training Isolation Forest...")

    model = IsolationForest(
        n_estimators=300,
        contamination=0.03,
        random_state=42
    )

    model.fit(X)
    return model


def evaluate(model, X, y):
    logging.info("Evaluating model...")

    scores = model.decision_function(X)

    threshold = scores.mean() - 2 * scores.std()
    preds = (scores < threshold).astype(int)

    print("\nMODEL EVALUATION")
    print("=" * 50)

    print("\nConfusion Matrix:")
    print(confusion_matrix(y, preds))

    print("\nClassification Report:")
    print(classification_report(y, preds))

    print("\nROC-AUC:", roc_auc_score(y, -scores))

    return threshold


def save(model, scaler, threshold):
    joblib.dump(model, "models/isolation_forest.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(threshold, "models/threshold.pkl")

    logging.info("Model, scaler, and threshold saved.")

# ==================================================
# MAIN
# ==================================================

def main():
    df = load_data()

    X, y, scaler = preprocess(df)

    model = train_isolation_forest(X)

    threshold = evaluate(model, X, y)

    save(model, scaler, threshold)

    logging.info("Training pipeline completed successfully.")


if __name__ == "__main__":
    main()