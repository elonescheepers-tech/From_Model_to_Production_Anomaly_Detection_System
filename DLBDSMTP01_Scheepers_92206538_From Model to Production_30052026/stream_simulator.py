"""
====================================================
IoT Stream Simulation using AI4I 2020 Dataset
====================================================

Purpose:
--------
This script simulates a continuous industrial IoT
sensor stream using a static predictive maintenance
dataset.

The simulator continuously:
1. Reads sensor measurements from the dataset
2. Converts rows into JSON events
3. Sends events to a prediction REST API
4. Waits briefly to imitate live sensor behavior

This simulates a real factory environment where
machines continuously send sensor measurements.

Author:
-------
E-Lone Scheepers

Project:
--------
Anomaly Detection in an IoT Setting

====================================================
"""

# ==================================================
# IMPORTS
# ==================================================

import pandas as pd
import joblib
import time

# Load model artifacts
model = joblib.load("models/isolation_forest.pkl")
scaler = joblib.load("models/scaler.pkl")
threshold = joblib.load("models/threshold.pkl")

# ==================================================
# COMPUTE FEATURES
# ==================================================

def compute_features(event):
    """
    MUST match training exactly.
    """

    required = [
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear"
    ]

    for col in required:
        if col not in event:
            raise KeyError(f"Missing column: {col}")

    event["power"] = event["torque"] * event["rotational_speed"]
    event["temp_diff"] = event["process_temperature"] - event["air_temperature"]
    event["wear_rate"] = event["tool_wear"] / (event["rotational_speed"] + 1e-6)

    return event

# ==================================================
# SCORE EVENTS
# ==================================================

def score_event(event):
    """
    Converts event → model score.
    """

    df = pd.DataFrame([event])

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

    X = scaler.transform(df[features])

    return model.decision_function(X)[0]

# ==================================================
# PREDICT
# ==================================================

def predict(event):
    event = compute_features(event)

    score = score_event(event)

    prediction = "anomaly" if score < threshold else "normal"

    return score, prediction


def run_stream():
    print("Loading dataset...")

    df = pd.read_csv("data/ai4i2020_cleaned.csv")

    for _, row in df.iterrows():

        event = row.to_dict()

        score, pred = predict(event)

        print("\nEvent processed:")
        print("Score:", score, "Prediction:", pred)

        time.sleep(0.2)


if __name__ == "__main__":
    run_stream()
