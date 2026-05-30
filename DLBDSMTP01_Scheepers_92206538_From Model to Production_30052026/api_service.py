#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
====================================================
FLASK PREDICTION API
====================================================

Purpose:
--------
This Flask application:

1. Loads trained anomaly model
2. Receives sensor data through REST API
3. Generates anomaly predictions
4. Returns JSON responses

The API acts as the production inference service.

Author:
-------
E-Lone Scheepers


====================================================
"""


# ==================================================
# IMPORTS
# ==================================================

from flask import Flask, request, jsonify
import numpy as np
import joblib

# ==================================================
# APP SETUP
# ==================================================

app = Flask(__name__)

# ==================================================
# LOAD MODEL
# ==================================================

print("Loading model and scaler...")

model = joblib.load("models/isolation_forest_model.pkl")
scaler = joblib.load("models/scaler.pkl")

print("Model loaded successfully.")

# ==================================================
# HEALTH CHECK
# ==================================================

@app.route("/", methods=["GET"])
def home():
    return jsonify({"status": "API running"})

# ==================================================
# PREDICTION ENDPOINT
# ==================================================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    if not data:
        return jsonify({"error": "No JSON received"}), 400

    try:
        features = [
            float(data["air_temperature"]),
            float(data["process_temperature"]),
            float(data["rotational_speed"]),
            float(data["torque"]),
            float(data["tool_wear"])
        ]

        X = np.array(features).reshape(1, -1)
        X_scaled = scaler.transform(X)

        pred = model.predict(X_scaled)[0]
        score = model.decision_function(X_scaled)[0]

        return jsonify({
            "prediction": "anomaly" if pred == -1 else "normal",
            "anomaly_score": float(score)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ==================================================
# RUN SERVER
# ==================================================

if __name__ == "__main__":

    print("Starting API on http://127.0.0.1:5001")

    app.run(
        host="127.0.0.1",
        port=5001,
        debug=False,
        use_reloader=False
    )