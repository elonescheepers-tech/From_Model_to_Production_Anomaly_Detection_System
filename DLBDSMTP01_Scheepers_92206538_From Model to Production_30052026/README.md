# IoT-Based Predictive Maintenance System (Anomaly Detection with Isolation Forest)

## Overview

This project implements an end-to-end IoT-based anomaly detection system for predictive maintenance in a smart manufacturing environment. It simulates industrial sensor data streams, preprocesses and cleans the data, trains an Isolation Forest model for anomaly detection, and exposes real-time predictions through a REST API.

The system is designed as a prototype of an Industry 4.0 architecture, combining IoT stream simulation, machine learning (Isolation Forest), REST API deployment (Flask), and real-time inference.

## Project Objectives

- Simulate industrial IoT sensor streams
- Clean and preprocess manufacturing dataset
- Engineer predictive maintenance features
- Train an unsupervised anomaly detection model (Isolation Forest)
- Deploy the model via a REST API
- Simulate real-time inference via streaming events


## Execution Order (IMPORTANT)

Run the pipeline in this exact order:

STEP 1 – Data Preparation

python data_preparation.py

Output:
- data/ai4i2020_cleaned.csv

This script:
- Renames raw dataset columns
- Creates anomaly labels
- Engineers features
- Cleans dataset
- Saves final dataset

STEP 2 – Model Training

python train_model.py

Output:
- models/isolation_forest_model.pkl
- models/scaler.pkl
- models/threshold.pkl

Also prints:
- Confusion Matrix
- Classification Report
- ROC-AUC
- PR-AUC

STEP 3 – Start API Service (REQUIRED TERMINAL RUN)

Open a NEW terminal window and run:

python api_service.py

The API runs at:

http://127.0.0.1:5000

IMPORTANT:
The API must be running before the stream simulator.

STEP 4 – Run Stream Simulator

In another terminal:

python stream_simulator.py

This script:
- Reads dataset row-by-row
- Converts each row into an IoT event
- Sends HTTP requests to the API
- Receives anomaly predictions in real time


## System Workflow

1. Raw dataset is loaded
2. Column names are standardised
3. Feature engineering is applied
4. Isolation Forest model is trained
5. Model artifacts are saved
6. Flask API loads model for inference
7. Stream simulator sends real-time events
8. API returns anomaly predictions

## Important Notes

- api_service.py MUST run before stream_simulator.py
- stream_simulator depends on API responses
- model + scaler must be trained before API startup
- feature names must remain consistent across all scripts

