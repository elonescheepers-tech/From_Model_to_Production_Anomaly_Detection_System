#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
====================================================
DATASET PREPARATION & VALIDATION
====================================================

Purpose:
--------
This script:

1. Loads raw AI4I dataset
2. Validates required columns
3. Removes duplicates
4. Handles missing values
5. Performs basic integrity checks
6. Saves a cleaned dataset for training

Author:
-------
E-Lone Scheepers


Output:
-------
Clean dataset ready for training

====================================================
"""

# ==================================================
# IMPORTS
# ==================================================

import pandas as pd
import os

# ==================================================
# DATA
# ==================================================

INPUT_PATH = "data/ai4i2020.csv"
OUTPUT_PATH = "data/ai4i2020_cleaned.csv"


def load_data():
    """Loads raw dataset."""
    print("Loading dataset...")
    df = pd.read_csv(INPUT_PATH)
    print("Dataset loaded successfully.")
    print(f"Shape: {df.shape}")
    return df


def rename_columns(df):
    """
    Standardises column names for ML pipeline consistency.
    This prevents KeyErrors downstream.
    """

    print("\nRenaming columns...")

    df = df.rename(columns={
        "Air temperature [K]": "air_temperature",
        "Process temperature [K]": "process_temperature",
        "Rotational speed [rpm]": "rotational_speed",
        "Torque [Nm]": "torque",
        "Tool wear [min]": "tool_wear",
        "Machine failure": "machine_failure"
    })

    print("Columns renamed.")
    return df

# ==================================================
# ANOMALY LABEL
# ==================================================

def create_anomaly_label(df):
    """
    Creates binary anomaly label for supervised evaluation.
    """

    print("\nCreating anomaly label...")

    # 1 = anomaly, 0 = normal
    df["anomaly_label"] = df["machine_failure"].astype(int)

    return df

# ==================================================
# FEATURE ENGINEERING
# ==================================================


def feature_engineering(df):
    """
    Adds engineered features used in BOTH training and streaming.
    """

    print("\nFeature engineering...")

    df["power"] = df["torque"] * df["rotational_speed"]
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["wear_rate"] = df["tool_wear"] / (df["rotational_speed"] + 1e-6)

    print("Feature engineering completed.")
    return df

# ==================================================
# DATA CLEANING
# ==================================================


def clean_data(df):
    """Basic cleaning step."""
    print("\nCleaning dataset...")

    before = len(df)
    df = df.drop_duplicates()
    after = len(df)

    print(f"Duplicates removed: {before - after}")
    return df


def validate_columns(df):
    """
    Ensures ALL required columns exist before training.
    """

    print("\nValidating transformed dataset...")

    required = [
        "air_temperature",
        "process_temperature",
        "rotational_speed",
        "torque",
        "tool_wear",
        "power",
        "temp_diff",
        "wear_rate",
        "anomaly_label"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    print("Validation successful.")
    return df


def save(df):
    """Saves cleaned dataset."""
    os.makedirs("data", exist_ok=True)

    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nClean dataset saved to: {OUTPUT_PATH}")

# ==================================================
# MAIN
# ==================================================

def main():
    df = load_data()
    df = rename_columns(df)
    df = create_anomaly_label(df)
    df = clean_data(df)
    df = feature_engineering(df)
    df = validate_columns(df)
    save(df)

    print("\nSTEP 1 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()