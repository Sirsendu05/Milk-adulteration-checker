"""
train_model.py
---------------
Trains a Random Forest classifier on milk sample data (pH, TDS, Temperature,
Colour, Turbidity) to predict the adulteration category, and saves the
trained model + label encoder + scaler to disk so predict.py can reuse them.

Run:
    python train_model.py

Requires milk_data.csv to already exist (run generate_dataset.py first,
or replace it with your own real-world CSV in the same column format).
"""

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

FEATURES = ["pH", "TDS", "Temperature", "Colour", "Turbidity"]
TARGET = "Label"

def main():
    df = pd.read_csv("milk_data.csv")

    X = df[FEATURES]
    y = df[TARGET]

    # Encode text labels ("Pure", "Water_Diluted", ...) into numbers
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    # Split into training data (80%) and test data (20%) so we can check
    # accuracy on samples the model has never seen
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    # Scale features so no single feature (like TDS with larger numbers)
    # dominates the others just because of its scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Random Forest: a strong, beginner-friendly default for tabular data
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=encoder.classes_))
    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    # Feature importance (which sensor readings matter most to the model)
    importances = pd.Series(model.feature_importances_, index=FEATURES)
    print("\n=== Feature Importance ===")
    print(importances.sort_values(ascending=False))

    # Save everything needed to make predictions later
    joblib.dump(model, "milk_model.joblib")
    joblib.dump(scaler, "scaler.joblib")
    joblib.dump(encoder, "label_encoder.joblib")
    print("\nSaved: milk_model.joblib, scaler.joblib, label_encoder.joblib")

if __name__ == "__main__":
    main()