"""
predict.py
----------
Loads the trained model and asks YOU to manually type in sensor readings
(pH, TDS, Temperature, Colour, Turbidity) for one milk sample, then prints
a detailed adulteration report.

This manual-input version is a stand-in for your device: later, instead of
typing numbers in, your device firmware will send these same five numbers
into this same prediction logic automatically (e.g. over serial/USB, or
via an API call from your app).

Run:
    python predict.py
"""

import numpy as np
import pandas as pd
import joblib

FEATURES = ["pH", "TDS", "Temperature", "Colour", "Turbidity"]

# Reasonable safety bounds just to catch obvious typos, not to judge the milk
BOUNDS = {
    "pH": (0, 14),
    "TDS": (0, 30),
    "Temperature": (-5, 60),
    "Colour": (0, 10),
    "Turbidity": (0, 300),
}


def get_float_input(prompt, low, high):
    while True:
        raw = input(prompt)
        try:
            val = float(raw)
        except ValueError:
            print("  Please enter a number (e.g. 6.7).")
            continue
        if not (low <= val <= high):
            print(f"  Value looks out of range ({low}-{high}). Double check the sensor reading.")
            continue
        return val


def load_artifacts():
    model = joblib.load("milk_model.joblib")
    scaler = joblib.load("scaler.joblib")
    encoder = joblib.load("label_encoder.joblib")
    return model, scaler, encoder


def build_report(label, probabilities, class_names, values):
    print("\n" + "=" * 50)
    print("        MILK SAMPLE ADULTERATION REPORT")
    print("=" * 50)
    print("\nInput readings:")
    for feat, val in values.items():
        print(f"  {feat:<12}: {val}")

    print(f"\nPredicted category : {label}")

    # Sort classes by probability, descending, for a clear confidence breakdown
    order = np.argsort(probabilities)[::-1]
    print("\nConfidence breakdown:")
    for idx in order:
        print(f"  {class_names[idx]:<25}: {probabilities[idx] * 100:5.1f}%")

    top_conf = probabilities[order[0]] * 100
    print("\nVerdict:")
    if label == "Pure":
        print(f"  Sample appears PURE with {top_conf:.1f}% confidence.")
    else:
        print(f"  Sample appears ADULTERATED ({label}) with {top_conf:.1f}% confidence.")
    print("=" * 50 + "\n")


def main():
    print("Loading trained model...")
    model, scaler, encoder = load_artifacts()

    print("\nEnter the sensor readings for this milk sample:\n")
    values = {
        "pH": get_float_input("  pH (e.g. 6.7): ", *BOUNDS["pH"]),
        "TDS": get_float_input("  TDS (0-20 scale, e.g. 8.5): ", *BOUNDS["TDS"]),
        "Temperature": get_float_input("  Temperature in C (e.g. 20): ", *BOUNDS["Temperature"]),
        "Colour": get_float_input("  Colour score 0-10 (10 = ideal creamy white): ", *BOUNDS["Colour"]),
        "Turbidity": get_float_input("  Turbidity in NTU (e.g. 55): ", *BOUNDS["Turbidity"]),
    }

    X = pd.DataFrame([[values[f] for f in FEATURES]], columns=FEATURES)
    X_scaled = scaler.transform(X)

    pred_encoded = model.predict(X_scaled)[0]
    pred_label = encoder.inverse_transform([pred_encoded])[0]
    probabilities = model.predict_proba(X_scaled)[0]

    build_report(pred_label, probabilities, encoder.classes_, values)


if __name__ == "__main__":
    main()