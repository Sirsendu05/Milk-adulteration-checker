"""
generate_dataset.py
--------------------
Creates a synthetic dataset of milk samples (pure + adulterated) so you can
train and test a model BEFORE you have real lab data from your device.

Once your device is ready and you start collecting real sensor readings,
you should REPLACE this synthetic data with real, lab-verified samples.
A model is only as trustworthy as the data it learns from — synthetic data
is a placeholder to get your pipeline working, not a final product.

Run:
    python generate_dataset.py

Output:
    milk_data.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N_PER_CLASS = 400  # samples per class -> 1200 total

rows = []

# ---------------------------------------------------------------
# 1) PURE MILK
#    Typical raw cow/buffalo milk reference ranges (approximate,
#    commonly cited in dairy-science literature):
#    pH: 6.6 - 6.8
#    TDS: 3.0 - 3.4 % (~ represented here as a 0-10 scale for TDS meter)
#    Temperature: 4 - 40 C (depends on storage, not a strong indicator alone)
#    Colour: creamy white, scored 0-10 (10 = ideal creamy white)
#    Turbidity: naturally a bit turbid/cloudy due to fat & protein, NTU ~ 40-70
# ---------------------------------------------------------------
pure = pd.DataFrame({
    "pH": np.random.normal(6.7, 0.05, N_PER_CLASS),
    "TDS": np.random.normal(8.5, 0.4, N_PER_CLASS),
    "Temperature": np.random.normal(20, 8, N_PER_CLASS),
    "Colour": np.random.normal(9, 0.5, N_PER_CLASS),
    "Turbidity": np.random.normal(55, 6, N_PER_CLASS),
    "Label": "Pure"
})

# ---------------------------------------------------------------
# 2) WATER-DILUTED MILK
#    Water dilution: pH shifts slightly, TDS DROPS (fewer dissolved
#    solids), colour becomes paler/thinner, turbidity DROPS (less fat/protein
#    scattering light)
# ---------------------------------------------------------------
water_diluted = pd.DataFrame({
    "pH": np.random.normal(6.85, 0.08, N_PER_CLASS),
    "TDS": np.random.normal(5.5, 0.6, N_PER_CLASS),
    "Temperature": np.random.normal(20, 8, N_PER_CLASS),
    "Colour": np.random.normal(6, 0.8, N_PER_CLASS),
    "Turbidity": np.random.normal(35, 6, N_PER_CLASS),
    "Label": "Water_Diluted"
})

# ---------------------------------------------------------------
# 3) DETERGENT ADULTERATED
#    Detergent is added to make diluted milk look thick/frothy again.
#    pH rises noticeably (detergents are alkaline), turbidity spikes
#    (foaming/soap micelles), colour may look artificially bright.
# ---------------------------------------------------------------
detergent = pd.DataFrame({
    "pH": np.random.normal(7.6, 0.15, N_PER_CLASS),
    "TDS": np.random.normal(7.0, 0.6, N_PER_CLASS),
    "Temperature": np.random.normal(20, 8, N_PER_CLASS),
    "Colour": np.random.normal(8.5, 0.6, N_PER_CLASS),
    "Turbidity": np.random.normal(90, 10, N_PER_CLASS),
    "Label": "Detergent_Adulterated"
})

# ---------------------------------------------------------------
# 4) STARCH / SUGAR ADULTERATED
#    Starch or added sugar/salt is used to fake TDS/fat content back up
#    after dilution. TDS goes ABNORMALLY HIGH, pH stays close to normal,
#    colour slightly dull, turbidity moderately high (starch particles).
# ---------------------------------------------------------------
starch = pd.DataFrame({
    "pH": np.random.normal(6.75, 0.1, N_PER_CLASS),
    "TDS": np.random.normal(11.5, 0.8, N_PER_CLASS),
    "Temperature": np.random.normal(20, 8, N_PER_CLASS),
    "Colour": np.random.normal(7.5, 0.7, N_PER_CLASS),
    "Turbidity": np.random.normal(75, 8, N_PER_CLASS),
    "Label": "Starch_Adulterated"
})

df = pd.concat([pure, water_diluted, detergent, starch], ignore_index=True)

# Clip to realistic sensor ranges
df["pH"] = df["pH"].clip(4.0, 9.5)
df["TDS"] = df["TDS"].clip(0, 20)
df["Temperature"] = df["Temperature"].clip(0, 45)
df["Colour"] = df["Colour"].clip(0, 10)
df["Turbidity"] = df["Turbidity"].clip(0, 150)

# shuffle rows
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv("milk_data.csv", index=False)

print(f"Created milk_data.csv with {len(df)} rows.")
print(df["Label"].value_counts())