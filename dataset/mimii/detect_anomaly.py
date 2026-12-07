
from pathlib import Path
import csv
import numpy as np
import joblib

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

base_folder = Path(__file__).resolve().parent

# Load extracted features
with open(base_folder / "fan_features.csv", "r", newline="") as file:
    rows = list(csv.DictReader(file))

# Features used by the model
feature_columns = [
    "rms",
    "peak_amplitude",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_bandwidth",
    "spectral_rolloff",
    "zero_crossing_rate"
]

# Separate normal and anomalous recordings
normal_rows = [r for r in rows if r["label"] == "normal"]
anomaly_rows = [r for r in rows if r["label"] == "anomaly"]

if len(normal_rows) < 5 or not anomaly_rows:
    raise ValueError("Insufficient normal or anomaly recordings.")

# Use only normal recordings for training
train_rows, test_normal_rows = train_test_split(
    normal_rows,
    test_size=0.2,
    random_state=42
)

# Test using unseen normal recordings and anomalous recordings
test_rows = test_normal_rows + anomaly_rows

def create_matrix(data):
    return np.array([
        [float(row[column]) for column in feature_columns]
        for row in data
    ])

X_train = create_matrix(train_rows)
X_test = create_matrix(test_rows)

# Standardise the features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=150,
    contamination="auto",
    random_state=42
)

model.fit(X_train)

# Predict
predictions = model.predict(X_test)

# -1 means anomalous; 1 means normal
actual = [
    0 if row["label"] == "normal" else 1
    for row in test_rows
]

predicted = [
    1 if prediction == -1 else 0
    for prediction in predictions
]

# Calculate results
true_positive = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
false_positive = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
true_negative = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
false_negative = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))

# Display results
print("\nANOMALY DETECTION RESULTS")
print("------------------------------")
print("Training recordings:", len(train_rows))
print("Testing recordings:", len(test_rows))
print("Correctly detected anomalies:", true_positive)
print("Missed anomalies:", false_negative)
print("False alarms:", false_positive)
print("Correctly identified normal recordings:", true_negative)

# Display individual predictions
print("\nINDIVIDUAL PREDICTIONS")

for row, prediction in zip(test_rows, predictions):
    status = "ANOMALOUS" if prediction == -1 else "NORMAL"
    print(row["recording"], "->", status)

# Save the trained model and scaler
joblib.dump(
    {
        "model": model,
        "scaler": scaler,
        "features": feature_columns
    },
    base_folder / "audio_anomaly_model.joblib"
)

print("\nModel saved successfully!")
