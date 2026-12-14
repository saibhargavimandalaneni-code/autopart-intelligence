
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    average_precision_score
)

ROOT = Path(__file__).resolve().parents[1]

# MODEL 1: OFFICIAL UCI DATASET

df = pd.read_csv(ROOT / "data/raw/ai4i2020.csv")

print("Dataset shape:", df.shape)
print("Missing values:\n", df.isnull().sum())
print("Target distribution:\n",
      df["Machine failure"].value_counts())

df.columns = df.columns.str.replace(
    r"\s*\[.*?\]", "", regex=True
).str.strip()

features = [
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Type"
]

clean = df[features + ["Machine failure"]].dropna()

clean.to_csv(
    ROOT / "data/processed/ai4i_cleaned.csv",
    index=False
)

X = clean[features].copy()
X["Type"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
y = clean["Machine failure"]

def train(X, y, name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2,
        random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1 Score": f1_score(y_test, pred, zero_division=0),
        "ROC AUC": roc_auc_score(y_test, prob),
        "Average Precision": average_precision_score(y_test, prob),
        "Confusion Matrix": confusion_matrix(y_test, pred).tolist()
    }

    joblib.dump(model, ROOT / "models" / (name + ".pkl"))

    print("\n", name)
    print(json.dumps(metrics, indent=4))

    return metrics

machine_metrics = train(X, y, "machine_failure_model")

# GENERATE SYNTHETIC AUTOMOTIVE DATA

rng = np.random.default_rng(42)
n = 3000

data = pd.DataFrame({
    "timestamp": pd.date_range(
        "2026-01-01", periods=n, freq="h"
    ),
    "production_line_id": rng.choice(
        ["LINE-01", "LINE-02", "LINE-03"], n
    ),
    "machine_id": rng.choice(
        ["CNC-01", "CNC-02", "CNC-03",
         "CNC-04", "CNC-05"], n
    ),
    "component_type": rng.choice(
        ["Brake Disc", "Gear Shaft", "Bearing",
         "Engine Component", "Metal Bracket"], n
    ),
    "machine_type": rng.choice(
        ["CNC", "Milling", "Grinding"], n
    ),
    "temperature": rng.uniform(35, 95, n),
    "vibration": rng.uniform(1, 12, n),
    "rotational_speed": rng.integers(1200, 2800, n),
    "torque": rng.uniform(20, 80, n),
    "tool_wear": rng.integers(0, 250, n),
    "last_maintenance_days": rng.integers(1, 100, n),
    "stock_percentage": rng.uniform(10, 100, n),
    "supplier_delay_days": rng.integers(0, 8, n),
    "workers_required": rng.integers(20, 50, n),
    "shift_type": rng.choice(
        ["Morning", "Evening", "Night"], n
    ),
    "target_output": rng.integers(200, 1000, n)
})

data["workers_available"] = (
    data["workers_required"] *
    rng.uniform(0.5, 1, n)
).astype(int)

data["workforce_percentage"] = (
    data["workers_available"] /
    data["workers_required"] * 100
)

data["absenteeism_rate"] = (
    100 - data["workforce_percentage"]
)

data["maintenance_due_days"] = (
    60 - data["last_maintenance_days"]
)

data["required_stock"] = rng.integers(100, 1000, n)

data["available_stock"] = (
    data["required_stock"] *
    data["stock_percentage"] / 100
).astype(int)

data["material_name"] = rng.choice(
    ["Steel", "Aluminium", "Cast Iron"], n
)

data["defect_rate"] = np.clip(
    rng.uniform(0, 3, n)
    + data["tool_wear"] / 60
    + data["vibration"] / 5,
    0, 15
)

data["inspected_count"] = 200

data["defect_count"] = (
    data["defect_rate"] * 2
).round().astype(int)

data["defect_rate"] = (
    data["defect_count"] /
    data["inspected_count"] * 100
)

efficiency = np.minimum(
    data["stock_percentage"],
    data["workforce_percentage"]
) / 100

data["actual_output"] = (
    data["target_output"] * efficiency *
    (1 - data["defect_rate"] / 100)
).astype(int)

data["production_rate"] = (
    data["actual_output"] / 8
)

data["production_delay_minutes"] = (
    (1 - data["actual_output"] /
     data["target_output"]) * 480
).round()

data["downtime_hours"] = (
    data["production_delay_minutes"] / 60
).round(2)

data["machine_status"] = np.where(
    (data["temperature"] > 80) |
    (data["vibration"] > 9) |
    (data["tool_wear"] > 210),
    "Warning", "Normal"
)

data["quality_status"] = np.where(
    data["defect_rate"] > 6,
    "Warning", "Normal"
)

data["maintenance_issue"] = np.where(
    data["maintenance_due_days"] < 0,
    "Overdue", "Normal"
)

data["shift_id"] = data["shift_type"].map({
    "Morning": "S1",
    "Evening": "S2",
    "Night": "S3"
})

# Synthetic operational disruption labels

data["disruption"] = (
    (data["temperature"] > 80) |
    (data["vibration"] > 9) |
    (data["tool_wear"] > 210) |
    (data["stock_percentage"] < 30) |
    (data["workforce_percentage"] < 65) |
    (data["defect_rate"] > 6)
).astype(int)

data.to_csv(
    ROOT / "data/processed/automotive_operations.csv",
    index=False
)

# MODEL 2: OPERATIONAL DISRUPTION

operational_features = [
    "temperature",
    "vibration",
    "tool_wear",
    "stock_percentage",
    "workforce_percentage",
    "defect_rate",
    "last_maintenance_days",
    "supplier_delay_days"
]

disruption_metrics = train(
    data[operational_features],
    data["disruption"],
    "disruption_model"
)

joblib.dump({
    "machine_features": features,
    "operational_features": operational_features,
    "type_encoding": {"L": 0, "M": 1, "H": 2}
}, ROOT / "models/preprocessors.pkl")

with open(ROOT / "models/metrics.json", "w") as f:
    json.dump({
        "Machine Failure": machine_metrics,
        "Production Disruption": disruption_metrics
    }, f, indent=4)

print("\nSUCCESS: Both models trained!")
print("Automotive records:", len(data))
print("Datasets and models saved.")
