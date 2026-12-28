"""Train the deployment model exactly as in the notebook: tuned
HistGradientBoosting (learning_rate=0.03, max_iter=200, max_leaf_nodes=15,
min_samples_leaf=10, class_weight='balanced', random_state=42) on the 60%
training split (stratified, seed 42). Decision threshold = 0.85.
Run:  python train_model.py   ->  creates model.pkl
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SENSOR_COLS = ["Air temperature [K]", "Process temperature [K]",
               "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
ENGINEERED = ["Temperature difference [K]", "Mechanical power [W]",
              "Tool wear x Torque [minNm]"]
NUMERIC_COLS = SENSOR_COLS + ENGINEERED
FEATURES = NUMERIC_COLS + ["Type"]
THRESHOLD = 0.85


def add_features(data):
    data = data.copy()
    data["Temperature difference [K]"] = (
        data["Process temperature [K]"] - data["Air temperature [K]"])
    data["Mechanical power [W]"] = (
        data["Torque [Nm]"] * data["Rotational speed [rpm]"] * 2 * np.pi / 60)
    data["Tool wear x Torque [minNm]"] = data["Tool wear [min]"] * data["Torque [Nm]"]
    return data


def main():
    df = pd.read_csv("predictive_maintenance.csv")
    df = df.drop_duplicates().dropna(subset=SENSOR_COLS + ["Type", "Target"])
    df["Type"] = df["Type"].astype(str).str.strip().str.upper()
    df = df[df["Type"].isin(["L", "M", "H"])]
    for col in SENSOR_COLS + ["Target"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=SENSOR_COLS + ["Target"])
    df["Target"] = df["Target"].astype(int)
    df = add_features(df)

    X, y = df[FEATURES], df["Target"]
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=42)  # same 60% train split

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])
    model = Pipeline([("preprocessor", preprocessor),
                      ("model", HistGradientBoostingClassifier(
                          learning_rate=0.03, max_iter=200, max_leaf_nodes=15,
                          min_samples_leaf=10, class_weight="balanced",
                          random_state=42))])
    model.fit(X_train, y_train)
    joblib.dump(model, "model.pkl", compress=3)
    print(f"Trained on {len(X_train)} rows (60% split). Saved model.pkl")
    print(f"Use threshold {THRESHOLD} on the failure probability.")


if __name__ == "__main__":
    main()
