"""Train a Random Forest on the Heart Disease dataset and save it with joblib.

Usage: python scripts/train.py [path/to/heart.csv]
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "heart.csv"
OUT = ROOT / "model" / "heart_model.joblib"

FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

df = pd.read_csv(CSV).drop_duplicates()
X, y = df[FEATURES], df["target"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
model.fit(X_tr, y_tr)

pred = model.predict(X_te)
print(f"Test accuracy: {accuracy_score(y_te, pred):.3f}")
print(classification_report(y_te, pred))

OUT.parent.mkdir(exist_ok=True)
joblib.dump({"model": model, "features": FEATURES}, OUT)
print(f"Saved {OUT}")
