import os
import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from imblearn.over_sampling import SMOTE

from feature_engineering import prepare_data

# Optional
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# -----------------------------
# Load Dataset
# -----------------------------

print("Loading dataset...")

df = pd.read_csv("data/creditcard.csv")

# -----------------------------
# Feature Engineering
# -----------------------------

X_train, X_test, y_train, y_test, scaler = prepare_data(df)

# -----------------------------
# Apply SMOTE
# -----------------------------

print("Applying SMOTE...")

smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("\nBalanced Class Distribution")
print(y_train_balanced.value_counts())

# -----------------------------
# Models
# -----------------------------

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),
}

if XGBOOST_AVAILABLE:
    models["XGBoost"] = XGBClassifier(
        random_state=42,
        eval_metric="logloss"
    )

# -----------------------------
# Train & Evaluate
# -----------------------------

best_model = None
best_auc = 0
best_name = ""

for name, model in models.items():

    print("\n" + "=" * 60)
    print(f"Training {name}")
    print("=" * 60)

    model.fit(X_train_balanced, y_train_balanced)

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(y_test, predictions)

    recall = recall_score(y_test, predictions)

    f1 = f1_score(y_test, predictions)

    auc = roc_auc_score(y_test, probabilities)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC AUC   : {auc:.4f}")

    print("\nConfusion Matrix")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report")
    print(classification_report(y_test, predictions))

    if auc > best_auc:
        best_auc = auc
        best_model = model
        best_name = name

# -----------------------------
# Save Best Model
# -----------------------------

os.makedirs("saved_models", exist_ok=True)

joblib.dump(best_model, "saved_models/fraud_model.pkl")
joblib.dump(scaler, "saved_models/scaler.pkl")

print("\n" + "=" * 60)
print(f"Best Model : {best_name}")
print(f"ROC AUC    : {best_auc:.4f}")
print("Model Saved Successfully!")
print("=" * 60)