import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve
)
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("./processed_kelulusan.csv")

X = df.drop("Lulus", axis=1)
y = df["Lulus"]


X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)
print("Shapes:", X_train.shape, X_val.shape, X_test.shape)

# ----------------------------
# Pipeline Preprocessing
# ----------------------------
num_cols = X_train.select_dtypes(include="number").columns.tolist()

pre = ColumnTransformer([
    ("num", Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler())
    ]), num_cols)
], remainder="drop")

# ----------------------------
# Baseline Model (RF default)
# ----------------------------
rf = RandomForestClassifier(
    n_estimators=300, max_features="sqrt",
    class_weight="balanced", random_state=42
)

pipe = Pipeline([("pre", pre), ("clf", rf)])
pipe.fit(X_train, y_train)

# Validation baseline
y_val_pred = pipe.predict(X_val)
print("\n=== BASELINE Random Forest ===")
print("F1 (Val):", f1_score(y_val, y_val_pred, average="macro"))
print(classification_report(y_val, y_val_pred, digits=3))

# ----------------------------
# Cross-Validation (train)
# ----------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1_macro", n_jobs=-1)
print(f"CV F1-macro (Train): {scores.mean():.4f} ± {scores.std():.4f}")

# ----------------------------
# Hyperparameter Tuning
# ----------------------------
param_grid = {
    "clf__max_depth": [None, 6, 10, 14],
    "clf__min_samples_split": [2, 5, 10]
}

gs = GridSearchCV(pipe, param_grid=param_grid, cv=skf,
                  scoring="f1_macro", n_jobs=-1, verbose=1)
gs.fit(X_train, y_train)

print("\nBest Params:", gs.best_params_)
best_model = gs.best_estimator_

# Validation result after tuning
y_val_best = best_model.predict(X_val)
print("Tuned RF — F1(Val):", f1_score(y_val, y_val_best, average="macro"))
print(classification_report(y_val, y_val_best, digits=3))

# ----------------------------
# Final Test Evaluation
# ----------------------------
final_model = best_model
y_test_pred = final_model.predict(X_test)

print("\n=== FINAL TEST EVALUATION ===")
print(f"F1(test): {f1_score(y_test, y_test_pred, average='macro'):.4f}")
print(classification_report(y_test, y_test_pred, digits=3))
print("Confusion Matrix (test):\n", confusion_matrix(y_test, y_test_pred))

# ----------------------------
# ROC & PR Curve (tampil langsung)
# ----------------------------
if hasattr(final_model, "predict_proba"):
    y_test_proba = final_model.predict_proba(X_test)[:, 1]

    roc = roc_auc_score(y_test, y_test_proba)
    fpr, tpr, _ = roc_curve(y_test, y_test_proba)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, color="blue", lw=2, label=f"AUC = {roc:.3f}")
    plt.plot([0,1],[0,1], color="gray", lw=1, linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Test)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

    prec, rec, _ = precision_recall_curve(y_test, y_test_proba)
    plt.figure(figsize=(6,5))
    plt.plot(rec, prec, color="green", lw=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Test)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.show()

    print(f"ROC-AUC (test): {roc:.4f}")

# ----------------------------
# Feature Importance
# ----------------------------
try:
    importances = final_model.named_steps["clf"].feature_importances_
    feat_names = final_model.named_steps["pre"].get_feature_names_out()
    top = sorted(zip(feat_names, importances), key=lambda x: x[1], reverse=True)

    print("\n=== Feature Importance (Gini) ===")
    for name, val in top:
        print(f"{name}: {val:.4f}")

    plt.figure(figsize=(6,4))
    plt.barh([n for n, _ in reversed(top)], [v for _, v in reversed(top)])
    plt.title("Feature Importance (Random Forest)")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("(Info) Feature importance tidak tersedia:", e)
