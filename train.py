#!/usr/bin/env python3
"""
train.py

Loads dataset_splits.joblib from data_prep step, trains RandomForest and SVM,
saves models and training metrics. Writes confusion matrix image and a metrics JSON.

No hardcoded paths. Use CLI args.
"""

import argparse
import os
import joblib
import json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

def save_confusion_matrix(cm, labels, out_path, title="Confusion Matrix"):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def main():
    p = argparse.ArgumentParser(description="Train models on prepared dataset.")
    p.add_argument("--splits-path", required=True, help="Path to dataset_splits.joblib")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--rf-n-estimators", type=int, default=150)
    p.add_argument("--svm-kernel", default="rbf")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    data = joblib.load(args.splits_path)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    feature_cols = data.get("feature_cols", None)

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=args.rf_n_estimators, random_state=args.random_state)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, y_pred_rf)
    report_rf = classification_report(y_test, y_pred_rf, output_dict=True)
    cm_rf = confusion_matrix(y_test, y_pred_rf, labels=np.unique(y_test))

    # Train SVM
    svm = SVC(kernel=args.svm_kernel, probability=False, random_state=args.random_state)
    svm.fit(X_train, y_train)
    y_pred_svm = svm.predict(X_test)
    acc_svm = accuracy_score(y_test, y_pred_svm)
    report_svm = classification_report(y_test, y_pred_svm, output_dict=True)
    cm_svm = confusion_matrix(y_test, y_pred_svm, labels=np.unique(y_test))

    # Save models
    joblib.dump(rf, os.path.join(args.out_dir, "rf_model.joblib"))
    joblib.dump(svm, os.path.join(args.out_dir, "svm_model.joblib"))

    # Save metrics
    metrics = {
        "rf": {"accuracy": acc_rf, "report": report_rf},
        "svm": {"accuracy": acc_svm, "report": report_svm}
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Save confusion matrix images
    labels = list(np.unique(y_test))
    save_confusion_matrix(cm_rf, labels, os.path.join(args.out_dir, "confusion_rf.png"), title="RF Confusion Matrix")
    save_confusion_matrix(cm_svm, labels, os.path.join(args.out_dir, "confusion_svm.png"), title="SVM Confusion Matrix")

    # Feature importances
    if hasattr(rf, "feature_importances_") and feature_cols:
        importances = rf.feature_importances_
        fi = dict(zip(feature_cols, importances.tolist()))
        with open(os.path.join(args.out_dir, "feature_importances.json"), "w") as f:
            json.dump(fi, f, indent=2)

    print("Training complete. Models and metrics written to", args.out_dir)

if __name__ == "__main__":
    main()
