#!/usr/bin/env python3
"""
evaluate.py

Load a saved model and test split then print classification report
and store a CSV summary. Intended for quick evaluation or repeating experiments.
"""

import argparse
import os
import joblib
import json
import numpy as np
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import pandas as pd

def main():
    p = argparse.ArgumentParser(description="Evaluate saved model on test data")
    p.add_argument("--model-path", required=True, help="Path to saved model joblib")
    p.add_argument("--splits-path", required=True, help="Path to dataset_splits.joblib")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    model = joblib.load(args.model_path)
    data = joblib.load(args.splits_path)
    X_test = data["X_test"]
    y_test = data["y_test"]

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred, labels=np.unique(y_test))

    # write outputs
    with open(os.path.join(args.out_dir, "eval_metrics.json"), "w") as f:
        json.dump({"accuracy": acc, "report": report}, f, indent=2)

    pd.DataFrame(report).transpose().to_csv(os.path.join(args.out_dir, "eval_classification_report.csv"))

    print("Evaluation done. Accuracy:", acc)
    print("Wrote evaluation results to", args.out_dir)

if __name__ == "__main__":
    main()
