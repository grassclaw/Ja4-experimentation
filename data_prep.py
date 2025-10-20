#!/usr/bin/env python3
"""
data_prep.py

Reads a CSV of session-level encrypted-traffic features and labels
Preprocesses, optionally simulates ECH by masking JA4-like features,
and writes train/test splits and numpy/joblib files to disk.

No hardcoded paths. Use CLI args.
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib

def mask_ech(df, ja4_columns):
    """
    Simulate ECH by masking fields that would be hidden in a real Encrypted ClientHello.
    This function zeros or sets to NaN the JA4-like columns to emulate metadata concealment.
    """
    df = df.copy()
    for c in ja4_columns:
        if c in df.columns:
            df[c] = 0
    return df

def build_feature_matrix(df, feature_cols, label_col):
    X = df[feature_cols].astype(float).to_numpy()
    y = df[label_col].astype(str).to_numpy()
    return X, y

def main():
    p = argparse.ArgumentParser(description="Prepare encrypted traffic dataset from CSV.")
    p.add_argument("--input-csv", required=True, help="Path to CSV dataset")
    p.add_argument("--label-col", required=True, help="Column name for label (e.g., device or os)")
    p.add_argument("--feature-cols", required=True,
                   help="Comma separated list of feature column names")
    p.add_argument("--ja4-cols", default="", help="Comma separated list of JA4-like columns to mask for ECH simulation")
    p.add_argument("--test-size", type=float, default=0.2, help="Test split fraction")
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--simulate-ech", action="store_true", help="If set, mask JA4 columns to simulate ECH")
    p.add_argument("--out-dir", required=True, help="Directory to write outputs")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.input_csv)
    feature_cols = [c.strip() for c in args.feature_cols.split(",")]
    ja4_cols = [c.strip() for c in args.ja4_cols.split(",")] if args.ja4_cols else []

    if args.simulate_ech and ja4_cols:
        df = mask_ech(df, ja4_cols)

    X, y = build_feature_matrix(df, feature_cols, args.label_col)

    # Stratify if possible
    stratify = None
    try:
        stratify = df[args.label_col]
    except Exception:
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=args.test_size,
                                                        random_state=args.random_state,
                                                        stratify=stratify)

    # Save splits and metadata
    joblib.dump({"X_train": X_train, "y_train": y_train,
                 "X_test": X_test, "y_test": y_test,
                 "feature_cols": feature_cols},
                os.path.join(args.out_dir, "dataset_splits.joblib"))

    # Also save small CSVs for inspection
    pd.DataFrame(X_train, columns=feature_cols).to_csv(os.path.join(args.out_dir, "X_train.csv"), index=False)
    pd.DataFrame(X_test, columns=feature_cols).to_csv(os.path.join(args.out_dir, "X_test.csv"), index=False)
    pd.DataFrame({"y_train": y_train}).to_csv(os.path.join(args.out_dir, "y_train.csv"), index=False)
    pd.DataFrame({"y_test": y_test}).to_csv(os.path.join(args.out_dir, "y_test.csv"), index=False)

    print("Wrote prepared dataset to", args.out_dir)

if __name__ == "__main__":
    main()
