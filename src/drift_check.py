"""Simple data drift check: compare new data to training data (KS test + mean shift).

Usage: python -m src.drift_check data/new_data_drifted.csv
"""
import sys
import pandas as pd
from scipy.stats import ks_2samp

FEATURES = ["tenure", "monthly_charges", "support_calls", "contract_months"]
P_THRESHOLD = 0.01


def check_drift(reference: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in FEATURES:
        stat, p = ks_2samp(reference[col], new[col])
        rows.append(
            {
                "feature": col,
                "train_mean": round(reference[col].mean(), 2),
                "new_mean": round(new[col].mean(), 2),
                "ks_stat": round(stat, 3),
                "p_value": round(p, 5),
                "drift": p < P_THRESHOLD,
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    new_path = sys.argv[1] if len(sys.argv) > 1 else "data/new_data_drifted.csv"
    report = check_drift(pd.read_csv("data/train.csv"), pd.read_csv(new_path))
    print(report.to_string(index=False))
    drifted = report[report["drift"]]["feature"].tolist()
    if drifted:
        print(f"\nDRIFT DETECTED in: {drifted} -> consider retraining the model.")
    else:
        print("\nNo drift detected. Model is fine.")
