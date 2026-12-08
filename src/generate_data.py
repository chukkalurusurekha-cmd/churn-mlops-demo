"""Create a synthetic customer churn dataset (no download needed)."""
import numpy as np
import pandas as pd


def make_data(n: int = 3000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    monthly_charges = rng.normal(70 if not drift else 95, 20, n).clip(20, 150)
    support_calls = rng.poisson(2 if not drift else 4, n)
    contract_months = rng.choice([1, 12, 24], n, p=[0.55, 0.30, 0.15])

    # Churn is more likely for short tenure, high charges, many support calls, monthly contracts
    score = (
        -0.04 * tenure
        + 0.025 * monthly_charges
        + 0.35 * support_calls
        - 0.05 * contract_months
        - 1.2
    )
    prob = 1 / (1 + np.exp(-score))
    churn = (rng.random(n) < prob).astype(int)

    return pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges.round(2),
            "support_calls": support_calls,
            "contract_months": contract_months,
            "churn": churn,
        }
    )


if __name__ == "__main__":
    make_data().to_csv("data/train.csv", index=False)
    make_data(n=1000, seed=7, drift=True).to_csv("data/new_data_drifted.csv", index=False)
    make_data(n=1000, seed=8, drift=False).to_csv("data/new_data_normal.csv", index=False)
    print("Created data/train.csv, data/new_data_normal.csv, data/new_data_drifted.csv")
