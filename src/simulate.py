"""Synthetic customer base for a subscription service, with a churn label for the next 60 days.

The churn probability is driven by a known mix of effects (usage decline, payment problems,
contract type, support contacts, tenure), including non-linear ones, so that a flexible model
has something real to find beyond a linear baseline. No real company data is used.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 7
N = 40_000


def simulate(n: int = N, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    plan = rng.choice(["basic", "standard", "premium"], size=n, p=[0.45, 0.4, 0.15])
    fee = np.select([plan == "basic", plan == "standard"], [29.0, 49.0], 79.0) * rng.uniform(0.9, 1.1, n)
    contract = rng.choice(["monthly", "annual"], size=n, p=[0.65, 0.35])
    tenure = np.clip(rng.gamma(2.0, 9.0, n), 1, 120).round()
    region = rng.choice(["north", "south", "east", "west", "capital"], size=n)
    channel = rng.choice(["online", "partner", "sales_rep"], size=n, p=[0.55, 0.3, 0.15])
    discount = rng.random(n) < 0.25

    base_usage = rng.gamma(3.0, 3.0, n)
    usage_prev_60d = rng.poisson(base_usage * 2)
    decline = rng.beta(2, 5, n)  # share of usage lost recently
    usage_last_30d = rng.poisson(base_usage * (1 - decline))
    tickets_90d = rng.poisson(0.4 + 0.6 * (rng.random(n) < 0.2), n)
    payment_failures_6m = rng.poisson(0.15, n)
    days_since_last_use = np.where(usage_last_30d == 0, rng.integers(30, 90, n), rng.integers(0, 30, n))

    usage_trend = (usage_last_30d + 1) / (usage_prev_60d / 2 + 1)

    # Known churn mechanism (log-odds)
    z = (
        -2.6
        + 1.4 * (contract == "monthly")
        - 0.9 * np.log1p(tenure) / np.log(121) * 2
        + 1.6 * (usage_trend < 0.5)                 # sharp usage drop
        + 0.8 * (usage_last_30d == 0)
        + 0.55 * np.minimum(tickets_90d, 4)
        + 0.9 * np.minimum(payment_failures_6m, 2)
        + 0.012 * (fee - 45) * (contract == "monthly")
        - 0.5 * discount
        + 0.4 * (channel == "partner")
        + 0.7 * ((tenure < 4) & (contract == "monthly"))  # early-life churn
        + rng.normal(0, 0.35, n)
    )
    p = 1 / (1 + np.exp(-z))
    churn = rng.random(n) < p

    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "plan": plan,
        "monthly_fee": fee.round(2),
        "contract": contract,
        "tenure_months": tenure.astype(int),
        "region": region,
        "acquisition_channel": channel,
        "has_discount": discount.astype(int),
        "usage_prev_60d": usage_prev_60d,
        "usage_last_30d": usage_last_30d,
        "days_since_last_use": days_since_last_use,
        "support_tickets_90d": tickets_90d,
        "payment_failures_6m": payment_failures_6m,
        "churn_next_60d": churn.astype(int),
    })


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data"
    out.mkdir(exist_ok=True)
    df = simulate()
    df.to_csv(out / "customers.csv", index=False)
    print(f"{len(df):,} customers, churn rate {df.churn_next_60d.mean():.1%}")
