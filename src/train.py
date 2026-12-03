"""Train and evaluate churn models, then turn scores into a retention decision.

1. Logistic regression baseline vs. gradient boosting (scikit-learn HistGradientBoosting).
2. Evaluation on a held-out set: ROC AUC, PR AUC, calibration, lift in the top decile.
3. Business view: which customers to target with a retention offer, given its cost and success rate.
4. Explainability: permutation importance.

Run: python src/train.py   (writes figures/ and reports/metrics.json)
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
REP = ROOT / "reports"
SEED = 42

# Retention offer economics (illustrative assumptions, change to your own)
OFFER_COST = 15.0        # cost of contacting + discount per targeted customer
SAVE_RATE = 0.30         # share of would-be churners the offer keeps
MONTHS_SAVED = 6         # extra months a saved customer stays

CATEGORICAL = ["plan", "contract", "region", "acquisition_channel"]
TARGET = "churn_next_60d"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["usage_trend"] = (df.usage_last_30d + 1) / (df.usage_prev_60d / 2 + 1)
    df["no_use_30d"] = (df.usage_last_30d == 0).astype(int)
    return df


def lift_top_decile(y, score):
    top = np.argsort(-score)[: len(score) // 10]
    return y[top].mean() / y.mean()


def main():
    FIG.mkdir(exist_ok=True)
    REP.mkdir(exist_ok=True)
    df = add_features(pd.read_csv(ROOT / "data" / "customers.csv"))
    features = [c for c in df.columns if c not in ("customer_id", TARGET)]
    numeric = [c for c in features if c not in CATEGORICAL]

    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df[TARGET].values, test_size=0.25, stratify=df[TARGET], random_state=SEED
    )

    baseline = Pipeline([
        ("prep", ColumnTransformer([
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ])),
        ("model", LogisticRegression(max_iter=2000)),
    ])
    boosting = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL),
        ], remainder="passthrough")),
        ("model", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=600, max_leaf_nodes=31, l2_regularization=1.0,
            categorical_features=list(range(len(CATEGORICAL))),
            early_stopping=True, validation_fraction=0.15, random_state=SEED,
        )),
    ])

    results, scores = {}, {}
    for name, model in [("logistic_regression", baseline), ("gradient_boosting", boosting)]:
        model.fit(X_train, y_train)
        s = model.predict_proba(X_test)[:, 1]
        scores[name] = s
        results[name] = {
            "roc_auc": round(roc_auc_score(y_test, s), 3),
            "pr_auc": round(average_precision_score(y_test, s), 3),
            "lift_top_decile": round(lift_top_decile(y_test, s), 2),
        }

    best = "gradient_boosting"
    s = scores[best]

    # --- Retention decision: profit of targeting the top-k customers by churn score
    value = X_test["monthly_fee"].values * MONTHS_SAVED
    order = np.argsort(-s)
    expected_gain = (s * SAVE_RATE * value - OFFER_COST)[order]
    realised_gain = (y_test * SAVE_RATE * value - OFFER_COST)[order]
    cum_expected = np.cumsum(expected_gain)
    cum_realised = np.cumsum(realised_gain)
    k_best = int(np.argmax(cum_expected)) + 1
    share = np.arange(1, len(s) + 1) / len(s)

    random_order = np.random.default_rng(SEED).permutation(len(s))
    cum_random = np.cumsum((y_test * SAVE_RATE * value - OFFER_COST)[random_order])

    results["decision"] = {
        "assumptions": {"offer_cost": OFFER_COST, "save_rate": SAVE_RATE, "months_saved": MONTHS_SAVED},
        "target_share_of_base": round(k_best / len(s), 3),
        "realised_profit_targeted": round(float(cum_realised[k_best - 1]), 0),
        "realised_profit_target_everyone": round(float(cum_realised[-1]), 0),
        "churners_reached_share": round(float(y_test[order[:k_best]].sum() / y_test.sum()), 3),
        "test_set_customers": int(len(s)),
    }

    # --- Explainability
    pi = permutation_importance(boosting, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=features).sort_values(ascending=True).tail(10)
    results["top_drivers"] = [f for f in imp.index[::-1][:5]]

    # --- Figures
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for name, label in [("logistic_regression", "Logistic regression"), ("gradient_boosting", "Gradient boosting")]:
        frac, mean_pred = calibration_curve(y_test, scores[name], n_bins=10, strategy="quantile")
        ax[0].plot(mean_pred, frac, marker="o", label=label)
    ax[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    ax[0].set(title="Calibration: predicted vs. observed churn", xlabel="Predicted probability", ylabel="Observed churn rate")
    ax[0].legend()
    ax[1].barh(imp.index, imp.values, color="#2D56C8")
    ax[1].set(title="What drives churn (permutation importance)", xlabel="Drop in ROC AUC when shuffled")
    plt.tight_layout()
    fig.savefig(FIG / "calibration_and_drivers.png", dpi=150)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(share * 100, cum_realised, label="Target by churn score", color="#2D56C8", lw=2)
    ax.plot(share * 100, cum_random, label="Target at random", color="#A86A10", lw=1.5)
    ax.axvline(k_best / len(s) * 100, ls="--", c="grey", lw=1)
    ax.axhline(0, c="black", lw=0.8)
    ax.set(title="Retention campaign profit by share of customers targeted",
           xlabel="Customers targeted (% of base, highest risk first)", ylabel="Profit on test set")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG / "campaign_profit.png", dpi=150)

    (REP / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
