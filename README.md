# Churn prediction: from a score to a retention decision

**Question:** *Which customers are about to leave, and how many of them is it worth trying to keep?*

A churn model is only useful if it changes who gets a retention offer. This project goes all the way from
a churn score to that decision, on a **synthetic** subscription business (40,000 customers, 18.8% churn in the next 60 days).
Everything runs in a couple of minutes on a laptop.

## Results (held-out test set, 10,000 customers)

| Model | ROC AUC | PR AUC | Lift in top 10% |
|---|---|---|---|
| Logistic regression (baseline) | 0.759 | 0.449 | 2.79× |
| Gradient boosting | **0.781** | **0.481** | **3.00×** |

**Decision.** With an illustrative offer (cost 15 per customer, keeps 30% of would-be churners for 6 more months),
the profit-maximising policy targets the **riskiest 33% of customers**. That reaches **66% of all churners**, and the campaign earns
about **8× more** than sending the offer to everyone (57.9k vs. 6.9k on the test set).

![Campaign profit](figures/campaign_profit.png)

Both models are well calibrated, so the scores can be read as probabilities. The main drivers are falling usage,
month-to-month contracts, support contacts, short tenure and payment failures, which matches how the data was generated.

![Calibration and drivers](figures/calibration_and_drivers.png)

## What's inside

| Path | What it does |
|---|---|
| `src/simulate.py` | Generates the customer base with a known churn mechanism, including non-linear effects (sharp usage drops, early-life churn). |
| `src/train.py` | Feature engineering, baseline vs. gradient boosting, calibration, lift, profit curve, permutation importance. |
| `reports/metrics.json` | All numbers quoted above. |
| `figures/` | The charts in this README. |

## Choices worth noting

- **A baseline first.** Gradient boosting has to beat a well-built logistic regression to earn its complexity. Here it does, modestly, because the data contains non-linear effects.
- **Calibration over accuracy.** Accuracy is meaningless at 19% churn. The decision uses probabilities, so they have to be honest.
- **Profit, not a 0.5 threshold.** How many customers to target depends on the offer's cost and success rate. Change three constants at the top of `train.py` and the policy updates.
- **Explainability for the business.** Permutation importance shows what the model relies on, which is what a retention team asks first.

In production I use the same workflow with XGBoost, SHAP and Bayesian hyperparameter tuning. Here I use scikit-learn so it runs anywhere with no extra dependencies.

## How to run

```bash
pip install -r requirements.txt
python src/simulate.py
python src/train.py
```

*All data is synthetic. No company data is used.*

**Author:** Mariusz Mikołajewski · [LinkedIn](https://www.linkedin.com/in/mariusz-miko%C5%82ajewski-5416b971) · [Portfolio](https://mariuszmikolajewski.github.io/portfolio/)
