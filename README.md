# Fraud detection on IEEE-CIS transactions

Flags fraudulent online payments, explains each decision, and serves scores over an API.

## Results

590,540 transactions, 3.5% fraud. Tested on the newest 88,581, which were not used for training, tuning or cutoffs.

| Model | PR-AUC | ROC-AUC | Fraud caught | Precision | False-positive rate |
|---|---|---|---|---|---|
| Logistic regression | 0.215 | 0.821 | 16.7% | 34.5% | 1.15% |
| **XGBoost (chosen)** | **0.518** | **0.905** | **47.5%** | **53.8%** | **1.47%** |
| XGBoost, class-weighted | 0.494 | 0.891 | 45.3% | 56.6% | 1.25% |

- Random guessing would score a PR-AUC of about 0.035.
- XGBoost caught 41% of fraud by value, less than its 47.5% by count, so it misses some larger frauds.
- Class weighting did not help. The unweighted model won on validation data and was chosen there.
- Cutoffs were set for a 1% false-positive rate on validation data but gave 1.47% on newer data. PR-AUC also fell from 0.596 to 0.518. Performance slips over time, so a live system would need monitoring, new cutoffs and retraining.

![Precision-recall curves](reports/pr_curve.png)
![SHAP summary](reports/shap_summary.png)

## Approach

- **Split by time.** Oldest 70% trains, next 15% tunes, newest 15% tests. A random split would leak the future.
- **Models.** Logistic regression as the baseline, against XGBoost with and without class weighting.
- **Metrics.** PR-AUC, plus fraud recall at a cutoff set for a 1% false-positive rate on validation data. Accuracy is not reported because approving everything would already score very high.
- **No leakage.** Frequencies, medians and scaling are learned from training rows only. Model choice and cutoffs use validation data only.
- **Explanations.** SHAP values, overall and for each API response.

## Limits

- The 339 anonymous `V` columns are left out, trading some accuracy for lower memory use and clearer explanations.
- `risk_score` ranks transactions; it has not been calibrated as a probability.
- Some card, count and time-gap columns are only partly documented by the data provider.

## Run it

Download `train_transaction.csv` and `train_identity.csv` from the
[IEEE-CIS competition](https://www.kaggle.com/competitions/ieee-fraud-detection/data) into `data/`.
On a Mac, XGBoost also needs `brew install libomp`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest
.venv/bin/python -m fraud.train
.venv/bin/uvicorn fraud.api:app
```

Then open http://127.0.0.1:8000/docs to try the API.
