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
- **Models.** Logistic regression as the baseline, against XGBoost with and without class weighting, and a PyTorch neural network.
- **Metrics.** PR-AUC, plus fraud recall at a cutoff set for a 1% false-positive rate on validation data. Accuracy is not reported because approving everything would already score very high.
- **No leakage.** Frequencies, medians and scaling are learned from training rows only. Model choice and cutoffs use validation data only.
- **Explanations.** SHAP values, overall and for each API response.

## Would a neural network do better?

`fraud/nn.py` trains a PyTorch network with learned embeddings for cards, addresses, devices and email domains.
Three configurations were compared on validation data and the best one was scored on the same test data.

| Model | Validation PR-AUC | Test PR-AUC | Fraud caught | Precision | False-positive rate |
|---|---|---|---|---|---|
| XGBoost | 0.596 | **0.518** | 47.5% | 53.8% | 1.47% |
| PyTorch network | 0.561 | 0.445 | 43.4% | 49.1% | 1.62% |
| Average of both | **0.611** | 0.514 | **49.4%** | **54.7%** | 1.47% |

- XGBoost beat the network, and the network lost more accuracy on newer data. One likely cause is that it learned specific card IDs that matter less later; this has not been tested.
- Averaging both caught slightly more fraud at the same false-positive rate, but test PR-AUC did not improve. That is not enough to justify running two models, so the API uses XGBoost alone.
- The best network was still improving slightly at the 30-epoch limit, so longer training might narrow the gap.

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
.venv/bin/python -m fraud.nn
.venv/bin/python -m fraud.samples
.venv/bin/uvicorn fraud.api:app
```

Then open http://127.0.0.1:8000 for the demo page, or http://127.0.0.1:8000/docs for the API.
