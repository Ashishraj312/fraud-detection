"""PyTorch neural network on the same data split as XGBoost:  python -m fraud.nn

Run `python -m fraud.train` first: the comparison uses its saved XGBoost model.
"""
import argparse
import copy
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from .data import CATEGORICAL, HIGH_CARDINALITY, TARGET, load, time_split
from .evaluate import report, threshold_at_fpr
from .features import NUMERIC_OUT, FeatureBuilder, as_key
from .train import MAX_FPR, SEED

EMBEDDED = CATEGORICAL + HIGH_CARDINALITY

# Tried on validation data only; the best one is then scored on test data.
CONFIGS = {
    "small": {"hidden": (128, 64), "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4},
    "wide": {"hidden": (512, 256), "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-3},
    "wide_regularised": {"hidden": (512, 256), "dropout": 0.5, "lr": 5e-4, "weight_decay": 1e-2},
}


class NetInputs:
    """Turn a transaction table into two tensors: numbers and category codes."""

    def __init__(self, min_count=20):
        self.min_count = min_count

    def fit(self, X):
        self.builder = FeatureBuilder().fit(X)
        # Networks need filled gaps and similar scales. Amounts and counts are very
        # skewed, so each column is mapped to a bell curve by rank.
        self.numeric = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            QuantileTransformer(output_distribution="normal", subsample=100_000, random_state=SEED),
        ).fit(self.builder.transform(X)[NUMERIC_OUT])
        # Code 0 is kept for rare values and values never seen in training.
        self.codes = {}
        for c in EMBEDDED:
            counts = as_key(X[c]).value_counts()
            kept = counts.index[counts >= self.min_count]
            self.codes[c] = {v: i for i, v in enumerate(kept, start=1)}
        return self

    @property
    def sizes(self):
        return [len(self.codes[c]) + 1 for c in EMBEDDED]

    def transform(self, X):
        numbers = self.numeric.transform(self.builder.transform(X)[NUMERIC_OUT])
        codes = np.column_stack(
            [as_key(X[c]).map(self.codes[c]).fillna(0).to_numpy("int64") for c in EMBEDDED]
        )
        return torch.tensor(numbers, dtype=torch.float32), torch.tensor(codes)


class FraudNet(nn.Module):
    def __init__(self, n_numeric, sizes, hidden, dropout):
        super().__init__()
        # An embedding learns a short list of numbers describing each category.
        self.embeddings = nn.ModuleList(nn.Embedding(s, min(16, (s + 1) // 2)) for s in sizes)
        width = n_numeric + sum(e.embedding_dim for e in self.embeddings)
        layers = []
        for h in hidden:
            layers += [nn.Linear(width, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        self.layers = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, numbers, codes):
        embedded = [e(codes[:, i]) for i, e in enumerate(self.embeddings)]
        return self.layers(torch.cat([numbers, *embedded], dim=1)).squeeze(1)


@torch.no_grad()
def predict(model, inputs, batch=16384):
    model.eval()
    parts = zip(*(t.split(batch) for t in inputs))
    return torch.cat([torch.sigmoid(model(n, c)) for n, c in parts]).numpy()


def fit(inputs, y, val_inputs, y_val, sizes, config, epochs=30, patience=4, batch=2048):
    """Train until validation PR-AUC stops improving, then keep the best epoch."""
    torch.manual_seed(SEED)
    numbers, codes = inputs
    target = torch.tensor(y, dtype=torch.float32)
    model = FraudNet(numbers.shape[1], sizes, config["hidden"], config["dropout"])
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for rows in torch.randperm(len(target)).split(batch):
            if len(rows) < 2:  # batch norm needs at least two rows
                continue
            optimiser.zero_grad()
            loss = loss_fn(model(numbers[rows], codes[rows]), target[rows])
            loss.backward()
            optimiser.step()
            total += loss.item() * len(rows)
        score = float(average_precision_score(y_val, predict(model, val_inputs)))
        print(f"  epoch {epoch:2d}  loss {total / len(target):.4f}  val PR-AUC {score:.4f}", flush=True)
        if score > best:
            best, best_state, best_epoch = score, copy.deepcopy(model.state_dict()), epoch
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, best, best_epoch


def main(data_dir="data", model_dir="models", report_dir="reports", epochs=30, configs=None):
    configs = configs or CONFIGS
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    train, val, test = time_split(load(data_dir))
    y = {k: d[TARGET].to_numpy() for k, d in [("train", train), ("val", val), ("test", test)]}
    prep = NetInputs().fit(train)
    val_inputs, train_inputs = prep.transform(val), prep.transform(train)

    runs = {}
    for name, config in configs.items():
        print("Training", name, flush=True)
        runs[name] = fit(train_inputs, y["train"], val_inputs, y["val"], prep.sizes, config, epochs)
    chosen = max(runs, key=lambda n: runs[n][1])
    model = runs[chosen][0]

    saved = joblib.load(model_dir / "model.joblib")

    def scores(frame, inputs):
        trees = saved["model"].predict_proba(
            saved["pre"].transform(saved["builder"].transform(frame))
        )[:, 1]
        net = predict(model, inputs)
        return {"xgboost": trees, "pytorch_net": net, "average_of_both": (trees + net) / 2}

    val_scores, test_scores = scores(val, val_inputs), scores(test, prep.transform(test))
    metrics = {
        "chosen_config": chosen,
        "configs": {
            n: {**configs[n], "validation_pr_auc": s, "best_epoch": e} for n, (_, s, e) in runs.items()
        },
        "parameters": sum(p.numel() for p in model.parameters()),
        "validation_pr_auc": {
            n: float(average_precision_score(y["val"], s)) for n, s in val_scores.items()
        },
        "test": {
            n: report(y["test"], s, threshold_at_fpr(y["val"], val_scores[n], MAX_FPR),
                      test["TransactionAmt"])
            for n, s in test_scores.items()
        },
    }
    (report_dir / "nn_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save(model.state_dict(), model_dir / "nn.pt")
    joblib.dump({"prep": prep, "config": configs[chosen]}, model_dir / "nn_prep.joblib")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--epochs", type=int, default=30)
    main(**vars(p.parse_args()))
