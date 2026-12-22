"""Train, compare and explain the models:  python -m fraud.train"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline

from .data import TARGET, load, time_split
from .evaluate import report, threshold_at_fpr
from .features import FeatureBuilder, linear_preprocessor, tree_preprocessor

MAX_FPR = 0.01
SEED = 42


def fit_xgb(X, y, X_val, y_val, pos_weight, rounds):
    model = xgb.XGBClassifier(
        n_estimators=rounds, learning_rate=0.05, max_depth=8, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.6, tree_method="hist", eval_metric="aucpr",
        early_stopping_rounds=75, scale_pos_weight=pos_weight, random_state=SEED,
    )
    return model.fit(X, y, eval_set=[(X_val, y_val)], verbose=False)


def main(data_dir="data", model_dir="models", report_dir="reports", rounds=2000):
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    train, val, test = time_split(load(data_dir))
    parts = {"train": train, "val": val, "test": test}
    y = {k: d[TARGET].to_numpy() for k, d in parts.items()}
    builder = FeatureBuilder().fit(train)
    F = {k: builder.transform(d) for k, d in parts.items()}
    data_summary = {
        k: {"rows": len(d), "fraud_rate": float(y[k].mean())} for k, d in parts.items()
    }
    print(json.dumps(data_summary, indent=2))

    print("Training logistic regression")
    linear = make_pipeline(
        linear_preprocessor(), LogisticRegression(class_weight="balanced", max_iter=1000)
    ).fit(F["train"], y["train"])

    tree_pre = tree_preprocessor().fit(F["train"])
    T = {k: tree_pre.transform(f) for k, f in F.items()}
    ratio = float((y["train"] == 0).sum() / y["train"].sum())
    trees = {}
    for name, weight in {"xgboost": 1.0, "xgboost_weighted": ratio}.items():
        print("Training", name)
        trees[name] = fit_xgb(T["train"], y["train"], T["val"], y["val"], weight, rounds)

    def scores(part):
        out = {"logistic_regression": linear.predict_proba(F[part])[:, 1]}
        out.update({n: m.predict_proba(T[part])[:, 1] for n, m in trees.items()})
        return out

    # Every choice below uses validation data. Test data is only used to report.
    val_scores, test_scores = scores("val"), scores("test")
    val_pr = {n: float(average_precision_score(y["val"], s)) for n, s in val_scores.items()}
    chosen = max(trees, key=val_pr.get)
    thresholds = {n: threshold_at_fpr(y["val"], s, MAX_FPR) for n, s in val_scores.items()}
    metrics = {
        "data": data_summary,
        "target_fpr": MAX_FPR,
        "validation_pr_auc": val_pr,
        "chosen_model": chosen,
        "trees_used": int(trees[chosen].best_iteration) + 1,
        "test": {
            n: report(y["test"], s, thresholds[n], test["TransactionAmt"])
            for n, s in test_scores.items()
        },
    }
    (report_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))

    plt.figure(figsize=(6, 4.5))
    for n, s in test_scores.items():
        precision, recall, _ = precision_recall_curve(y["test"], s)
        plt.plot(recall, precision, label=f"{n} ({metrics['test'][n]['pr_auc']:.3f})")
    plt.axhline(y["test"].mean(), ls="--", c="grey", label="random guess")
    plt.xlabel("Recall"), plt.ylabel("Precision"), plt.legend(title="PR-AUC")
    plt.title("Precision-recall on the newest transactions")
    plt.tight_layout(), plt.savefig(report_dir / "pr_curve.png", dpi=150), plt.close()

    # XGBoost computes exact tree SHAP values itself; shap draws them.
    names = list(tree_pre.get_feature_names_out())
    sample = test.reset_index(drop=True).sample(min(5000, len(test)), random_state=SEED).index
    Xs, best = T["test"][sample], trees[chosen]
    contrib = best.get_booster().predict(
        xgb.DMatrix(Xs), pred_contribs=True, iteration_range=(0, best.best_iteration + 1)
    )
    shap.summary_plot(contrib[:, :-1], Xs, feature_names=names, max_display=15, show=False)
    plt.tight_layout(), plt.savefig(report_dir / "shap_summary.png", dpi=150), plt.close()

    joblib.dump(
        {"builder": builder, "pre": tree_pre, "model": best, "names": names,
         "threshold": thresholds[chosen], "name": chosen},
        model_dir / "model.joblib",
    )
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--model-dir", default="models")
    p.add_argument("--report-dir", default="reports")
    p.add_argument("--rounds", type=int, default=2000)
    main(**vars(p.parse_args()))
