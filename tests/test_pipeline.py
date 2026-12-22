"""Checks the code on made-up data. These scores say nothing about real performance."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud import api, samples, train
from fraud.data import CATEGORICAL, NUMERIC, TARGET, TIME, load, time_split
from fraud.evaluate import report, threshold_at_fpr
from fraud.features import FeatureBuilder


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d, rng, n = tmp_path_factory.mktemp("data"), np.random.default_rng(0), 6000
    df = pd.DataFrame({"TransactionID": np.arange(n), TIME: rng.integers(86400, 9_000_000, n)})
    for c in NUMERIC:
        df[c] = np.where(rng.random(n) < 0.3, np.nan, rng.exponential(5, n))
    df["TransactionAmt"] = rng.lognormal(4, 1, n).round(2)
    for c in CATEGORICAL:
        df[c] = rng.choice(["a", "b", None], n)
    for c in ["card1", "card2", "card3", "card5", "addr1", "addr2"]:
        df[c] = rng.integers(100, 200, n)
    df.loc[::7, "card2"] = np.nan
    df["P_emaildomain"] = rng.choice(["gmail.com", "yahoo.com", None], n)
    df["R_emaildomain"] = rng.choice(["gmail.com", None], n)
    p = 1 / (1 + np.exp(4.5 - 0.25 * df["C1"].fillna(0)))
    df[TARGET] = (rng.random(n) < p).astype(int)
    df.drop(columns="DeviceType").to_csv(d / "train_transaction.csv", index=False)
    ident = df.loc[::2, ["TransactionID", "DeviceType"]].assign(DeviceInfo="iOS Device")
    ident.to_csv(d / "train_identity.csv", index=False)
    return d


@pytest.fixture(scope="session")
def trained(data_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    metrics = train.main(data_dir, out / "models", out / "reports", rounds=60)
    return out, metrics


def test_split_keeps_time_order(data_dir):
    df = load(data_dir)
    a, b, c = time_split(df)
    assert a[TIME].max() < b[TIME].min() and b[TIME].max() < c[TIME].min()
    assert len(a) + len(b) + len(c) == len(df)


def test_frequencies_come_from_training_only(data_dir):
    a, _, c = time_split(load(data_dir))
    c = c.copy()
    c["card1"] = 999999
    assert (FeatureBuilder().fit(a).transform(c)["card1_freq"] == 0).all()


def test_threshold_respects_fpr_with_ties():
    y = np.r_[np.zeros(1000), np.ones(50)]
    score = np.r_[np.repeat(np.linspace(0, 1, 100), 10), np.ones(50)]
    result = report(y, score, threshold_at_fpr(y, score, 0.015), np.ones(1050))
    assert result["false_positive_rate"] <= 0.015
    assert result["recall"] == 1


def test_training_writes_outputs_and_learns(trained):
    out, metrics = trained
    for f in ["models/model.joblib", "reports/metrics.json",
              "reports/pr_curve.png", "reports/shap_summary.png"]:
        assert (out / f).stat().st_size > 0
    best = metrics["test"][metrics["chosen_model"]]
    assert best["pr_auc"] > 1.5 * metrics["data"]["test"]["fraud_rate"]


def test_api_matches_batch_scoring(trained, data_dir, monkeypatch):
    out, _ = trained
    monkeypatch.setenv("MODEL_PATH", str(out / "models/model.joblib"))
    api.bundle.cache_clear()
    client, b = TestClient(api.app), api.bundle()
    assert client.get("/health").status_code == 200
    rows = time_split(load(data_dir))[2].head(20)
    batch = b["model"].predict_proba(b["pre"].transform(b["builder"].transform(rows)))[:, 1]
    rows = rows.drop(columns=["TransactionID", TARGET]).astype(object)
    rows = rows.where(rows.notna(), None)
    for payload, expected in zip(rows.to_dict("records"), batch):
        r = client.post("/score", json=payload)
        assert r.status_code == 200, r.text
        assert r.json()["risk_score"] == pytest.approx(float(expected), abs=1e-5)


def test_api_accepts_minimal_and_rejects_bad_input(trained, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(trained[0] / "models/model.joblib"))
    api.bundle.cache_clear()
    client = TestClient(api.app)
    ok = {"TransactionAmt": 50, TIME: 90000}
    assert client.post("/score", json=ok).status_code == 200
    assert client.post("/score", json={**ok, "TransactionAmt": -5}).status_code == 422
    assert client.post("/score", json={**ok, "typo": 1}).status_code == 422
    assert client.post("/score", json={"TransactionAmt": 50}).status_code == 422


def test_demo_page_and_samples(trained, data_dir, monkeypatch):
    out, _ = trained
    monkeypatch.setenv("MODEL_PATH", str(out / "models/model.joblib"))
    api.bundle.cache_clear()
    client = TestClient(api.app)
    assert client.get("/samples").json() == []
    samples.main(data_dir, out / "models")
    picked = client.get("/samples").json()
    assert picked
    for s in picked:
        assert client.post("/score", json=s["payment"]).status_code == 200
    assert "Fraud" in client.get("/").text
