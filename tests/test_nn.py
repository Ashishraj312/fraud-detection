import torch

from fraud import nn
from fraud.data import load, time_split
from tests.test_pipeline import data_dir, trained  # noqa: F401  (shared fixtures)


def test_unseen_categories_use_code_zero(data_dir):  # noqa: F811
    a, _, c = time_split(load(data_dir))
    c = c.copy()
    c["card1"] = 999999
    _, codes = nn.NetInputs().fit(a).transform(c)
    assert (codes[:, nn.EMBEDDED.index("card1")] == 0).all()


def test_network_trains_and_reports(trained, data_dir):  # noqa: F811
    out, _ = trained
    config = {"tiny": {"hidden": (32,), "dropout": 0.1, "lr": 3e-3, "weight_decay": 1e-4}}
    m = nn.main(data_dir, out / "models", out / "reports", epochs=8, configs=config)
    assert set(m["test"]) == {"xgboost", "pytorch_net", "average_of_both"}
    assert m["test"]["pytorch_net"]["roc_auc"] > 0.55
    state = torch.load(out / "models/nn.pt", weights_only=True)
    assert all(torch.isfinite(v).all() for v in state.values())
