"""Score one transaction:  uvicorn fraud.api:app

The demo page is at / and the API docs are at /docs.
"""
import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from .data import CATEGORICAL, HIGH_CARDINALITY, NUMERIC, TIME

app = FastAPI(title="Fraud detection API")

_required = {
    "TransactionAmt": (float, Field(gt=0, allow_inf_nan=False)),
    TIME: (float, Field(ge=0, allow_inf_nan=False)),
}
_optional = {c: (float | None, None) for c in NUMERIC if c not in _required}
_optional |= {c: (str | None, None) for c in CATEGORICAL}
_optional |= {c: (float | str | None, None) for c in HIGH_CARDINALITY}
# Unknown fields are rejected so a misspelt name fails loudly.
Transaction = create_model(
    "Transaction", __config__=ConfigDict(extra="forbid"), **_required, **_optional
)


class Reason(BaseModel):
    feature: str
    impact: float


class Result(BaseModel):
    risk_score: float
    flagged: bool
    threshold: float
    reasons: list[Reason]


@lru_cache
def bundle():
    return joblib.load(model_path())


def model_path():
    return Path(os.getenv("MODEL_PATH", "models/model.joblib"))


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).parent / "static" / "demo.html")


@app.get("/samples", include_in_schema=False)
def samples():
    path = model_path().with_name("samples.json")
    return json.loads(path.read_text()) if path.exists() else []


@app.get("/health")
def health():
    return {"status": "ok", "model": bundle()["name"]}


@app.post("/score", response_model=Result)
def score(tx: Transaction):
    b = bundle()
    X = b["pre"].transform(b["builder"].transform(pd.DataFrame([tx.model_dump()])))
    model = b["model"]
    risk = float(model.predict_proba(X)[0, 1])
    impact = model.get_booster().predict(
        xgb.DMatrix(X), pred_contribs=True, iteration_range=(0, model.best_iteration + 1)
    )[0, :-1]
    top = [i for i in np.argsort(-impact)[:5] if impact[i] > 0]
    return Result(
        risk_score=risk,
        flagged=risk > b["threshold"],
        threshold=b["threshold"],
        reasons=[Reason(feature=b["names"][i], impact=float(impact[i])) for i in top],
    )
