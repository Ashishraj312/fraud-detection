"""Pick real test payments for the demo page:  python -m fraud.samples

They are written to models/, which git ignores, because the Kaggle data may not be shared.
"""
import json
from pathlib import Path

import joblib
import pandas as pd

from .data import RAW_FEATURES, TARGET, load, time_split

# Chosen to show every outcome, mistakes included. This is not the real-life mix.
PICKS = {(1, True): 3, (0, False): 3, (1, False): 1, (0, True): 1}  # (is fraud, flagged): how many


def main(data_dir="data", model_dir="models", seed=7):
    model_dir = Path(model_dir)
    b = joblib.load(model_dir / "model.joblib")
    test = time_split(load(data_dir))[2]
    scores = b["model"].predict_proba(b["pre"].transform(b["builder"].transform(test)))[:, 1]
    flagged = scores > b["threshold"]
    parts = []
    for (fraud, flag), n in PICKS.items():
        group = test[(test[TARGET] == fraud) & (flagged == flag)]
        # Prefer rows with the details a person can read.
        readable = group.dropna(subset=["card4", "card6", "P_emaildomain"])
        group = readable if len(readable) >= n else group
        parts.append(group.sample(min(n, len(group)), random_state=seed))
    rows = pd.concat(parts).sample(frac=1, random_state=seed)
    samples = [
        {"actual_fraud": bool(row[TARGET]),
         "payment": json.loads(row[RAW_FEATURES].dropna().to_json())}
        for _, row in rows.iterrows()
    ]
    (model_dir / "samples.json").write_text(json.dumps(samples, indent=2))
    print(f"Saved {len(samples)} payments")
    return samples


if __name__ == "__main__":
    main()
