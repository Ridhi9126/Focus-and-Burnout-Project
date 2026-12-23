"""Model loading + prediction. Importable (used by the API) and runnable as a CLI.

CLI: python predict.py --study_hours 6 --sleep_hours 5 --breaks 2 --stress_level 7 \
                       --exercise_hours 0.5 --deadlines_week 4
"""
import argparse
import json
from functools import lru_cache
import joblib
import pandas as pd
from config import MODEL_PATH, FEATURES, RANGES


class InvalidInput(ValueError):
    pass


@lru_cache(maxsize=1)
def load_model(path=str(MODEL_PATH)):
    return joblib.load(path)


def validate(payload: dict) -> dict:
    clean = {}
    for f in FEATURES:
        if f not in payload:
            raise InvalidInput(f"missing field: {f}")
        try:
            v = float(payload[f])
        except (TypeError, ValueError):
            raise InvalidInput(f"{f} must be a number")
        lo, hi = RANGES[f]
        if not (lo <= v <= hi):          # also rejects NaN
            raise InvalidInput(f"{f} must be between {lo} and {hi}")
        clean[f] = v
    return clean


def predict(payload: dict) -> dict:
    bundle = load_model()
    row = pd.DataFrame([validate(payload)])[bundle["features"]]
    proba = bundle["pipeline"].predict_proba(row)[0]
    classes = bundle["classes"]
    best = int(proba.argmax())
    return {"prediction": classes[best], "probabilities": {c: round(float(p), 4) for c, p in zip(classes, proba)},
            "disclaimer": "Educational model trained on synthetic data. Not a medical or psychological assessment."}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for f in FEATURES:
        ap.add_argument(f"--{f}", required=True)
    print(json.dumps(predict(vars(ap.parse_args())), indent=2))
