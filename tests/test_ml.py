import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ml"))
import pytest
from fastapi.testclient import TestClient
from config import FEATURES, DATA_PATH, TARGET, METRICS_PATH
from predict import predict, validate, InvalidInput
from api import app
import pandas as pd

GOOD = dict(study_hours=6, sleep_hours=7, breaks=3, stress_level=5, exercise_hours=0.5, deadlines_week=2)


def test_probabilities_sum_to_one():
    p = predict(GOOD)["probabilities"]
    assert abs(sum(p.values()) - 1) < 1e-3


def test_direction_of_effect_is_sensible():
    low = predict(dict(study_hours=2, sleep_hours=9, breaks=5, stress_level=2, exercise_hours=2, deadlines_week=0))
    high = predict(dict(study_hours=11, sleep_hours=4, breaks=1, stress_level=9, exercise_hours=0, deadlines_week=8))
    assert low["prediction"] == "Low" and high["prediction"] == "High"


@pytest.mark.parametrize("bad", [{"stress_level": 11}, {"sleep_hours": -1}, {"study_hours": "abc"},
                                 {"breaks": float("nan")}, {"deadlines_week": None}])
def test_validation_rejects(bad):
    with pytest.raises(InvalidInput):
        validate({**GOOD, **bad})


def test_missing_field():
    with pytest.raises(InvalidInput):
        validate({k: v for k, v in GOOD.items() if k != "breaks"})


def test_dataset_has_no_duplicates_or_nulls():
    d = pd.read_csv(DATA_PATH)
    assert not d.duplicated().any() and not d.isna().any().any()


def test_model_beats_baseline():
    m = json.loads(METRICS_PATH.read_text())["test"]
    assert m["macro_f1"] > m["baseline_macro_f1"] + 0.3


def test_api():
    c = TestClient(app)
    assert c.get("/health").status_code == 200
    assert c.post("/predict", json=GOOD).json()["prediction"] in ("Low", "Medium", "High")
    assert c.post("/predict", json={**GOOD, "stress_level": 99}).status_code == 422
