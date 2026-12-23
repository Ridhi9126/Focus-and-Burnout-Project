"""Shared constants so training, serving and tests never disagree."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "burnout_synthetic_v2.csv"
ARTIFACT_DIR = ROOT / "ml" / "artifacts"
MODEL_PATH = ARTIFACT_DIR / "burnout_model.joblib"
METRICS_PATH = ARTIFACT_DIR / "metrics.json"

FEATURES = [
    "study_hours",      # hours studied per day
    "sleep_hours",      # hours slept per night
    "breaks",           # breaks taken per day
    "stress_level",     # self-reported 1-10
    "exercise_hours",   # physical activity per day
    "deadlines_week",   # assignment/exam deadlines in the next 7 days
]
TARGET = "burnout_label"
CLASSES = ["Low", "Medium", "High"]  # ordinal: Low < Medium < High

# Valid input ranges, used by BOTH the API validation and the data generator.
RANGES = {
    "study_hours": (0, 16),
    "sleep_hours": (0, 14),
    "breaks": (0, 15),
    "stress_level": (1, 10),
    "exercise_hours": (0, 6),
    "deadlines_week": (0, 12),
}
SEED = 42
