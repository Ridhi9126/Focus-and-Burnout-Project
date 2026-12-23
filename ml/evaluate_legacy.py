"""Re-evaluate the ORIGINAL 49-row hand-made dataset to show why it can't support claims."""
import json
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from config import ROOT

df = pd.read_json(ROOT / "data" / "legacy_dataset_v1.json")
print("rows:", len(df), "| unique:", len(df.drop_duplicates()))
X, y = df[["study_hours", "sleep_hours", "breaks", "stress_level"]], df["burnout_label"]
pipe = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(max_iter=1000))])
s = cross_val_score(pipe, X, y, scoring="accuracy",
                    cv=RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0))
print(f"accuracy over 100 CV splits: mean {s.mean():.2f}, std {s.std():.2f}, min {s.min():.2f}, max {s.max():.2f}")
out = {"rows": len(df), "mean": round(s.mean(), 3), "std": round(s.std(), 3), "min": round(s.min(), 3), "max": round(s.max(), 3)}
(ROOT / "ml" / "artifacts" / "legacy_dataset_variance.json").write_text(json.dumps(out, indent=2))
