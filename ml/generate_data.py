"""Generate a SYNTHETIC student-burnout dataset.

IMPORTANT (read before quoting any result):
  No public, validated student-burnout label was used. Labels come from a
  latent-variable assumption written below. Model scores therefore measure
  "can a model recover an assumed relationship under noise", NOT real-world
  burnout detection validity. Swap in real survey data (see README) to make
  validity claims.

Generative story (all weights are assumptions, documented here on purpose):
  1. Draw lifestyle variables with realistic ranges and correlations
     (more study -> more stress, less sleep, fewer breaks).
  2. latent_burnout = weighted sum of standardised features + Gaussian noise
     (noise stands in for everything we do not measure: personality, health...).
  3. Cut the latent score at its 33rd/66th percentiles -> Low/Medium/High.
  4. Flip a small fraction of labels (label noise ~ subjective self-reports).
"""
import numpy as np
import pandas as pd
from config import DATA_PATH, FEATURES, TARGET, CLASSES, RANGES, SEED

N = 3000
LABEL_NOISE = 0.08       # fraction of labels randomly moved to a neighbouring class
LATENT_NOISE_SD = 0.9    # unobserved factors
WEIGHTS = {              # sign = direction of effect on burnout; size = assumed strength
    "study_hours": 0.45, "sleep_hours": -0.55, "breaks": -0.25,
    "stress_level": 0.65, "exercise_hours": -0.20, "deadlines_week": 0.35,
}


def clip(name, x):
    lo, hi = RANGES[name]
    return np.clip(x, lo, hi)


def generate(n=N, seed=SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    study = clip("study_hours", rng.normal(6, 2.2, n))
    sleep = clip("sleep_hours", rng.normal(7 - 0.25 * (study - 6), 1.2))
    breaks = clip("breaks", np.round(rng.normal(3.5 - 0.25 * (study - 6), 1.5)))
    deadlines = clip("deadlines_week", np.round(rng.gamma(2.0, 1.5, n)))
    stress = clip("stress_level", np.round(
        4.5 + 0.35 * (study - 6) + 0.25 * deadlines - 0.2 * (sleep - 7) + rng.normal(0, 1.4, n)))
    exercise = clip("exercise_hours", rng.gamma(1.5, 0.45, n))

    df = pd.DataFrame({
        "study_hours": study.round(1), "sleep_hours": sleep.round(1), "breaks": breaks.astype(int),
        "stress_level": stress.astype(int), "exercise_hours": exercise.round(1),
        "deadlines_week": deadlines.astype(int)})

    z = (df[FEATURES] - df[FEATURES].mean()) / df[FEATURES].std()
    latent = sum(WEIGHTS[f] * z[f] for f in FEATURES) + rng.normal(0, LATENT_NOISE_SD, n)
    q1, q2 = np.quantile(latent, [1 / 3, 2 / 3])
    cls = np.where(latent < q1, 0, np.where(latent < q2, 1, 2))

    flip = rng.random(n) < LABEL_NOISE            # label noise: move to adjacent class
    step = rng.choice([-1, 1], n)
    cls = np.where(flip, np.clip(cls + step, 0, 2), cls)
    df[TARGET] = [CLASSES[i] for i in cls]
    return df.drop_duplicates().reset_index(drop=True)


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    d = generate()
    d.to_csv(DATA_PATH, index=False)
    print(f"Wrote {len(d)} rows -> {DATA_PATH}\n{d[TARGET].value_counts()}")
