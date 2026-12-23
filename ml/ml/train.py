"""Train + evaluate burnout classifiers with a leakage-safe protocol.

Protocol
  1. Stratified 80/20 split; the 20% TEST set is touched exactly once, at the end.
  2. All model selection uses 5-fold stratified CV on the 80% TRAIN part only.
  3. Scaling lives inside a Pipeline, so it is fit per-fold (no leakage).
  4. Baseline (majority class) is reported next to every model.
  5. Metrics: macro-F1 (primary), accuracy, ordinal MAE and quadratic-weighted kappa
     (classes are ordered Low<Medium<High, so predicting Low for High is worse
     than predicting Medium for High).
"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, cohen_kappa_score, ConfusionMatrixDisplay,
                             confusion_matrix, f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split, learning_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import DATA_PATH, FEATURES, TARGET, CLASSES, ARTIFACT_DIR, MODEL_PATH, METRICS_PATH, SEED

ORD = {c: i for i, c in enumerate(CLASSES)}


def load():
    df = pd.read_csv(DATA_PATH)
    n0 = len(df)
    df = df.drop_duplicates()
    assert df[FEATURES + [TARGET]].notna().all().all(), "missing values found"
    assert set(df[TARGET]) <= set(CLASSES), "unexpected label"
    print(f"Loaded {n0} rows, {len(df)} after dropping duplicates")
    return df[FEATURES], df[TARGET].map(ORD)


def candidates():
    s = lambda m: Pipeline([("scaler", StandardScaler()), ("model", m)])
    return {
        "Majority baseline": s(DummyClassifier(strategy="most_frequent")),
        "Logistic Regression": s(LogisticRegression(max_iter=2000)),
        "Decision Tree (depth 4)": s(DecisionTreeClassifier(max_depth=4, random_state=SEED)),
        "Random Forest": s(RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)),
        "Gradient Boosting": s(GradientBoostingClassifier(random_state=SEED)),
    }


def ordinal_mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def main():
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    X, y = load()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    print(f"Train {len(X_tr)} | Test {len(X_te)} (test untouched until the end)")

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scoring = {"macro_f1": "f1_macro", "accuracy": "accuracy"}
    cv_rows = {}
    for name, pipe in candidates().items():
        r = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=scoring)
        cv_rows[name] = {k: (float(r[f"test_{k}"].mean()), float(r[f"test_{k}"].std())) for k in scoring}
        print(f"{name:26s} macro-F1 {cv_rows[name]['macro_f1'][0]:.3f} ± {cv_rows[name]['macro_f1'][1]:.3f}"
              f" | acc {cv_rows[name]['accuracy'][0]:.3f} ± {cv_rows[name]['accuracy'][1]:.3f}")

    real = {k: v for k, v in cv_rows.items() if k != "Majority baseline"}
    best_name = max(real, key=lambda k: real[k]["macro_f1"][0])
    # Prefer the simpler, more interpretable model if it is within 1 std of the best.
    best_f1, best_sd = real[best_name]["macro_f1"]
    if best_name != "Logistic Regression" and real["Logistic Regression"]["macro_f1"][0] >= best_f1 - best_sd:
        best_name = "Logistic Regression"
    print("\nSelected model:", best_name)

    final = candidates()[best_name].fit(X_tr, y_tr)
    base = candidates()["Majority baseline"].fit(X_tr, y_tr)
    pred, bpred = final.predict(X_te), base.predict(X_te)

    # Bootstrap CI for test macro-F1 (shows how uncertain a single test number is).
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y_te)); yt = y_te.to_numpy()
    boots = [f1_score(yt[b], pred[b], average="macro") for b in (rng.choice(idx, len(idx)) for _ in range(1000))]
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]

    test = {
        "model": best_name,
        "macro_f1": float(f1_score(y_te, pred, average="macro")),
        "macro_f1_95ci": ci,
        "accuracy": float(accuracy_score(y_te, pred)),
        "ordinal_mae": ordinal_mae(y_te, pred),
        "quadratic_kappa": float(cohen_kappa_score(y_te, pred, weights="quadratic")),
        "baseline_macro_f1": float(f1_score(y_te, bpred, average="macro")),
        "baseline_accuracy": float(accuracy_score(y_te, bpred)),
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
    }
    print("\nTEST:", json.dumps(test, indent=2))
    print(classification_report(y_te, pred, target_names=CLASSES))

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_te, pred), display_labels=CLASSES).plot(ax=ax, colorbar=False)
    ax.set_title(f"{best_name} – test confusion matrix")
    fig.tight_layout(); fig.savefig(ARTIFACT_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

    # Permutation importance on held-out data (model-agnostic, fair across scales)
    pi = permutation_importance(final, X_te, y_te, scoring="f1_macro", n_repeats=20, random_state=SEED)
    imp = pd.Series(pi.importances_mean, index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.barh(imp.index, imp.values, xerr=pi.importances_std[[FEATURES.index(i) for i in imp.index]])
    ax.set_xlabel("Drop in macro-F1 when feature is shuffled"); ax.set_title("Permutation importance (test set)")
    fig.tight_layout(); fig.savefig(ARTIFACT_DIR / "feature_importance.png", dpi=150); plt.close(fig)

    # Learning curve: why the old 49-row dataset could not support any conclusion
    sizes, tr_s, va_s = learning_curve(candidates()[best_name], X_tr, y_tr, cv=cv, scoring="f1_macro",
                                       train_sizes=[0.02, 0.05, 0.1, 0.25, 0.5, 1.0], random_state=SEED)
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.errorbar(sizes, va_s.mean(1), va_s.std(1), marker="o", label="CV macro-F1")
    ax.set_xscale("log"); ax.set_xlabel("Training samples"); ax.set_ylabel("macro-F1"); ax.legend()
    ax.set_title("Learning curve (error bars = ±1 std across folds)")
    fig.tight_layout(); fig.savefig(ARTIFACT_DIR / "learning_curve.png", dpi=150); plt.close(fig)

    joblib.dump({"pipeline": final, "features": FEATURES, "classes": CLASSES}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps({"cv_5fold_on_train": cv_rows, "test": test,
                                        "permutation_importance": imp.round(4).to_dict()}, indent=2))
    print("Saved model + metrics to", ARTIFACT_DIR)


if __name__ == "__main__":
    main()
