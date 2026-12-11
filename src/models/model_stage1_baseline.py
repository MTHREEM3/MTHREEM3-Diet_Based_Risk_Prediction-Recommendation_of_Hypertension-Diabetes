"""
Stage 1 — Baseline ML pipeline (honest, reproducible)
=====================================================
Trains Logistic Regression and XGBoost for diabetes and hypertension on the
*real* NHANES participants only, using a shared 64/16/20 train/val/test split.

Why this version is different from the original
-----------------------------------------------
* Trains on ``data/processed/nhanes_merged_dataset.csv`` (real participants).
  The previously shipped XGBoost artefacts had been fitted on every real row,
  so their "test" AUC (0.96 / 0.93) was resubstitution, not generalisation.
* Uses a real held-out validation split for model selection and F-beta
  threshold tuning; the test split is touched once, at the end.
* Saves a JSON split manifest so Stage 3 rebuilds exactly the same folds.
* Saves the tuned thresholds (``threshold_<task>.pkl``) for the API.
* Paths are derived from the project root, so the script runs from any CWD.

Run:
    python src/models/model_stage1_baseline.py
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss, confusion_matrix, fbeta_score, f1_score,
    precision_score, recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ══════════════════════════════════════════════════════════════════════════════
#  PATHS & CONFIG
# ══════════════════════════════════════════════════════════════════════════════
ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "processed" / "nhanes_merged_dataset.csv"
OUT_DIR = ROOT / "outputs"
PLOT_DIR = OUT_DIR / "plots"
MODEL_DIR = OUT_DIR / "models"
for _d in (PLOT_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
TEST_SIZE = 0.20       # 20% final hold-out
VAL_SIZE = 0.20        # 20% of the remaining 80% → 16% overall
N_JOBS = -1

TASKS = {"Diabetes": "diabetes_label", "Hypertension": "hypertension_label"}
BETA = {"Diabetes": 2.0, "Hypertension": 1.5}

# Real, non-leaky predictors.  hba1c_pct, systolic_avg and diastolic_avg define
# the labels and must never be model inputs.
FEATURE_COLS = [
    "age", "gender", "race_ethnicity", "education", "poverty_ratio",
    "bmi", "waist_cm", "weight_kg", "height_cm",
    "calories_avg", "protein_g_avg", "carbs_g_avg", "sugar_g_avg",
    "fiber_g_avg", "total_fat_g_avg", "sat_fat_g_avg", "cholesterol_mg_avg",
    "sodium_mg_avg", "potassium_mg_avg", "calcium_mg_avg", "magnesium_mg_avg",
    "iron_mg_avg", "zinc_mg_avg", "vit_c_mg_avg", "vit_b6_mg_avg",
    "vit_b12_mcg_avg", "vit_d_mcg_avg", "caffeine_mg_avg", "alcohol_g_avg",
    "carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio",
]

# A deliberately small, sensible grid.  Selection is by validation AUC.
XGB_GRID = [
    dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.85,
         colsample_bytree=0.85, min_child_weight=1, reg_lambda=1.0, gamma=0.0),
    dict(n_estimators=600, max_depth=3, learning_rate=0.04, subsample=0.85,
         colsample_bytree=0.80, min_child_weight=2, reg_lambda=1.0, gamma=0.0),
    dict(n_estimators=500, max_depth=5, learning_rate=0.04, subsample=0.80,
         colsample_bytree=0.80, min_child_weight=1, reg_lambda=2.0, gamma=0.1),
    dict(n_estimators=800, max_depth=3, learning_rate=0.03, subsample=0.90,
         colsample_bytree=0.70, min_child_weight=2, reg_lambda=2.0, gamma=0.0),
    dict(n_estimators=350, max_depth=6, learning_rate=0.03, subsample=0.80,
         colsample_bytree=0.70, min_child_weight=3, reg_lambda=3.0, gamma=0.2),
]

print("=" * 66)
print("  Stage 1 — Baseline models (real NHANES participants only)")
print("=" * 66)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def hard_label(series):
    return (series.fillna(-1) >= 0.5).astype(int)


def tune_threshold(y_true, y_prob, beta):
    grid = np.linspace(0.02, 0.98, 193)
    scores = [fbeta_score(y_true, (y_prob >= t).astype(int), beta=beta, zero_division=0)
              for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y_true, y_prob, threshold, beta):
    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "AUC": float(roc_auc_score(y_true, y_prob)),
        "Recall": float(recall_score(y_true, pred, zero_division=0)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "Fbeta": float(fbeta_score(y_true, pred, beta=beta, zero_division=0)),
        "Brier": float(brier_score_loss(y_true, y_prob)),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def make_preprocessor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def make_splits(y):
    idx = np.arange(len(y))
    idx_tv, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    idx_train, idx_val = train_test_split(
        idx_tv, test_size=VAL_SIZE, stratify=y[idx_tv], random_state=SEED)
    return idx_train, idx_val, idx_test


# ══════════════════════════════════════════════════════════════════════════════
#  LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════
if not DATA_CSV.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_CSV}")

df = pd.read_csv(DATA_CSV)
df = df.dropna(subset=list(TASKS.values()), how="all").copy()
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]
print(f"\nLoaded : {DATA_CSV}")
print(f"Rows   : {len(df):,}")
print(f"Features used : {len(FEATURE_COLS)}")

results, summary = [], {"dataset": str(DATA_CSV), "seed": SEED,
                        "test_size": TEST_SIZE, "val_size": VAL_SIZE,
                        "features": FEATURE_COLS, "tasks": {}}


# ══════════════════════════════════════════════════════════════════════════════
#  TRAIN EACH TASK
# ══════════════════════════════════════════════════════════════════════════════
for task_name, target_col in TASKS.items():
    task_key = task_name.lower()
    beta = BETA[task_name]

    print(f"\n{'─' * 60}")
    print(f"  TASK: {task_name.upper()}")
    print(f"{'─' * 60}")

    sub = df.dropna(subset=[target_col]).reset_index(drop=True)
    y = hard_label(sub[target_col]).values
    idx_train, idx_val, idx_test = make_splits(y)

    print(f"  Train {len(idx_train):,} | Val {len(idx_val):,} | Test {len(idx_test):,}")
    print(f"  Positive rate: train {y[idx_train].mean():.1%} | "
          f"val {y[idx_val].mean():.1%} | test {y[idx_test].mean():.1%}")

    # ── split manifest (Stage 3 reuses these exact folds) ─────────────────────
    manifest = {
        "dataset": DATA_CSV.name,
        "target": target_col,
        "seed": SEED,
        "test_size": TEST_SIZE,
        "val_size": VAL_SIZE,
        "n_rows": int(len(sub)),
        "features": FEATURE_COLS,
    }
    if "participant_id" in sub.columns:
        pid = sub["participant_id"].astype(str)
        manifest["participant_ids"] = {
            "train": pid.iloc[idx_train].tolist(),
            "val": pid.iloc[idx_val].tolist(),
            "test": pid.iloc[idx_test].tolist(),
        }
    with open(MODEL_DIR / f"split_manifest_{task_key}.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    # ── preprocess (fit on TRAIN only) ───────────────────────────────────────
    X = sub[FEATURE_COLS]
    prep = make_preprocessor()
    Xtr = prep.fit_transform(X.iloc[idx_train])
    Xva = prep.transform(X.iloc[idx_val])
    Xte = prep.transform(X.iloc[idx_test])
    ytr, yva, yte = y[idx_train], y[idx_val], y[idx_test]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{task_name} — Baseline model comparison", fontsize=14)

    # ── Logistic Regression ──────────────────────────────────────────────────
    lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)
    lr.fit(Xtr, ytr)
    lr_val = lr.predict_proba(Xva)[:, 1]
    lr_thr = tune_threshold(yva, lr_val, beta)
    lr_test = lr.predict_proba(Xte)[:, 1]
    m = evaluate(yte, lr_test, lr_thr, beta)
    results.append({"model": "Logistic Regression", "task": task_name,
                    "threshold": round(lr_thr, 4), "val_AUC": round(float(roc_auc_score(yva, lr_val)), 4),
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}})
    fpr, tpr, _ = roc_curve(yte, lr_test)
    axes[0].plot(fpr, tpr, label=f"Logistic Regression (AUC={m['AUC']:.3f})")

    # ── XGBoost grid, selected on validation AUC ─────────────────────────────
    scale_pos = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    best = None
    for params in XGB_GRID:
        candidate = XGBClassifier(
            **params,
            objective="binary:logistic",
            eval_metric="auc",
            tree_method="hist",
            scale_pos_weight=scale_pos,
            random_state=SEED,
            n_jobs=N_JOBS,
            early_stopping_rounds=60,
        )
        candidate.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        val_auc = float(roc_auc_score(yva, candidate.predict_proba(Xva)[:, 1]))
        print(f"  xgb {params} → val AUC {val_auc:.4f}")
        if best is None or val_auc > best[0]:
            best = (val_auc, candidate, params)

    val_auc, xgb, best_params = best
    xgb_val = xgb.predict_proba(Xva)[:, 1]
    xgb_thr = tune_threshold(yva, xgb_val, beta)
    xgb_test = xgb.predict_proba(Xte)[:, 1]
    m = evaluate(yte, xgb_test, xgb_thr, beta)
    results.append({"model": "XGBoost", "task": task_name,
                    "threshold": round(xgb_thr, 4), "val_AUC": round(val_auc, 4),
                    **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}})
    fpr, tpr, _ = roc_curve(yte, xgb_test)
    axes[0].plot(fpr, tpr, label=f"XGBoost (AUC={m['AUC']:.3f})")

    print(f"\n  Test [{task_name}] XGBoost @ t={xgb_thr:.3f}: "
          f"AUC {m['AUC']:.4f} | Recall {m['Recall']:.4f} | "
          f"Precision {m['Precision']:.4f} | F1 {m['F1']:.4f} | Brier {m['Brier']:.4f}")

    # ── plots ────────────────────────────────────────────────────────────────
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(alpha=0.3)

    cm = confusion_matrix(yte, (xgb_test >= xgb_thr).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
    axes[1].set(xlabel="Predicted", ylabel="Actual",
                title=f"XGBoost confusion matrix (t={xgb_thr:.2f})")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"{task_key}_model_comparison.png", dpi=150)
    plt.close()

    # ── SHAP ─────────────────────────────────────────────────────────────────
    print(f"  Computing SHAP values for {task_name}...")
    explainer = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(Xte)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, Xte, feature_names=FEATURE_COLS,
                      plot_type="bar", show=False)
    plt.title(f"SHAP feature importance — {task_name}")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / f"{task_key}_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    mean_shap = np.abs(shap_values).mean(axis=0)
    top = (pd.DataFrame({"feature": FEATURE_COLS, "mean_abs_shap": mean_shap})
           .sort_values("mean_abs_shap", ascending=False).head(10))
    print(top.to_string(index=False))

    # ── save artefacts ───────────────────────────────────────────────────────
    joblib.dump(xgb, MODEL_DIR / f"xgb_{task_key}.pkl")
    joblib.dump(prep, MODEL_DIR / f"preprocessor_{task_key}.pkl")
    joblib.dump(float(xgb_thr), MODEL_DIR / f"threshold_{task_key}.pkl")

    summary["tasks"][task_key] = {
        "target": target_col,
        "n_train": int(len(idx_train)), "n_val": int(len(idx_val)), "n_test": int(len(idx_test)),
        "pos_rate_test": round(float(yte.mean()), 4),
        "xgb_params": best_params,
        "xgb_best_iteration": int(getattr(xgb, "best_iteration", 0) or 0),
        "threshold": round(xgb_thr, 4),
        "val_auc": round(val_auc, 4),
        "test": {k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
        "top_shap": top.to_dict(orient="records"),
    }
    print(f"  Saved: xgb_{task_key}.pkl, preprocessor_{task_key}.pkl, threshold_{task_key}.pkl")


# ══════════════════════════════════════════════════════════════════════════════
#  RESULTS
# ══════════════════════════════════════════════════════════════════════════════
results_df = pd.DataFrame(results)
print("\n" + "═" * 66)
print("  RESULTS (real held-out test set, thresholds tuned on validation)")
print("═" * 66)
print(results_df.to_string(index=False))
results_df.to_csv(OUT_DIR / "baseline_results.csv", index=False)

with open(MODEL_DIR / "stage1_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"\nSaved → {OUT_DIR / 'baseline_results.csv'}")
print(f"Saved → {MODEL_DIR / 'stage1_summary.json'}")
print("\nNext: python model_stage3_compare.py")
