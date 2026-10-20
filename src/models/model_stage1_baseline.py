import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
import os

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score,
    brier_score_loss, classification_report, roc_curve, confusion_matrix
)
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

os.makedirs("outputs", exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)
os.makedirs("outputs/models", exist_ok=True)

# ─────────────────────────────────────────────
#  1. LOAD DATA
# ─────────────────────────────────────────────

print("=" * 60)
print("Stage 1: Baseline ML Pipeline")
print("=" * 60)

df = pd.read_csv(r"C:\Users\Vivobook\diet_risk_predictor\data\processed\nhanes_merged_dataset_balanced.csv")
print(f"\nLoaded: {df.shape[0]:,} rows × {df.shape[1]} cols")

# ─────────────────────────────────────────────
#  2. FEATURE SELECTION
# ─────────────────────────────────────────────

# Canonical feature space (as per system design doc)
FEATURE_COLS = [
    # Demographics
    "age", "gender", "race_ethnicity", "education", "poverty_ratio",
    # Body measures
    "bmi", "waist_cm", "weight_kg", "height_cm",
    # Dietary averages (core inputs)
    "calories_avg", "protein_g_avg", "carbs_g_avg", "sugar_g_avg",
    "fiber_g_avg", "total_fat_g_avg", "sat_fat_g_avg", "cholesterol_mg_avg",
    "sodium_mg_avg", "potassium_mg_avg", "calcium_mg_avg", "magnesium_mg_avg",
    "iron_mg_avg", "zinc_mg_avg", "vit_c_mg_avg", "vit_b6_mg_avg",
    "vit_b12_mcg_avg", "vit_d_mcg_avg", "caffeine_mg_avg", "alcohol_g_avg",
    # Derived ratios
    "carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio",
]

TARGETS = ["diabetes_label", "hypertension_label"]

# Keep only available columns
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]
print(f"Features used: {len(FEATURE_COLS)}")

# Drop rows where both labels are missing
df = df.dropna(subset=TARGETS, how="all").copy()

# ─────────────────────────────────────────────
#  3. SOFT LABEL ENGINEERING (as per design doc)
# ─────────────────────────────────────────────

# Pre-diabetic → soft label 0.6 (if HbA1c in prediabetic range 5.7-6.4)
if "hba1c_pct" in df.columns:
    prediabetic_mask = (df["hba1c_pct"] >= 5.7) & (df["hba1c_pct"] < 6.5)
    df.loc[prediabetic_mask & (df["diabetes_label"] == 0), "diabetes_label_soft"] = 0.6
    df.loc[~prediabetic_mask, "diabetes_label_soft"] = df.loc[~prediabetic_mask, "diabetes_label"]
else:
    df["diabetes_label_soft"] = df["diabetes_label"]

# For binary training use hard labels; soft labels saved for DL stage
df["diabetes_label_hard"]     = (df["diabetes_label"] >= 0.5).astype(float)
df["hypertension_label_hard"] = (df["hypertension_label"] >= 0.5).astype(float)

print(f"\nLabel distribution:")
for t in ["diabetes_label_hard", "hypertension_label_hard"]:
    v = df[t].value_counts(dropna=True)
    print(f"  {t}: 1={int(v.get(1,0)):,}  0={int(v.get(0,0)):,}")


# ─────────────────────────────────────────────
#  4. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────

def make_preprocessor():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])


# ─────────────────────────────────────────────
#  5. TRAIN / TEST SPLIT
# ─────────────────────────────────────────────

def split(df, target_col):
    sub = df.dropna(subset=[target_col]).copy()
    X = sub[FEATURE_COLS]
    y = sub[target_col].astype(int)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ─────────────────────────────────────────────
#  6. EVALUATION
# ─────────────────────────────────────────────

def evaluate(name, y_true, y_prob, y_pred, task):
    auc    = roc_auc_score(y_true, y_prob)
    f1     = f1_score(y_true, y_pred, zero_division=0)
    rec    = recall_score(y_true, y_pred, zero_division=0)
    prec   = precision_score(y_true, y_pred, zero_division=0)
    brier  = brier_score_loss(y_true, y_prob)
    print(f"\n  [{task}] {name}")
    print(f"    AUC    : {auc:.4f}")
    print(f"    F1     : {f1:.4f}")
    print(f"    Recall : {rec:.4f}")
    print(f"    Prec   : {prec:.4f}")
    print(f"    Brier  : {brier:.4f}")
    return {"model": name, "task": task, "AUC": auc, "F1": f1,
            "Recall": rec, "Precision": prec, "Brier": brier}


def plot_roc(y_true, y_prob, label, task, ax):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    ax.plot(fpr, tpr, label=f"{label} (AUC={auc:.3f})")


# ─────────────────────────────────────────────
#  7. TRAIN MODELS FOR EACH TASK
# ─────────────────────────────────────────────

results = []

TASKS = {
    "Diabetes":     "diabetes_label_hard",
    "Hypertension": "hypertension_label_hard",
}

for task_name, target_col in TASKS.items():
    print(f"\n{'─'*55}")
    print(f"  TASK: {task_name.upper()}")
    print(f"{'─'*55}")

    X_train, X_test, y_train, y_test = split(df, target_col)
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    prep = make_preprocessor()
    X_train_p = prep.fit_transform(X_train)
    X_test_p  = prep.transform(X_test)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"{task_name} — Model Comparison", fontsize=14)

    # ── 7a. Logistic Regression (Baseline) ──
    lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train_p, y_train)
    lr_prob = lr.predict_proba(X_test_p)[:, 1]
    lr_pred = (lr_prob >= 0.5).astype(int)
    r = evaluate("Logistic Regression", y_test, lr_prob, lr_pred, task_name)
    results.append(r)
    plot_roc(y_test, lr_prob, "Logistic Regression", task_name, axes[0])

    # ── 7b. XGBoost (Main) ──
    scale_pos = int((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    xgb = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        use_label_encoder=False,
        eval_metric="auc",
        random_state=42,
        verbosity=0,
    )
    xgb.fit(
        X_train_p, y_train,
        eval_set=[(X_test_p, y_test)],
        verbose=False,
    )
    xgb_prob = xgb.predict_proba(X_test_p)[:, 1]
    xgb_pred = (xgb_prob >= 0.5).astype(int)
    r = evaluate("XGBoost", y_test, xgb_prob, xgb_pred, task_name)
    results.append(r)
    plot_roc(y_test, xgb_prob, "XGBoost", task_name, axes[0])

    # ── 7c. Calibrated XGBoost ──
    xgb_cal = CalibratedClassifierCV(
        XGBClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.05,
            scale_pos_weight=scale_pos, use_label_encoder=False,
            eval_metric="auc", random_state=42, verbosity=0,
        ),
        method="isotonic", cv=3,
    )
    xgb_cal.fit(X_train_p, y_train)
    xgb_cal_prob = xgb_cal.predict_proba(X_test_p)[:, 1]
    xgb_cal_pred = (xgb_cal_prob >= 0.5).astype(int)
    r = evaluate("XGBoost (Calibrated)", y_test, xgb_cal_prob, xgb_cal_pred, task_name)
    results.append(r)
    plot_roc(y_test, xgb_cal_prob, "XGBoost Calibrated", task_name, axes[0])

    # ROC plot formatting
    axes[0].plot([0,1],[0,1],"k--", alpha=0.4)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curves")
    axes[0].legend(loc="lower right", fontsize=9)

    # Confusion matrix (XGBoost best model)
    cm = confusion_matrix(y_test, xgb_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[1],
                xticklabels=["No","Yes"], yticklabels=["No","Yes"])
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title(f"XGBoost Confusion Matrix")

    plt.tight_layout()
    plt.savefig(f"outputs/plots/{task_name.lower()}_model_comparison.png", dpi=150)
    plt.close()
    print(f"  → Plot saved: outputs/plots/{task_name.lower()}_model_comparison.png")

    # ── 7d. SHAP Explanation ──
    print(f"\n  Computing SHAP values for {task_name}...")
    explainer   = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_test_p)

    # SHAP summary plot
    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values, X_test_p,
        feature_names=FEATURE_COLS,
        plot_type="bar",
        show=False,
    )
    plt.title(f"SHAP Feature Importance — {task_name}")
    plt.tight_layout()
    plt.savefig(f"outputs/plots/{task_name.lower()}_shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  → SHAP plot saved: outputs/plots/{task_name.lower()}_shap_importance.png")

    # Save top-10 SHAP features
    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "feature": FEATURE_COLS,
        "mean_abs_shap": mean_shap
    }).sort_values("mean_abs_shap", ascending=False).head(10)
    print(f"\n  Top 10 SHAP features for {task_name}:")
    print(shap_df.to_string(index=False))

    # Save model + preprocessor
    task_key = task_name.lower()
    joblib.dump(xgb,  f"outputs/models/xgb_{task_key}.pkl")
    joblib.dump(prep, f"outputs/models/preprocessor_{task_key}.pkl")
    print(f"\n  → Model saved: outputs/models/xgb_{task_key}.pkl")


# ─────────────────────────────────────────────
#  8. RESULTS SUMMARY
# ─────────────────────────────────────────────

print(f"\n{'═'*60}")
print("RESULTS SUMMARY")
print(f"{'═'*60}")
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
results_df.to_csv("outputs/baseline_results.csv", index=False)
print(f"\n→ Full results saved: outputs/baseline_results.csv")


# ─────────────────────────────────────────────
#  9. INFERENCE FUNCTION (for prototype integration)
# ─────────────────────────────────────────────

def predict_risk(nutrient_dict: dict) -> dict:
    """
    Given a dict of daily-average nutrient values, return risk scores.

    Example input:
        nutrient_dict = {
            "age": 45, "gender": 1, "bmi": 27.5,
            "calories_avg": 2100, "carbs_g_avg": 280,
            "sodium_mg_avg": 3200, "fiber_g_avg": 18,
            ...
        }
    Returns:
        {
            "diabetes_risk":     0.32,   # probability 0-1
            "hypertension_risk": 0.61,
            "diabetes_class":    0,      # 0=low 1=high
            "hypertension_class":1,
        }
    """
    row = pd.DataFrame([nutrient_dict])
    # Fill missing features with 0 (will be imputed)
    for col in FEATURE_COLS:
        if col not in row.columns:
            row[col] = np.nan

    out = {}
    for task_name, _ in TASKS.items():
        task_key = task_name.lower()
        try:
            prep_  = joblib.load(f"outputs/models/preprocessor_{task_key}.pkl")
            model_ = joblib.load(f"outputs/models/xgb_{task_key}.pkl")
            X_     = prep_.transform(row[FEATURE_COLS])
            prob   = model_.predict_proba(X_)[0][1]
            cls    = int(prob >= 0.5)
            out[f"{task_key}_risk"]  = round(float(prob), 4)
            out[f"{task_key}_class"] = cls
        except Exception as e:
            out[f"{task_key}_risk"]  = None
            out[f"{task_key}_class"] = None
    return out


print("Stage 1 complete.")
print("   Next: Run model_stage2_transformer.py for deep learning")