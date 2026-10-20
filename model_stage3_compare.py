"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  Stage 3: Model Comparison & Final Evaluation                               ║
║  Project : Diet-Based Risk Prediction of Diabetes & Hypertension            ║
║                                                                             ║
║  Compares all trained models:                                               ║
║    - Logistic Regression (baseline)                                         ║
║    - XGBoost v3 (F2-optimal threshold, SMOTE)                              ║
║    - NutrientTransformer (7-day sequence, multi-task)                       ║
║    - Ensemble (Transformer + XGBoost average)                               ║
║                                                                             ║
║  Outputs:                                                                   ║
║    - Side-by-side ROC curves                                                ║
║    - Full metric table (AUC, Recall, Precision, F1, F2, Brier)             ║
║    - Calibration plots                                                      ║
║    - SHAP vs IG feature comparison                                          ║
║    - Final model recommendation                                             ║
║    - Publication-ready summary table CSV                                    ║
║                                                                             ║
║  Run AFTER Stage 1 and Stage 2:                                             ║
║    python model_stage3_compare.py                                           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, math, json, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score,
    brier_score_loss, roc_curve, precision_recall_curve,
    confusion_matrix, fbeta_score
)

os.makedirs("outputs/plots", exist_ok=True)

SEED   = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
np.random.seed(SEED)

# ── Feature definitions ───────────────────────────────────────────────────────
XGB_FEATURE_COLS = [
    "age", "gender", "race_ethnicity", "education", "poverty_ratio",
    "bmi", "waist_cm", "weight_kg", "height_cm",
    "calories_avg", "protein_g_avg", "carbs_g_avg", "sugar_g_avg",
    "fiber_g_avg", "total_fat_g_avg", "sat_fat_g_avg", "cholesterol_mg_avg",
    "sodium_mg_avg", "potassium_mg_avg", "calcium_mg_avg", "magnesium_mg_avg",
    "iron_mg_avg", "zinc_mg_avg", "vit_c_mg_avg", "vit_b6_mg_avg",
    "vit_b12_mcg_avg", "vit_d_mcg_avg", "caffeine_mg_avg", "alcohol_g_avg",
    "carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio",
]

NUTRIENT_FEATURES = [
    "calories",     "protein_g",    "carbs_g",      "sugar_g",
    "fiber_g",      "total_fat_g",  "sat_fat_g",    "cholesterol_mg",
    "sodium_mg",    "potassium_mg", "calcium_mg",   "magnesium_mg",
    "iron_mg",      "zinc_mg",      "vit_c_mg",     "vit_b6_mg",
    "vit_b12_mcg",  "vit_d_mcg",    "caffeine_mg",  "alcohol_g",
]
N_NUTRIENTS = len(NUTRIENT_FEATURES)
SEQ_LEN     = 7

COL_MAP = {
    "calories_avg":"calories","protein_g_avg":"protein_g","carbs_g_avg":"carbs_g",
    "sugar_g_avg":"sugar_g","fiber_g_avg":"fiber_g","total_fat_g_avg":"total_fat_g",
    "sat_fat_g_avg":"sat_fat_g","cholesterol_mg_avg":"cholesterol_mg",
    "sodium_mg_avg":"sodium_mg","potassium_mg_avg":"potassium_mg",
    "calcium_mg_avg":"calcium_mg","magnesium_mg_avg":"magnesium_mg",
    "iron_mg_avg":"iron_mg","zinc_mg_avg":"zinc_mg","vit_c_mg_avg":"vit_c_mg",
    "vit_b6_mg_avg":"vit_b6_mg","vit_b12_mcg_avg":"vit_b12_mcg",
    "vit_d_mcg_avg":"vit_d_mcg","caffeine_mg_avg":"caffeine_mg",
    "alcohol_g_avg":"alcohol_g",
}

print("═" * 68)
print("  Stage 3: Model Comparison & Final Evaluation")
print("═" * 68)

# ══════════════════════════════════════════════════════════════════════════════
#  1. LOAD DATA & PREPARE TEST SET
# ══════════════════════════════════════════════════════════════════════════════

print("\n[1/5] Loading data...")
df = pd.read_csv("nhanes_merged_dataset_balanced.csv")
df = df.rename(columns=COL_MAP)
df = df.dropna(subset=["diabetes_label","hypertension_label"], how="all").copy()

df["dm_hard"]  = (df["diabetes_label"].fillna(-1)     >= 0.5).astype(int)
df["htn_hard"] = (df["hypertension_label"].fillna(-1) >= 0.5).astype(int)

strat = df["dm_hard"].values * 2 + df["htn_hard"].values
idx   = np.arange(len(df))
_, idx_test = train_test_split(idx, test_size=0.20, stratify=strat, random_state=SEED)

df_test   = df.iloc[idx_test].copy().reset_index(drop=True)
y_dm_test  = df_test["dm_hard"].values
y_htn_test = df_test["htn_hard"].values
print(f"      Test set: {len(df_test):,} rows")
print(f"      DM  test positives: {y_dm_test.sum():,} ({y_dm_test.mean()*100:.1f}%)")
print(f"      HTN test positives: {y_htn_test.sum():,} ({y_htn_test.mean()*100:.1f}%)")

# ── Prepare XGBoost feature matrix ────────────────────────────────────────────
cal = df_test["calories"].replace(0, np.nan)
df_test["carb_pct_cal"]    = (df_test["carbs_g"]    * 4) / cal
df_test["fat_pct_cal"]     = (df_test["total_fat_g"] * 9) / cal
df_test["protein_pct_cal"] = (df_test["protein_g"]   * 4) / cal
df_test["na_k_ratio"]      = df_test["sodium_mg"] / df_test["potassium_mg"].replace(0, np.nan)

# Remap nutrient cols back to _avg names for XGB
for feat in NUTRIENT_FEATURES:
    avg_col = f"{feat}_avg" if feat not in ["carbs_g","total_fat_g","protein_g"] else f"{feat}_avg"
df_test_xgb = df_test.copy()
for feat in NUTRIENT_FEATURES:
    df_test_xgb[f"{feat}_avg"] = df_test[feat]
for c in XGB_FEATURE_COLS:
    if c not in df_test_xgb.columns:
        df_test_xgb[c] = 0.0

# ── Prepare Transformer feature matrices ──────────────────────────────────────
nutrient_raw = df_test[NUTRIENT_FEATURES].values.astype(np.float32)
static_cols  = ["age","gender","race_ethnicity","bmi","waist_cm","poverty_ratio"]
static_cols  = [c for c in static_cols if c in df_test.columns]
static_raw   = df_test[static_cols].values.astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════════
#  2. LOAD ALL MODELS
# ══════════════════════════════════════════════════════════════════════════════

print("\n[2/5] Loading models...")

models_loaded = {}

# ── XGBoost ───────────────────────────────────────────────────────────────────
xgb_dm_path  = "outputs/models/xgb_diabetes_v3.pkl"
xgb_htn_path = "outputs/models/xgb_hypertension_v3.pkl"
xgb_dm_prep  = "outputs/models/preprocessor_diabetes_v3.pkl"
xgb_htn_prep = "outputs/models/preprocessor_hypertension_v3.pkl"
xgb_thresh   = "outputs/models/thresholds_v3.pkl"

if all(os.path.exists(p) for p in [xgb_dm_path, xgb_htn_path, xgb_dm_prep, xgb_htn_prep]):
    xgb_dm       = joblib.load(xgb_dm_path)
    xgb_htn      = joblib.load(xgb_htn_path)
    prep_dm      = joblib.load(xgb_dm_prep)
    prep_htn     = joblib.load(xgb_htn_prep)
    thresholds_xgb = joblib.load(xgb_thresh) if os.path.exists(xgb_thresh) else {}

    X_test_dm  = prep_dm.transform(df_test_xgb[XGB_FEATURE_COLS])
    X_test_htn = prep_htn.transform(df_test_xgb[XGB_FEATURE_COLS])

    xgb_dm_prob  = xgb_dm.predict_proba(X_test_dm)[:,1]
    xgb_htn_prob = xgb_htn.predict_proba(X_test_htn)[:,1]
    models_loaded["XGBoost"] = True
    print("  ✓ XGBoost loaded")
else:
    xgb_dm_prob = xgb_htn_prob = None
    thresholds_xgb = {}
    print("  ! XGBoost not found — run Stage 1 first")

# ── Transformer ───────────────────────────────────────────────────────────────
tf_weights = "outputs/models/transformer_best.pt"
tf_preps   = "outputs/models/transformer_preprocessors.pkl"
tf_thresh  = "outputs/models/transformer_thresholds.pkl"

def make_transformer(n_static):
    class PE(nn.Module):
        def __init__(self, d, max_len=7, drop=0.1):
            super().__init__()
            self.drop = nn.Dropout(drop)
            pe = torch.zeros(max_len, d)
            pos = torch.arange(max_len).unsqueeze(1).float()
            div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0)/d))
            pe[:,0::2] = torch.sin(pos*div); pe[:,1::2] = torch.cos(pos*div)
            self.register_buffer("pe", pe.unsqueeze(0))
        def forward(self, x): return self.drop(x + self.pe[:,:x.size(1)])

    class TF(nn.Module):
        def __init__(self):
            super().__init__()
            self.ip  = nn.Sequential(nn.Linear(N_NUTRIENTS,128), nn.LayerNorm(128))
            self.pe  = PE(128)
            el = nn.TransformerEncoderLayer(128,8,256,0.2,"gelu",batch_first=True,norm_first=True)
            self.te  = nn.TransformerEncoder(el,4,nn.LayerNorm(128))
            self.se  = nn.Sequential(nn.Linear(n_static,64),nn.LayerNorm(64),nn.GELU(),
                                     nn.Dropout(0.2),nn.Linear(64,64),nn.GELU())
            self.fu  = nn.Sequential(nn.Linear(192,128),nn.LayerNorm(128),nn.GELU(),
                                     nn.Dropout(0.2),nn.Linear(128,64),nn.GELU(),nn.Dropout(0.1))
            self.dh  = nn.Linear(64,1)
            self.hh  = nn.Linear(64,1)
        def forward(self, s, st):
            x = self.ip(s); x = self.pe(x); x = self.te(x)
            f = torch.cat([x.mean(1), self.se(st)],1)
            s = self.fu(f)
            return torch.sigmoid(self.dh(s)).squeeze(-1), torch.sigmoid(self.hh(s)).squeeze(-1)
    return TF()

tf_dm_prob = tf_htn_prob = None
thresholds_tf = {}

if all(os.path.exists(p) for p in [tf_weights, tf_preps, tf_thresh]):
    preps_tf  = joblib.load(tf_preps)
    thresholds_tf = joblib.load(tf_thresh)
    n_static_tf   = len(preps_tf.get("static_features", static_cols))

    transformer = make_transformer(n_static_tf).to(DEVICE)
    transformer.load_state_dict(torch.load(tf_weights, map_location=DEVICE))
    transformer.eval()

    nut_imp = preps_tf["nut_imp"]; nut_scl = preps_tf["nut_scl"]
    sta_imp = preps_tf["sta_imp"]; sta_scl = preps_tf["sta_scl"]

    flat_n    = nut_scl.transform(nut_imp.transform(nutrient_raw))
    seq_norm  = np.stack([flat_n]*SEQ_LEN, axis=1).astype(np.float32)
    sta_norm  = sta_scl.transform(sta_imp.transform(static_raw)).astype(np.float32)

    seq_t = torch.tensor(seq_norm, dtype=torch.float32).to(DEVICE)
    sta_t = torch.tensor(sta_norm, dtype=torch.float32).to(DEVICE)

    tf_dm_probs, tf_htn_probs = [], []
    batch = 512
    with torch.no_grad():
        for i in range(0, len(seq_t), batch):
            dp, hp = transformer(seq_t[i:i+batch], sta_t[i:i+batch])
            tf_dm_probs.append(dp.cpu().numpy())
            tf_htn_probs.append(hp.cpu().numpy())

    tf_dm_prob  = np.concatenate(tf_dm_probs)
    tf_htn_prob = np.concatenate(tf_htn_probs)
    models_loaded["Transformer"] = True
    print("  ✓ NutrientTransformer loaded")
else:
    print("  ! NutrientTransformer not found — run Stage 2 first")

# ── Logistic Regression (retrain on test split complement) ────────────────────
print("  Training Logistic Regression baseline...")
lr_prep = joblib.load(xgb_dm_prep) if os.path.exists(xgb_dm_prep) else \
    SimpleImputer(strategy="median")

try:
    X_lr_test = lr_prep.transform(df_test_xgb[XGB_FEATURE_COLS])
    # We need to train LR on train set — load train data
    df_full = pd.read_csv("nhanes_merged_dataset_balanced.csv").rename(columns=COL_MAP)
    df_full["dm_hard"]  = (df_full["diabetes_label"].fillna(-1)     >= 0.5).astype(int)
    df_full["htn_hard"] = (df_full["hypertension_label"].fillna(-1) >= 0.5).astype(int)
    for feat in NUTRIENT_FEATURES:
        df_full[f"{feat}_avg"] = df_full[feat]
    cal2 = df_full["calories"].replace(0, np.nan)
    df_full["carb_pct_cal"]    = (df_full["carbs_g"]    * 4) / cal2
    df_full["fat_pct_cal"]     = (df_full["total_fat_g"] * 9) / cal2
    df_full["protein_pct_cal"] = (df_full["protein_g"]   * 4) / cal2
    df_full["na_k_ratio"]      = df_full["sodium_mg"] / df_full["potassium_mg"].replace(0,np.nan)
    for c in XGB_FEATURE_COLS:
        if c not in df_full.columns: df_full[c] = 0.0

    strat_full  = df_full["dm_hard"].values * 2 + df_full["htn_hard"].values
    idx_full    = np.arange(len(df_full))
    idx_train_full, _ = train_test_split(idx_full, test_size=0.20,
                                          stratify=strat_full, random_state=SEED)
    df_train_lr = df_full.iloc[idx_train_full]

    lr_prep2 = joblib.load(xgb_dm_prep)
    X_tr_lr  = lr_prep2.transform(df_train_lr[XGB_FEATURE_COLS])
    X_te_lr  = lr_prep2.transform(df_test_xgb[XGB_FEATURE_COLS])

    lr_dm  = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    lr_htn = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
    lr_dm.fit(X_tr_lr,  df_train_lr["dm_hard"].values)
    lr_htn.fit(X_tr_lr, df_train_lr["htn_hard"].values)

    lr_dm_prob  = lr_dm.predict_proba(X_te_lr)[:,1]
    lr_htn_prob = lr_htn.predict_proba(X_te_lr)[:,1]
    models_loaded["Logistic Regression"] = True
    print("  ✓ Logistic Regression trained")
except Exception as e:
    lr_dm_prob = lr_htn_prob = None
    print(f"  ! Logistic Regression failed: {e}")

# ── Ensemble ──────────────────────────────────────────────────────────────────
if xgb_dm_prob is not None and tf_dm_prob is not None:
    ens_dm_prob  = (xgb_dm_prob  + tf_dm_prob)  / 2
    ens_htn_prob = (xgb_htn_prob + tf_htn_prob) / 2
    models_loaded["Ensemble"] = True
    print("  ✓ Ensemble (XGBoost + Transformer) ready")
else:
    ens_dm_prob = ens_htn_prob = None

# ══════════════════════════════════════════════════════════════════════════════
#  3. EVALUATE ALL MODELS
# ══════════════════════════════════════════════════════════════════════════════

print("\n[3/5] Evaluating models...")

def fbeta_thresh(y_true, y_prob, beta):
    """Find F-beta optimal threshold."""
    best_t, best_f = 0.5, 0.0
    for t in np.linspace(0.05, 0.95, 300):
        p  = (y_prob >= t).astype(int)
        fb = fbeta_score(y_true, p, beta=beta, zero_division=0)
        if fb > best_f: best_f = fb; best_t = float(t)
    return best_t

def evaluate_model(name, y_true, y_prob, threshold=None, beta=2.0):
    if y_prob is None:
        return None
    if threshold is None:
        threshold = fbeta_thresh(y_true, y_prob, beta)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "Model":      name,
        "AUC":        round(roc_auc_score(y_true, y_prob),      4),
        "Recall":     round(recall_score(y_true, y_pred, zero_division=0), 4),
        "Precision":  round(precision_score(y_true, y_pred, zero_division=0), 4),
        "F1":         round(f1_score(y_true, y_pred, zero_division=0), 4),
        f"F{beta:.0f}": round(fbeta_score(y_true, y_pred, beta=beta, zero_division=0), 4),
        "Brier":      round(brier_score_loss(y_true, y_prob), 4),
        "Threshold":  round(threshold, 4),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }

dm_thresh_xgb  = thresholds_xgb.get("diabetes",     0.35)
htn_thresh_xgb = thresholds_xgb.get("hypertension", 0.40)
dm_thresh_tf   = thresholds_tf.get("diabetes",      0.35)
htn_thresh_tf  = thresholds_tf.get("hypertension",  0.40)

MODEL_SPECS = [
    ("Logistic Regression", lr_dm_prob,  lr_htn_prob,  None, None),
    ("XGBoost",             xgb_dm_prob, xgb_htn_prob, dm_thresh_xgb, htn_thresh_xgb),
    ("NutrientTransformer", tf_dm_prob,  tf_htn_prob,  dm_thresh_tf,  htn_thresh_tf),
    ("Ensemble",            ens_dm_prob, ens_htn_prob, None, None),
]

results_dm  = []
results_htn = []

for name, dm_p, htn_p, dm_t, htn_t in MODEL_SPECS:
    r_dm  = evaluate_model(name, y_dm_test,  dm_p,  dm_t,  beta=2.0)
    r_htn = evaluate_model(name, y_htn_test, htn_p, htn_t, beta=1.5)
    if r_dm:  results_dm.append(r_dm)
    if r_htn: results_htn.append(r_htn)

dm_df  = pd.DataFrame(results_dm)
htn_df = pd.DataFrame(results_htn)

print("\n  DIABETES — Test Set Results")
print(dm_df[["Model","AUC","Recall","Precision","F1","F2","Brier","FN"]].to_string(index=False))
print("\n  HYPERTENSION — Test Set Results")
print(htn_df[["Model","AUC","Recall","Precision","F1","F1.5","Brier","FN"]
              if "F1.5" in htn_df.columns else
              ["Model","AUC","Recall","Precision","F1","Brier","FN"]].to_string(index=False))

dm_df.to_csv("outputs/comparison_diabetes.csv",     index=False)
htn_df.to_csv("outputs/comparison_hypertension.csv",index=False)

# ══════════════════════════════════════════════════════════════════════════════
#  4. PLOTS
# ══════════════════════════════════════════════════════════════════════════════

print("\n[4/5] Generating comparison plots...")

# Colour scheme
COLORS = {
    "Logistic Regression": "#95A5A6",
    "XGBoost":             "#2E75B6",
    "NutrientTransformer": "#E25D3C",
    "Ensemble":            "#70AD47",
}

fig = plt.figure(figsize=(22, 18))
fig.suptitle("Model Comparison — Diet-Based Risk Prediction\n"
             "Diabetes & Hypertension (NutrientTransformer vs XGBoost vs Ensemble)",
             fontsize=14, fontweight="bold", y=0.98)
gs  = gridspec.GridSpec(3, 4, figure=fig, hspace=0.40, wspace=0.35)

# ── Row 0: ROC curves ─────────────────────────────────────────────────────────
for col_i, (task, y_true, specs) in enumerate([
    ("Diabetes",     y_dm_test,  [(n, p) for n,p,_,_,_ in MODEL_SPECS if p is not None]),
    ("Hypertension", y_htn_test, [(n, p) for n,_,p,_,_ in MODEL_SPECS if p is not None]),
]):
    ax = fig.add_subplot(gs[0, col_i*2:col_i*2+2])
    for name, prob in specs:
        if prob is None: continue
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, lw=2.5, color=COLORS.get(name,"gray"),
                label=f"{name} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],"k--",alpha=0.35,lw=1)
    ax.fill_between([0,1],[0,1],[0,1],alpha=0.03,color="gray")
    ax.set(title=f"{task} — ROC Curves (Test Set)",
           xlabel="False Positive Rate", ylabel="True Positive Rate",
           xlim=(-0.02,1.02), ylim=(-0.02,1.05))
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.9)
    ax.grid(alpha=0.3)

# ── Row 1: Metric bar charts ──────────────────────────────────────────────────
metrics_to_plot = ["AUC","Recall","Precision","F1"]
for col_i, (task_df, task_name) in enumerate([(dm_df,"Diabetes"),(htn_df,"Hypertension")]):
    ax = fig.add_subplot(gs[1, col_i*2:col_i*2+2])
    if len(task_df) == 0: continue
    x      = np.arange(len(metrics_to_plot))
    width  = 0.8 / max(len(task_df), 1)
    for j, (_, row) in enumerate(task_df.iterrows()):
        vals   = [row.get(m, 0) for m in metrics_to_plot]
        offset = (j - len(task_df)/2 + 0.5) * width
        bars   = ax.bar(x + offset, vals, width*0.9,
                        label=row["Model"], color=COLORS.get(row["Model"],"gray"),
                        alpha=0.85, edgecolor="white", linewidth=0.5)
        for bar, val in zip(bars, vals):
            if val > 0.05:
                ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.008,
                        f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.axhline(0.85, color="red", linestyle=":", alpha=0.6, linewidth=1, label="Target 0.85")
    ax.set(title=f"{task_name} — Metric Comparison",
           xticks=x, xticklabels=metrics_to_plot, ylim=(0, 1.12),
           ylabel="Score")
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.9)
    ax.grid(axis="y", alpha=0.3)

# ── Row 2: Calibration curves ─────────────────────────────────────────────────
for col_i, (task, y_true, specs) in enumerate([
    ("Diabetes",     y_dm_test,  [(n,p) for n,p,_,_,_ in MODEL_SPECS if p is not None]),
    ("Hypertension", y_htn_test, [(n,_,p,_,_) for n,_,p,_,_ in MODEL_SPECS if p is not None]),
]):
    ax = fig.add_subplot(gs[2, col_i*2:col_i*2+2])
    ax.plot([0,1],[0,1],"k--",alpha=0.5,lw=1,label="Perfect calibration")
    for name, prob in specs:
        if prob is None: continue
        try:
            frac_pos, mean_pred = calibration_curve(y_true, prob, n_bins=10, strategy="uniform")
            ax.plot(mean_pred, frac_pos, "o-", lw=2, ms=5,
                    color=COLORS.get(name,"gray"), label=name)
        except Exception:
            pass
    ax.set(title=f"{task} — Calibration Curves",
           xlabel="Mean Predicted Probability", ylabel="Fraction of Positives",
           xlim=(-0.02,1.02), ylim=(-0.02,1.05))
    ax.legend(fontsize=8.5, framealpha=0.9)
    ax.grid(alpha=0.3)

plt.savefig("outputs/plots/model_comparison_full.png", dpi=150, bbox_inches="tight")
plt.close()
print("  → outputs/plots/model_comparison_full.png")

# ── False Negative comparison (clinical priority) ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("False Negatives Comparison — Missed Diagnoses (Lower = Better)",
             fontsize=13, fontweight="bold")

for ax, (task_df, task_name, y_true, specs) in zip(axes, [
    (dm_df,  "Diabetes",     y_dm_test,  MODEL_SPECS),
    (htn_df, "Hypertension", y_htn_test, MODEL_SPECS),
]):
    if len(task_df) == 0: continue
    models = task_df["Model"].tolist()
    fns    = task_df["FN"].tolist()
    colors = [COLORS.get(m,"gray") for m in models]
    bars   = ax.bar(models, fns, color=colors, alpha=0.85, edgecolor="white")
    for bar, fn in zip(bars, fns):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+2,
                str(fn), ha="center", fontsize=11, fontweight="bold")
    ax.set(title=f"{task_name} — False Negatives on Test Set",
           ylabel="Number of Missed Positives", ylim=(0, max(fns)*1.25+10))
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    best_model = models[fns.index(min(fns))]
    ax.set_facecolor("#FAFAFA")
    ax.annotate(f"Best: {best_model}",
                xy=(fns.index(min(fns)), min(fns)),
                xytext=(0.65, 0.85), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="->", color="red"),
                fontsize=9, color="red", fontweight="bold")

plt.tight_layout()
plt.savefig("outputs/plots/false_negatives_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("  → outputs/plots/false_negatives_comparison.png")

# ── Feature importance comparison (XGBoost SHAP vs IG if available) ───────────
ig_dm_path  = "outputs/dm_nutrient_importance_ig.npy"
ig_htn_path = "outputs/htn_nutrient_importance_ig.npy"

if os.path.exists(ig_dm_path) and os.path.exists(ig_htn_path) and xgb_dm_prob is not None:
    try:
        import shap
        ig_dm_imp  = np.load(ig_dm_path)
        ig_htn_imp = np.load(ig_htn_path)

        explainer_dm  = shap.TreeExplainer(xgb_dm)
        explainer_htn = shap.TreeExplainer(xgb_htn)
        shap_dm_vals  = np.abs(explainer_dm.shap_values(X_test_dm[:500])).mean(axis=0)
        shap_htn_vals = np.abs(explainer_htn.shap_values(X_test_htn[:500])).mean(axis=0)

        # Map SHAP to nutrient names
        shap_dm_nut  = {XGB_FEATURE_COLS[i]: shap_dm_vals[i]  for i in range(len(XGB_FEATURE_COLS))}
        shap_htn_nut = {XGB_FEATURE_COLS[i]: shap_htn_vals[i] for i in range(len(XGB_FEATURE_COLS))}

        # Get shared nutrient features
        shared = NUTRIENT_FEATURES
        shap_dm_shared  = np.array([shap_dm_nut.get(f"{n}_avg", shap_dm_nut.get(n, 0)) for n in shared])
        shap_htn_shared = np.array([shap_htn_nut.get(f"{n}_avg", shap_htn_nut.get(n, 0)) for n in shared])

        # Normalise to 0-1 for comparison
        def norm01(x): return (x - x.min()) / (x.max() - x.min() + 1e-9)

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.suptitle("Feature Importance: SHAP (XGBoost) vs Integrated Gradients (Transformer)",
                     fontsize=13, fontweight="bold")

        for ax, (task, shap_vals, ig_vals) in zip(axes, [
            ("Diabetes",     norm01(shap_dm_shared),  norm01(ig_dm_imp)),
            ("Hypertension", norm01(shap_htn_shared), norm01(ig_htn_imp)),
        ]):
            sort_idx = np.argsort(shap_vals + ig_vals)[::-1]
            feats    = [shared[i] for i in sort_idx]
            sv       = shap_vals[sort_idx]
            iv       = ig_vals[sort_idx]
            y_pos    = np.arange(len(feats))
            ax.barh(y_pos - 0.2, sv, 0.38, color="#2E75B6", alpha=0.85, label="SHAP (XGBoost)")
            ax.barh(y_pos + 0.2, iv, 0.38, color="#E25D3C", alpha=0.85, label="IG (Transformer)")
            ax.set(yticks=y_pos, yticklabels=feats,
                   title=f"{task} — Feature Importance (normalised)",
                   xlabel="Normalised Attribution")
            ax.legend(fontsize=9); ax.grid(axis="x", alpha=0.3)
            ax.tick_params(labelsize=8)

        plt.tight_layout()
        plt.savefig("outputs/plots/shap_vs_ig_comparison.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  → outputs/plots/shap_vs_ig_comparison.png")
    except Exception as e:
        print(f"  ! SHAP vs IG plot skipped: {e}")

# ══════════════════════════════════════════════════════════════════════════════
#  5. FINAL RECOMMENDATION & SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

print("\n[5/5] Final model recommendation...")

def recommend_model(dm_df, htn_df):
    """
    Select best model based on clinical priority:
    1. Highest combined recall (diabetes recall weighted 2×)
    2. AUC as tiebreaker
    3. Lowest false negatives
    """
    if len(dm_df) == 0 or len(htn_df) == 0:
        return "Unknown"
    combined = pd.merge(dm_df[["Model","AUC","Recall","FN"]].rename(
                            columns={"AUC":"DM_AUC","Recall":"DM_Recall","FN":"DM_FN"}),
                        htn_df[["Model","AUC","Recall","FN"]].rename(
                            columns={"AUC":"HTN_AUC","Recall":"HTN_Recall","FN":"HTN_FN"}),
                        on="Model")
    combined["clinical_score"] = (
        combined["DM_Recall"]  * 2.0 +
        combined["HTN_Recall"] * 1.5 +
        combined["DM_AUC"]     * 1.0 +
        combined["HTN_AUC"]    * 1.0
    )
    best = combined.loc[combined["clinical_score"].idxmax()]
    return best["Model"], combined

best_model_name, ranking = recommend_model(dm_df, htn_df)

# ── Publication-ready summary table ───────────────────────────────────────────
summary_rows = []
for r_dm, r_htn in zip(results_dm, results_htn):
    if r_dm["Model"] != r_htn["Model"]: continue
    summary_rows.append({
        "Model":            r_dm["Model"],
        "DM_AUC":           r_dm["AUC"],
        "DM_Recall":        r_dm["Recall"],
        "DM_Precision":     r_dm["Precision"],
        "DM_F1":            r_dm["F1"],
        "DM_F2":            r_dm.get("F2", "—"),
        "DM_Brier":         r_dm["Brier"],
        "DM_FN":            r_dm["FN"],
        "HTN_AUC":          r_htn["AUC"],
        "HTN_Recall":       r_htn["Recall"],
        "HTN_Precision":    r_htn["Precision"],
        "HTN_F1":           r_htn["F1"],
        "HTN_F1.5":         r_htn.get("F1.5","—"),
        "HTN_Brier":        r_htn["Brier"],
        "HTN_FN":           r_htn["FN"],
    })

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv("outputs/final_model_comparison.csv", index=False)

print("\n" + "═" * 68)
print("  FINAL EVALUATION SUMMARY")
print("═" * 68)
print(f"\n  ★  Recommended model: {best_model_name}")
print(f"     (Based on weighted clinical recall score)")
print()

for _, row in summary_df.iterrows():
    star = " ← RECOMMENDED" if row["Model"] == best_model_name else ""
    print(f"  {row['Model']}{star}")
    print(f"    Diabetes    → AUC:{row['DM_AUC']:.4f} | Recall:{row['DM_Recall']:.4f} | "
          f"F1:{row['DM_F1']:.4f} | FN:{row['DM_FN']}")
    print(f"    Hypertension→ AUC:{row['HTN_AUC']:.4f} | Recall:{row['HTN_Recall']:.4f} | "
          f"F1:{row['HTN_F1']:.4f} | FN:{row['HTN_FN']}")
    print()

print("═" * 68)
print(f"\n  Saved outputs:")
print(f"    outputs/comparison_diabetes.csv")
print(f"    outputs/comparison_hypertension.csv")
print(f"    outputs/final_model_comparison.csv")
print(f"    outputs/plots/model_comparison_full.png")
print(f"    outputs/plots/false_negatives_comparison.png")
print(f"    outputs/plots/shap_vs_ig_comparison.png  (if SHAP available)")
print(f"\n✅  Stage 3 complete.")
print(f"   Next: Run the FastAPI server with:  uvicorn api_main:app --port 8000 --reload")