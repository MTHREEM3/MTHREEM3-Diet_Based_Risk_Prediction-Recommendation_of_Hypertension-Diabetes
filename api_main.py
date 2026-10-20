"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  FastAPI Backend — Diet-Based Risk Prediction System                        ║
║  Project : Diet-Based Risk Prediction of Diabetes & Hypertension           ║
║            with Burmese Cuisine Support                                     ║
║                                                                             ║
║  Endpoints:                                                                 ║
║   POST /predict/weekly-log      — 7-day meal log → risk scores             ║
║   POST /predict/single-day      — 1-day snapshot → risk scores             ║
║   POST /cuisine/lookup          — dish name → nutrition facts              ║
║   POST /cuisine/search          — search dishes by name/category           ║
║   GET  /cuisine/categories      — list all categories                      ║
║   POST /recommend/alternatives  — dish → healthier alternatives            ║
║   GET  /model/info              — model card and performance stats         ║
║   GET  /health                  — health check                             ║
║                                                                             ║
║  Run:                                                                       ║
║    pip install fastapi uvicorn pydantic pandas numpy torch joblib          ║
║    uvicorn api_main:app --host 0.0.0.0 --port 8000 --reload               ║
║                                                                             ║
║  Docs:  http://localhost:8000/docs                                          ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, math, json, time, warnings
warnings.filterwarnings("ignore")

from typing import Optional, List, Dict, Any
from datetime import datetime
from functools import lru_cache

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator

# ══════════════════════════════════════════════════════════════════════════════
#  PATHS  — adjust if folder structure differs
# ══════════════════════════════════════════════════════════════════════════════

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
CUISINE_CSV = os.path.join(BASE_DIR, "myanmar_cuisine_nutrition_full.csv")

TRANSFORMER_WEIGHTS = os.path.join(MODELS_DIR, "transformer_best.pt")
TRANSFORMER_PREPS   = os.path.join(MODELS_DIR, "transformer_preprocessors.pkl")
TRANSFORMER_THRESHS = os.path.join(MODELS_DIR, "transformer_thresholds.pkl")
TRANSFORMER_CARD    = os.path.join(MODELS_DIR, "transformer_model_card.json")

XGB_DM_MODEL  = os.path.join(MODELS_DIR, "xgb_diabetes_v3.pkl")
XGB_HTN_MODEL = os.path.join(MODELS_DIR, "xgb_hypertension_v3.pkl")
XGB_DM_PREP   = os.path.join(MODELS_DIR, "preprocessor_diabetes_v3.pkl")
XGB_HTN_PREP  = os.path.join(MODELS_DIR, "preprocessor_hypertension_v3.pkl")
XGB_THRESHS   = os.path.join(MODELS_DIR, "thresholds_v3.pkl")

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL DEFINITIONS (must match training code exactly)
# ══════════════════════════════════════════════════════════════════════════════

NUTRIENT_FEATURES = [
    "calories",     "protein_g",    "carbs_g",      "sugar_g",
    "fiber_g",      "total_fat_g",  "sat_fat_g",    "cholesterol_mg",
    "sodium_mg",    "potassium_mg", "calcium_mg",   "magnesium_mg",
    "iron_mg",      "zinc_mg",      "vit_c_mg",     "vit_b6_mg",
    "vit_b12_mcg",  "vit_d_mcg",    "caffeine_mg",  "alcohol_g",
]
N_NUTRIENTS   = len(NUTRIENT_FEATURES)
SEQ_LEN       = 7
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=7, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class NutrientTransformer(nn.Module):
    def __init__(self, n_nutrients=20, n_static=6,
                 d_model=128, nhead=8, num_layers=4, d_ff=256, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(n_nutrients, d_model), nn.LayerNorm(d_model))
        self.pos_enc    = SinusoidalPositionalEncoding(d_model, max_len=7, dropout=dropout)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers,
                                                  norm=nn.LayerNorm(d_model))
        self.static_enc = nn.Sequential(
            nn.Linear(n_static, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.GELU(),
        )
        fused_dim = d_model + 64
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5),
        )
        self.diabetes_head     = nn.Linear(64, 1)
        self.hypertension_head = nn.Linear(64, 1)

    def forward(self, seq, static):
        x = self.input_proj(seq)
        x = self.pos_enc(x)
        x = self.transformer(x)
        dietary_emb = x.mean(dim=1)
        static_emb  = self.static_enc(static)
        fused  = torch.cat([dietary_emb, static_emb], dim=1)
        shared = self.fusion(fused)
        return (torch.sigmoid(self.diabetes_head(shared)).squeeze(-1),
                torch.sigmoid(self.hypertension_head(shared)).squeeze(-1))


# ══════════════════════════════════════════════════════════════════════════════
#  MODEL LOADER (singleton with lazy loading)
# ══════════════════════════════════════════════════════════════════════════════

class ModelStore:
    """Thread-safe singleton that loads models once at startup."""
    _transformer     = None
    _transformer_preps  = None
    _transformer_thresh = None
    _xgb_dm          = None
    _xgb_htn         = None
    _xgb_dm_prep     = None
    _xgb_htn_prep    = None
    _xgb_thresh      = None
    _cuisine_df      = None
    _model_card      = None
    _ready           = False

    @classmethod
    def load_all(cls):
        print("Loading models...", flush=True)

        # ── Transformer ───────────────────────────────────────────────────
        if os.path.exists(TRANSFORMER_PREPS) and os.path.exists(TRANSFORMER_WEIGHTS):
            preps = joblib.load(TRANSFORMER_PREPS)
            cls._transformer_preps  = preps
            cls._transformer_thresh = joblib.load(TRANSFORMER_THRESHS)
            n_static = len(preps.get("static_features", ["age","gender","race_ethnicity",
                                                          "bmi","waist_cm","poverty_ratio"]))
            cls._transformer = NutrientTransformer(n_static=n_static).to(DEVICE)
            cls._transformer.load_state_dict(
                torch.load(TRANSFORMER_WEIGHTS, map_location=DEVICE)
            )
            cls._transformer.eval()
            print("  ✓ NutrientTransformer loaded")
        else:
            print("  ! NutrientTransformer weights not found — run Stage 2 first")

        # ── XGBoost (baseline fallback) ───────────────────────────────────
        for path, attr, label in [
            (XGB_DM_MODEL,  "_xgb_dm",      "XGBoost DM"),
            (XGB_HTN_MODEL, "_xgb_htn",     "XGBoost HTN"),
            (XGB_DM_PREP,   "_xgb_dm_prep", "XGBoost DM preprocessor"),
            (XGB_HTN_PREP,  "_xgb_htn_prep","XGBoost HTN preprocessor"),
        ]:
            if os.path.exists(path):
                setattr(cls, attr, joblib.load(path))
                print(f"  ✓ {label} loaded")
            else:
                print(f"  ! {label} not found")

        if os.path.exists(XGB_THRESHS):
            cls._xgb_thresh = joblib.load(XGB_THRESHS)

        # ── Cuisine dataset ───────────────────────────────────────────────
        if os.path.exists(CUISINE_CSV):
            cls._cuisine_df = pd.read_csv(CUISINE_CSV)
            print(f"  ✓ Cuisine dataset loaded ({len(cls._cuisine_df):,} dishes)")
        else:
            print("  ! Cuisine CSV not found")
            cls._cuisine_df = pd.DataFrame()

        # ── Model card ────────────────────────────────────────────────────
        if os.path.exists(TRANSFORMER_CARD):
            with open(TRANSFORMER_CARD, encoding="utf-8") as f:
                cls._model_card = json.load(f)

        cls._ready = True
        active = ("NutrientTransformer" if cls._transformer else "") + \
                 (" + XGBoost" if cls._xgb_dm else "")
        print(f"  ✓ Ready — active models: {active or 'None (train first)'}")


store = ModelStore()

# ══════════════════════════════════════════════════════════════════════════════
#  PYDANTIC SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class DailyNutrients(BaseModel):
    """One day of nutritional intake."""
    calories:      float = Field(0.0, ge=0, description="Total calories (kcal)")
    protein_g:     float = Field(0.0, ge=0, description="Protein (g)")
    carbs_g:       float = Field(0.0, ge=0, description="Total carbohydrates (g)")
    sugar_g:       float = Field(0.0, ge=0, description="Total sugar (g)")
    fiber_g:       float = Field(0.0, ge=0, description="Dietary fiber (g)")
    total_fat_g:   float = Field(0.0, ge=0, description="Total fat (g)")
    sat_fat_g:     float = Field(0.0, ge=0, description="Saturated fat (g)")
    cholesterol_mg:float = Field(0.0, ge=0, description="Cholesterol (mg)")
    sodium_mg:     float = Field(0.0, ge=0, description="Sodium (mg)")
    potassium_mg:  float = Field(0.0, ge=0, description="Potassium (mg)")
    calcium_mg:    float = Field(0.0, ge=0, description="Calcium (mg)")
    magnesium_mg:  float = Field(0.0, ge=0, description="Magnesium (mg)")
    iron_mg:       float = Field(0.0, ge=0, description="Iron (mg)")
    zinc_mg:       float = Field(0.0, ge=0, description="Zinc (mg)")
    vit_c_mg:      float = Field(0.0, ge=0, description="Vitamin C (mg)")
    vit_b6_mg:     float = Field(0.0, ge=0, description="Vitamin B6 (mg)")
    vit_b12_mcg:   float = Field(0.0, ge=0, description="Vitamin B12 (mcg)")
    vit_d_mcg:     float = Field(0.0, ge=0, description="Vitamin D (mcg)")
    caffeine_mg:   float = Field(0.0, ge=0, description="Caffeine (mg)")
    alcohol_g:     float = Field(0.0, ge=0, description="Alcohol (g)")

    def to_array(self) -> np.ndarray:
        return np.array([getattr(self, f) for f in NUTRIENT_FEATURES], dtype=np.float32)


class Demographics(BaseModel):
    age:            float = Field(..., ge=18, le=110, description="Age in years")
    gender:         int   = Field(..., ge=1, le=2, description="1=Male, 2=Female")
    bmi:            float = Field(..., ge=10, le=80, description="BMI kg/m²")
    waist_cm:       float = Field(..., ge=40, le=200, description="Waist circumference (cm)")
    race_ethnicity: int   = Field(3, ge=1, le=7,
                                  description="NHANES code: 6=Asian (Myanmar default)")
    education:      int   = Field(3, ge=1, le=5, description="1=<9th grade … 5=College+")
    poverty_ratio:  float = Field(2.0, ge=0.1, le=5.0,
                                  description="Income to poverty ratio")
    weight_kg:      Optional[float] = Field(None, ge=20, le=300)
    height_cm:      Optional[float] = Field(None, ge=100, le=250)


class WeeklyLogRequest(BaseModel):
    weekly_log:   List[DailyNutrients] = Field(..., min_items=1, max_items=7)
    demographics: Demographics
    model:        str = Field("transformer",
                              description="'transformer' or 'xgboost' or 'ensemble'")

    @validator("weekly_log")
    def pad_to_seven_days(cls, v):
        """Pad shorter logs by repeating the last day."""
        while len(v) < SEQ_LEN:
            v.append(v[-1])
        return v[:SEQ_LEN]


class SingleDayRequest(BaseModel):
    """Quick prediction from a single day of eating (duplicated to 7 days)."""
    daily_nutrients: DailyNutrients
    demographics:    Demographics
    model:           str = Field("xgboost")


class CuisineLookupRequest(BaseModel):
    dish_name: str = Field(..., description="Dish name (English or Burmese)")


class CuisineSearchRequest(BaseModel):
    query:    Optional[str]  = Field(None, description="Search term")
    category: Optional[str]  = Field(None, description="Filter by category")
    limit:    int            = Field(10, ge=1, le=50)


class AlternativesRequest(BaseModel):
    dish_name:  str  = Field(..., description="Dish to find healthier alternatives for")
    condition:  str  = Field("both",
                             description="'diabetes', 'hypertension', or 'both'")
    n_results:  int  = Field(5, ge=1, le=20)


# ── Response schemas ───────────────────────────────────────────────────────────

class RiskScore(BaseModel):
    probability:  float
    risk_class:   int
    threshold:    float
    risk_level:   str   # Low / Moderate / High
    top_drivers:  List[Dict[str, Any]]


class PredictionResponse(BaseModel):
    model_used:   str
    diabetes:     RiskScore
    hypertension: RiskScore
    advice:       List[str]
    timestamp:    str
    inference_ms: float


class NutritionFacts(BaseModel):
    dish_name:         str
    dish_name_burmese: Optional[str]
    category:          Optional[str]
    serving_size_g:    Optional[float]
    calories_kcal:     Optional[float]
    carbs_g:           Optional[float]
    sugar_g:           Optional[float]
    fiber_g:           Optional[float]
    protein_g:         Optional[float]
    total_fat_g:       Optional[float]
    sat_fat_g:         Optional[float]
    sodium_mg:         Optional[float]
    potassium_mg:      Optional[float]
    glycemic_index:    Optional[float]
    fried_ratio:       Optional[float]
    veg_ratio:         Optional[float]
    notes:             Optional[str]


# ══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def risk_level(prob: float, thresh: float) -> str:
    if prob >= 0.70:     return "High"
    if prob >= thresh:   return "Moderate"
    return "Low"


def generate_advice(dm_prob: float, htn_prob: float,
                    dm_thresh: float, htn_thresh: float,
                    avg_nutrients: dict) -> List[str]:
    """Generate actionable dietary advice based on risk scores and nutrient patterns."""
    advice = []

    # Diabetes-specific
    if dm_prob >= dm_thresh:
        if avg_nutrients.get("sugar_g", 0) > 50:
            advice.append("🍬 Reduce sugar intake — your daily average appears high. "
                          "Replace white rice with brown rice or brown rice + vegetables.")
        if avg_nutrients.get("carbs_g", 0) > 300:
            advice.append("🍚 Lower refined carbohydrate intake. "
                          "Try replacing Mohinga or Shan noodles with tofu or egg-based dishes.")
        if avg_nutrients.get("fiber_g", 0) < 15:
            advice.append("🥦 Increase dietary fiber. Add Pennywort Salad (မြစ်ဆင်းသုပ်) "
                          "or Tomato Salad (ခရမ်းချဉ်သုပ်) to your daily meals.")
        if avg_nutrients.get("alcohol_g", 0) > 10:
            advice.append("🍺 Reduce alcohol consumption — it directly raises blood glucose.")

    # Hypertension-specific
    if htn_prob >= htn_thresh:
        if avg_nutrients.get("sodium_mg", 0) > 2300:
            advice.append("🧂 Reduce sodium — your intake appears above the safe limit "
                          "(2300mg/day). Avoid Ngapi (ငပိ), Balachaung, and excess fish sauce.")
        if avg_nutrients.get("potassium_mg", 0) < 2000:
            advice.append("🍌 Increase potassium — it counteracts sodium's effect on blood pressure. "
                          "Eat more bananas, roselle leaves (ကြက်ပျောရွက်), and long beans.")
        if avg_nutrients.get("sat_fat_g", 0) > 20:
            advice.append("🥩 Reduce saturated fat. Choose steamed fish (ငါးပေါင်း) "
                          "over pork belly (ဝက်သားဟင်း) where possible.")

    # Both high
    if dm_prob >= dm_thresh and htn_prob >= htn_thresh:
        advice.append("⚠️ Both diabetes and hypertension risk are elevated. "
                      "A structured dietary change is strongly recommended. "
                      "Consider consulting a healthcare professional.")

    # General wellness
    if dm_prob < dm_thresh and htn_prob < htn_thresh:
        advice.append("✅ Your current dietary pattern shows low risk for both conditions. "
                      "Maintain a balanced diet with plenty of vegetables and moderate sodium.")

    if not advice:
        advice.append("📋 Continue monitoring your dietary intake and maintain regular meals.")

    return advice


def nutrients_from_daily(d: DailyNutrients) -> dict:
    return {f: getattr(d, f) for f in NUTRIENT_FEATURES}


def avg_nutrients_from_log(weekly_log: List[DailyNutrients]) -> dict:
    keys = NUTRIENT_FEATURES
    sums = {k: 0.0 for k in keys}
    n    = len(weekly_log)
    for day in weekly_log:
        for k in keys:
            sums[k] += getattr(day, k)
    return {k: sums[k] / n for k in keys}


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def predict_transformer(weekly_log: List[DailyNutrients],
                        demographics: Demographics) -> dict:
    if store._transformer is None:
        raise HTTPException(503, "NutrientTransformer not loaded. Run Stage 2 training first.")

    preps  = store._transformer_preps
    thresh = store._transformer_thresh
    nut_imp = preps["nut_imp"]; nut_scl = preps["nut_scl"]
    sta_imp = preps["sta_imp"]; sta_scl = preps["sta_scl"]
    static_cols = preps.get("static_features",
                             ["age","gender","race_ethnicity","bmi","waist_cm","poverty_ratio"])

    # Build sequence (7, 20)
    seq_raw = np.zeros((1, SEQ_LEN, N_NUTRIENTS), dtype=np.float32)
    for d_idx, day in enumerate(weekly_log[:SEQ_LEN]):
        seq_raw[0, d_idx] = day.to_array()

    flat     = seq_raw.reshape(-1, N_NUTRIENTS)
    flat_n   = nut_scl.transform(nut_imp.transform(flat))
    seq_norm = flat_n.reshape(1, SEQ_LEN, N_NUTRIENTS)

    dem_dict = demographics.dict()
    sta_raw  = np.array([[dem_dict.get(f, 0.0) for f in static_cols]], dtype=np.float32)
    sta_norm = sta_scl.transform(sta_imp.transform(sta_raw))

    seq_t = torch.tensor(seq_norm, dtype=torch.float32).to(DEVICE)
    sta_t = torch.tensor(sta_norm, dtype=torch.float32).to(DEVICE)

    with torch.no_grad():
        dm_p, htn_p = store._transformer(seq_t, sta_t)

    # Quick IG attribution (fast, 20 steps)
    def quick_ig(target_idx):
        baseline = torch.zeros_like(seq_t)
        grad_sum = torch.zeros_like(seq_t)
        for alpha in torch.linspace(0, 1, 20):
            interp = (baseline + alpha * (seq_t - baseline)).requires_grad_(True)
            dm_out, htn_out = store._transformer(interp, sta_t)
            out = (dm_out if target_idx == 0 else htn_out).sum()
            out.backward()
            grad_sum = grad_sum + interp.grad
        avg_grads = grad_sum / 20
        attr = ((seq_t - baseline) * avg_grads).detach().cpu().numpy()
        return np.abs(attr[0]).mean(axis=0)   # (20,)

    dm_importance  = quick_ig(0)
    htn_importance = quick_ig(1)

    def top_drivers(importance, n=3):
        idx = np.argsort(importance)[::-1][:n]
        return [{"nutrient": NUTRIENT_FEATURES[i],
                 "attribution": round(float(importance[i]), 5)} for i in idx]

    dm_thresh_val  = thresh.get("diabetes",     0.35)
    htn_thresh_val = thresh.get("hypertension", 0.40)

    return {
        "model_used": "NutrientTransformer",
        "dm_prob":    float(dm_p[0]),
        "htn_prob":   float(htn_p[0]),
        "dm_thresh":  dm_thresh_val,
        "htn_thresh": htn_thresh_val,
        "dm_drivers":  top_drivers(dm_importance),
        "htn_drivers": top_drivers(htn_importance),
    }


def predict_xgboost(weekly_log: List[DailyNutrients],
                    demographics: Demographics) -> dict:
    if store._xgb_dm is None or store._xgb_htn is None:
        raise HTTPException(503, "XGBoost models not loaded. Run Stage 1 training first.")

    avg = avg_nutrients_from_log(weekly_log)
    dem = demographics.dict()
    cal = max(avg.get("calories", 1), 1)

    row = {
        "age":             dem.get("age", 45),
        "gender":          dem.get("gender", 1),
        "race_ethnicity":  dem.get("race_ethnicity", 6),
        "education":       dem.get("education", 3),
        "poverty_ratio":   dem.get("poverty_ratio", 2.0),
        "bmi":             dem.get("bmi", 25.0),
        "waist_cm":        dem.get("waist_cm", 85.0),
        "weight_kg":       dem.get("weight_kg") or dem.get("bmi",25) * ((dem.get("height_cm",165)/100)**2),
        "height_cm":       dem.get("height_cm", 165.0),
        **{f"{k}_avg": v for k, v in avg.items()},
        "carb_pct_cal":    (avg.get("carbs_g",0)*4) / cal,
        "fat_pct_cal":     (avg.get("total_fat_g",0)*9) / cal,
        "protein_pct_cal": (avg.get("protein_g",0)*4) / cal,
        "na_k_ratio":      avg.get("sodium_mg",0) / max(avg.get("potassium_mg",1), 1),
    }

    df = pd.DataFrame([row])
    available_cols = [c for c in XGB_FEATURE_COLS if c in df.columns]
    for c in XGB_FEATURE_COLS:
        if c not in df.columns:
            df[c] = 0.0

    dm_prep  = store._xgb_dm_prep
    htn_prep = store._xgb_htn_prep
    thresh   = store._xgb_thresh or {}

    X_dm  = dm_prep.transform(df[XGB_FEATURE_COLS])
    X_htn = htn_prep.transform(df[XGB_FEATURE_COLS])

    dm_prob  = float(store._xgb_dm.predict_proba(X_dm)[0][1])
    htn_prob = float(store._xgb_htn.predict_proba(X_htn)[0][1])

    dm_thresh_val  = thresh.get("diabetes",     0.35)
    htn_thresh_val = thresh.get("hypertension", 0.40)

    # SHAP feature importance (top 3)
    try:
        import shap
        dm_exp  = shap.TreeExplainer(store._xgb_dm)
        htn_exp = shap.TreeExplainer(store._xgb_htn)
        dm_sv   = dm_exp.shap_values(X_dm)[0]
        htn_sv  = htn_exp.shap_values(X_htn)[0]
        dm_top3  = sorted(zip(XGB_FEATURE_COLS, np.abs(dm_sv).tolist()),
                          key=lambda x: x[1], reverse=True)[:3]
        htn_top3 = sorted(zip(XGB_FEATURE_COLS, np.abs(htn_sv).tolist()),
                          key=lambda x: x[1], reverse=True)[:3]
        dm_drivers  = [{"nutrient": n, "attribution": round(v,5)} for n,v in dm_top3]
        htn_drivers = [{"nutrient": n, "attribution": round(v,5)} for n,v in htn_top3]
    except Exception:
        dm_drivers  = []
        htn_drivers = []

    return {
        "model_used":  "XGBoost",
        "dm_prob":     dm_prob,
        "htn_prob":    htn_prob,
        "dm_thresh":   dm_thresh_val,
        "htn_thresh":  htn_thresh_val,
        "dm_drivers":  dm_drivers,
        "htn_drivers": htn_drivers,
    }


def ensemble_predict(weekly_log, demographics):
    """Average Transformer and XGBoost probabilities."""
    tf_res  = predict_transformer(weekly_log, demographics)
    xgb_res = predict_xgboost(weekly_log, demographics)

    dm_prob  = (tf_res["dm_prob"]  + xgb_res["dm_prob"])  / 2
    htn_prob = (tf_res["htn_prob"] + xgb_res["htn_prob"]) / 2

    return {
        "model_used":  "Ensemble (Transformer + XGBoost)",
        "dm_prob":     dm_prob,
        "htn_prob":    htn_prob,
        "dm_thresh":   tf_res["dm_thresh"],
        "htn_thresh":  tf_res["htn_thresh"],
        "dm_drivers":  tf_res["dm_drivers"],
        "htn_drivers": tf_res["htn_drivers"],
    }


def build_prediction_response(result: dict,
                               weekly_log: List[DailyNutrients],
                               start_t: float) -> PredictionResponse:
    avg = avg_nutrients_from_log(weekly_log)
    advice = generate_advice(
        result["dm_prob"], result["htn_prob"],
        result["dm_thresh"], result["htn_thresh"], avg
    )
    return PredictionResponse(
        model_used=result["model_used"],
        diabetes=RiskScore(
            probability=round(result["dm_prob"], 4),
            risk_class=int(result["dm_prob"] >= result["dm_thresh"]),
            threshold=round(result["dm_thresh"], 4),
            risk_level=risk_level(result["dm_prob"], result["dm_thresh"]),
            top_drivers=result["dm_drivers"],
        ),
        hypertension=RiskScore(
            probability=round(result["htn_prob"], 4),
            risk_class=int(result["htn_prob"] >= result["htn_thresh"]),
            threshold=round(result["htn_thresh"], 4),
            risk_level=risk_level(result["htn_prob"], result["htn_thresh"]),
            top_drivers=result["htn_drivers"],
        ),
        advice=advice,
        timestamp=datetime.now().isoformat(),
        inference_ms=round((time.time() - start_t) * 1000, 1),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  FASTAPI APP
# ══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Diet-Based Risk Prediction API",
    description=(
        "Predicts short-term diabetes and hypertension risk from dietary intake. "
        "Supports Burmese cuisine via myanmar_cuisine_nutrition_full.csv. "
        "Models: NutrientTransformer (deep learning) + XGBoost (baseline). "
        "⚠️ NOT a clinical diagnostic tool."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event():
    store.load_all()


# ══════════════════════════════════════════════════════════════════════════════
#  ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["System"])
def health_check():
    """API health check and model availability status."""
    return {
        "status":      "ok",
        "timestamp":   datetime.now().isoformat(),
        "device":      str(DEVICE),
        "models": {
            "transformer": store._transformer is not None,
            "xgboost":     store._xgb_dm is not None,
            "cuisine_db":  store._cuisine_df is not None and len(store._cuisine_df) > 0,
        },
        "cuisine_dishes": len(store._cuisine_df) if store._cuisine_df is not None else 0,
    }


@app.post("/predict/weekly-log", response_model=PredictionResponse, tags=["Prediction"])
def predict_weekly_log(request: WeeklyLogRequest):
    """
    Predict diabetes and hypertension risk from a 7-day meal log.

    - **weekly_log**: List of 1-7 daily nutrient intake dicts (padded to 7 if shorter)
    - **demographics**: Age, gender, BMI, waist circumference, etc.
    - **model**: 'transformer' (default), 'xgboost', or 'ensemble'

    Returns calibrated probabilities, risk levels, top contributing nutrients,
    and personalised dietary advice.
    """
    start_t = time.time()

    model_key = request.model.lower()
    if model_key == "transformer":
        result = predict_transformer(request.weekly_log, request.demographics)
    elif model_key == "xgboost":
        result = predict_xgboost(request.weekly_log, request.demographics)
    elif model_key == "ensemble":
        result = ensemble_predict(request.weekly_log, request.demographics)
    else:
        raise HTTPException(400, f"Unknown model '{request.model}'. "
                                  "Choose 'transformer', 'xgboost', or 'ensemble'.")

    return build_prediction_response(result, request.weekly_log, start_t)


@app.post("/predict/single-day", response_model=PredictionResponse, tags=["Prediction"])
def predict_single_day(request: SingleDayRequest):
    """
    Quick risk prediction from a single day's nutrition (replicated to 7 days).
    Useful for fast screening without a full weekly log.
    """
    start_t = time.time()
    weekly_log = [request.daily_nutrients] * SEQ_LEN

    model_key = request.model.lower()
    if model_key == "transformer":
        result = predict_transformer(weekly_log, request.demographics)
    else:
        result = predict_xgboost(weekly_log, request.demographics)

    return build_prediction_response(result, weekly_log, start_t)


@app.post("/cuisine/lookup", response_model=NutritionFacts, tags=["Cuisine"])
def cuisine_lookup(request: CuisineLookupRequest):
    """
    Look up nutritional facts for a dish by exact name (English or Burmese).
    Returns full macro/micronutrient profile for use in meal logging.
    """
    if store._cuisine_df is None or len(store._cuisine_df) == 0:
        raise HTTPException(503, "Cuisine database not loaded.")

    query = request.dish_name.strip().lower()
    df    = store._cuisine_df

    # Exact match first
    mask = df["dish_name"].str.lower().str.strip() == query
    if not mask.any() and "dish_name_burmese" in df.columns:
        mask = df["dish_name_burmese"].str.strip() == request.dish_name.strip()

    if not mask.any():
        # Fuzzy: contains
        mask = df["dish_name"].str.lower().str.contains(query, na=False)

    if not mask.any():
        raise HTTPException(404, f"Dish '{request.dish_name}' not found. "
                                  "Try /cuisine/search to find similar dishes.")

    row = df[mask].iloc[0].to_dict()
    return NutritionFacts(**{k: row.get(k) for k in NutritionFacts.__fields__})


@app.post("/cuisine/search", tags=["Cuisine"])
def cuisine_search(request: CuisineSearchRequest):
    """
    Search dishes by name keyword and/or category.
    Returns a list of matching dishes with key nutritional info.
    """
    if store._cuisine_df is None or len(store._cuisine_df) == 0:
        raise HTTPException(503, "Cuisine database not loaded.")

    df = store._cuisine_df.copy()

    if request.category:
        df = df[df["category"].str.lower() == request.category.lower()]

    if request.query:
        q    = request.query.lower()
        mask = (df["dish_name"].str.lower().str.contains(q, na=False) |
                df.get("dish_name_burmese", pd.Series([""])).str.contains(
                    request.query, na=False) |
                df.get("notes", pd.Series([""])).str.lower().str.contains(q, na=False))
        df = df[mask]

    df = df.head(request.limit)
    cols = ["dish_name", "dish_name_burmese", "category",
            "calories_kcal", "carbs_g", "protein_g", "sodium_mg",
            "glycemic_index", "fried_ratio", "notes"]
    cols = [c for c in cols if c in df.columns]
    return df[cols].fillna("").to_dict(orient="records")


@app.get("/cuisine/categories", tags=["Cuisine"])
def cuisine_categories():
    """List all available dish categories and dish counts."""
    if store._cuisine_df is None or len(store._cuisine_df) == 0:
        raise HTTPException(503, "Cuisine database not loaded.")
    counts = store._cuisine_df["category"].value_counts().to_dict()
    return {
        "total_dishes": len(store._cuisine_df),
        "categories":   counts,
    }


@app.post("/recommend/alternatives", tags=["Recommendations"])
def recommend_alternatives(request: AlternativesRequest):
    """
    Given a dish name, return healthier alternatives from the cuisine database
    optimised for reducing diabetes or hypertension risk.

    Scoring logic:
    - diabetes   : lower sugar, lower GI, higher fiber
    - hypertension: lower sodium, higher potassium
    - both       : combined score
    """
    if store._cuisine_df is None or len(store._cuisine_df) == 0:
        raise HTTPException(503, "Cuisine database not loaded.")

    df = store._cuisine_df.copy()
    query = request.dish_name.strip().lower()
    mask  = df["dish_name"].str.lower().str.strip() == query
    if not mask.any():
        raise HTTPException(404, f"Dish '{request.dish_name}' not found.")

    source    = df[mask].iloc[0]
    same_cat  = df["category"] == source["category"]

    # Exclude the dish itself
    candidates = df[same_cat & ~mask].copy()
    if len(candidates) == 0:
        candidates = df[~mask].copy()

    # Normalise scoring columns to 0-1
    def norm_col(col):
        if col not in candidates.columns:
            return pd.Series(0.0, index=candidates.index)
        mn, mx = candidates[col].min(), candidates[col].max()
        if mx == mn:
            return pd.Series(0.5, index=candidates.index)
        return (candidates[col] - mn) / (mx - mn)

    cond = request.condition.lower()
    if cond == "diabetes":
        # Lower sugar, lower GI, higher fiber → better
        candidates["score"] = (
            (1 - norm_col("sugar_g"))      * 0.35 +
            (1 - norm_col("glycemic_index")) * 0.35 +
            norm_col("fiber_g")              * 0.20 +
            (1 - norm_col("fried_ratio"))    * 0.10
        )
    elif cond == "hypertension":
        # Lower sodium, higher potassium → better
        candidates["score"] = (
            (1 - norm_col("sodium_mg"))    * 0.45 +
            norm_col("potassium_mg")       * 0.35 +
            (1 - norm_col("sat_fat_g"))    * 0.10 +
            norm_col("veg_ratio")          * 0.10
        )
    else:  # both
        candidates["score"] = (
            (1 - norm_col("sugar_g"))        * 0.20 +
            (1 - norm_col("glycemic_index"))  * 0.20 +
            (1 - norm_col("sodium_mg"))       * 0.25 +
            norm_col("potassium_mg")          * 0.15 +
            norm_col("fiber_g")               * 0.10 +
            norm_col("veg_ratio")             * 0.05 +
            (1 - norm_col("fried_ratio"))     * 0.05
        )

    top = candidates.nlargest(request.n_results, "score")
    cols = ["dish_name","dish_name_burmese","category","calories_kcal",
            "sugar_g","sodium_mg","fiber_g","glycemic_index","veg_ratio","notes","score"]
    cols = [c for c in cols if c in top.columns]

    return {
        "original_dish": request.dish_name,
        "optimised_for": request.condition,
        "alternatives":  top[cols].round(3).fillna("").to_dict(orient="records"),
    }


@app.get("/model/info", tags=["System"])
def model_info():
    """Return the model card and training details."""
    if store._model_card:
        return store._model_card
    return {
        "message": "Model card not found. Train the models first.",
        "transformer_ready": store._transformer is not None,
        "xgboost_ready":     store._xgb_dm is not None,
    }


@app.post("/cuisine/to-nutrients", tags=["Cuisine"])
def dishes_to_daily_nutrients(dish_names: List[str]):
    """
    Convert a list of dish names eaten in one day into a DailyNutrients object
    (summed totals, scaled by serving size).
    Useful for the meal logging interface.
    """
    if store._cuisine_df is None:
        raise HTTPException(503, "Cuisine database not loaded.")

    df         = store._cuisine_df
    totals     = {f: 0.0 for f in NUTRIENT_FEATURES}
    not_found  = []

    # Cuisine CSV column → NUTRIENT_FEATURES name mapping
    csv_to_feat = {
        "calories_kcal":    "calories",
        "protein_g":        "protein_g",
        "carbs_g":          "carbs_g",
        "sugar_g":          "sugar_g",
        "fiber_g":          "fiber_g",
        "total_fat_g":      "total_fat_g",
        "sat_fat_g":        "sat_fat_g",
        "cholesterol_mg":   "cholesterol_mg",
        "sodium_mg":        "sodium_mg",
        "potassium_mg":     "potassium_mg",
        "calcium_mg":       "calcium_mg",
        "magnesium_mg":     "magnesium_mg",
        "iron_mg":          "iron_mg",
        "zinc_mg":          "zinc_mg",
        "vit_c_mg":         "vit_c_mg",
        "vit_b6_mg":        "vit_b6_mg",
        "vit_b12_mcg":      "vit_b12_mcg",
        "vit_d_mcg":        "vit_d_mcg",
        "caffeine_mg":      "caffeine_mg",
        "alcohol_g":        "alcohol_g",
    }

    matched = []
    for dish in dish_names:
        row = df[df["dish_name"].str.lower() == dish.lower()]
        if row.empty:
            not_found.append(dish)
            continue
        r = row.iloc[0]
        matched.append(dish)
        for csv_col, feat in csv_to_feat.items():
            if csv_col in r and pd.notna(r[csv_col]):
                totals[feat] += float(r[csv_col])

    return {
        "matched_dishes":  matched,
        "not_found":       not_found,
        "daily_nutrients": totals,
        "note": "Values are summed across all matched dishes for one meal day.",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api_main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        workers=1,
    )