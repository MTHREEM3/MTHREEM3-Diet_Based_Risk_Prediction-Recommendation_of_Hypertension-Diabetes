"""
api_main.py - Diet-based diabetes / hypertension screening API   (v4 - runs on the v2 pipeline)
================================================================================================
Run (from the project folder, with dr_core.py and dr_model.py next to this file):
    uvicorn api_main:app --host 0.0.0.0 --port 8000 --reload
Docs:
    http://localhost:8000/docs

Needs the files written by:  train_baselines.py, train_transformer.py, compare_models.py
(compare_models.py writes outputs_v2/models/final_config.json + calibration_all.pkl).

How models are chosen
---------------------
* "model": "auto" (default) uses final_config.json: for each disease the servable model with the
  highest VALIDATION AUC (they can differ, e.g. XGBoost for diabetes, transformer for hypertension).
* Force one by name: xgb_extended | xgb_static_diet | lr_static_diet | mlp_static_diet | transformer_v2.
  The old names still work: "xgboost" -> best XGBoost, "transformer_original"/"transformer_balanced"
  -> transformer_v2.
* The API starts with whatever it finds and reports what is missing at /health.

Important
---------
* Probabilities are CALIBRATED to the NHANES (US) data the models were trained on (isotonic
  regression on a held-out validation set).  Prevalence in Myanmar can differ, so treat them as
  screening estimates, not personal risk.  "screening_positive" means "worth an HbA1c / blood
  pressure check", not "has the disease".
* Nutrients you do not send are left blank (null) and filled with the TRAINING median + the
  `diet_missing` flag - never treated as zero.  The cuisine table has no cholesterol, B6, B12,
  vitamin D, caffeine or alcohol, so meal logs built from it always leave those blank.
* The model was trained on full-day intake.  Log everything eaten and drunk, or the totals will look
  like starvation and the estimate will be unreliable.
* The 7-day pattern inside the transformer is simulated around the weekly average (NHANES has no
  7-day diaries); the weekly average is the real signal.
"""

import glob
import json
import math
import os
import time
import warnings
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, create_model

from env_loader import load_dotenv
load_dotenv()                       # read .env before modules that snapshot env vars

# Default the served run to the chosen final models (v3 "optimpute"). An explicit
# DR_OUT in .env / the environment still wins; fall back if the folder is absent.
if not os.environ.get("DR_OUT"):
    _optimpute = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs_v3_optimpute")
    if os.path.isdir(os.path.join(_optimpute, "models")):
        os.environ["DR_OUT"] = _optimpute

import dr_core as C
import dr_model as M
import db
import auth
import i18n as L
import recommender as R

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = ("diabetes", "hypertension")
TASK_Y = {"diabetes": "y_dm", "hypertension": "y_htn"}
WEB_DIR = os.path.join(C.PROJECT_DIR, "web")
DISCLAIMER = ("Screening aid only, not a diagnosis. A positive result means a blood-sugar (HbA1c) or "
              "blood-pressure check is worthwhile. Please see a clinician for any health decision.")

# Which model answers when the client sends "model": "auto".
# The v2 comparison found every diet model statistically tied, so the default is chosen on
# purpose (simple inputs, SHAP explanations) instead of by a 0.001 validation-AUC difference.
# Set a value to None to use the best-by-validation model from final_config.json instead.
DEFAULT_MODEL = {"diabetes": "xgb_static_diet", "hypertension": "xgb_static_diet"}

# names the old UI/clients may still send -> v2 model names (first one available wins)
ALIASES = {
    "xgboost": ["xgb_extended", "xgb_static_diet"],
    "logistic": ["lr_static_diet"],
    "transformer": ["transformer_v2"],
    "transformer_original": ["transformer_v2"],
    "transformer_balanced": ["transformer_v2"],
}

# cuisine-table column -> model nutrient (only these exist in the cuisine CSV)
CUISINE_TO_NUTRIENT = {
    "calories_kcal": "calories", "protein_g": "protein_g", "carbs_g": "carbs_g", "sugar_g": "sugar_g",
    "fiber_g": "fiber_g", "total_fat_g": "total_fat_g", "sat_fat_g": "sat_fat_g",
    "sodium_mg": "sodium_mg", "potassium_mg": "potassium_mg", "calcium_mg": "calcium_mg",
    "magnesium_mg": "magnesium_mg", "iron_mg": "iron_mg", "zinc_mg": "zinc_mg", "vit_c_mg": "vit_c_mg",
}

# Display metadata for the UI (units and friendly labels).
NUTRIENT_META = {
    "calories": ("Calories", "kcal"), "protein_g": ("Protein", "g"), "carbs_g": ("Carbohydrate", "g"),
    "sugar_g": ("Sugar", "g"), "fiber_g": ("Fibre", "g"), "total_fat_g": ("Total fat", "g"),
    "sat_fat_g": ("Saturated fat", "g"), "cholesterol_mg": ("Cholesterol", "mg"),
    "sodium_mg": ("Sodium", "mg"), "potassium_mg": ("Potassium", "mg"),
    "calcium_mg": ("Calcium", "mg"), "magnesium_mg": ("Magnesium", "mg"),
    "iron_mg": ("Iron", "mg"), "zinc_mg": ("Zinc", "mg"), "vit_c_mg": ("Vitamin C", "mg"),
    "vit_b6_mg": ("Vitamin B6", "mg"), "vit_b12_mcg": ("Vitamin B12", "µg"),
    "vit_d_mcg": ("Vitamin D", "µg"), "caffeine_mg": ("Caffeine", "mg"),
    "alcohol_g": ("Alcohol", "g"),
}
STATIC_FEATURES = ["age", "gender", "race_ethnicity", "bmi", "waist_cm", "poverty_ratio"]


# ══════════════════════════════════════════════════════════════════════════════
#  STATE
# ══════════════════════════════════════════════════════════════════════════════
class Store:
    transformer: Optional[dict] = None          # model, prep, cfg
    tab: Dict[str, dict] = {}                   # name -> kind, models{task}, explainers{task}
    prep_tab: Optional[C.Preprocessor] = None
    cal: Dict[str, dict] = {}                   # name -> task -> {isotonic, threshold}
    final: Optional[dict] = None
    cuisine: Optional[pd.DataFrame] = None
    problems: List[str] = []


S = Store()


def find_candidates(pattern: str) -> List[str]:
    dirs = [os.getcwd(), C.PROJECT_DIR] + [os.path.join(C.PROJECT_DIR, s)
                                           for s in ("data", "data/processed", "outputs")]
    hits = set()
    for d in dirs:
        hits.update(glob.glob(os.path.join(d, pattern)))
    return sorted(hits, key=os.path.getmtime, reverse=True)


def load_cuisine_table() -> tuple:
    """Find and read the Myanmar cuisine table (.xlsx or .csv)."""
    patterns = (
        "merged_myanmar_food_dataset*.xlsx",
        "myanmar_cuisine*.xlsx",
        "*myanmar*food*.xlsx",
        "merged_myanmar_food_dataset*.csv",
        "myanmar_cuisine*.csv",
    )
    for pattern in patterns:
        hits = find_candidates(pattern)
        if not hits:
            continue
        path = hits[0]
        if path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)
        if "dish_name" not in df.columns:
            continue
        df["_en"] = df["dish_name"].astype(str).str.lower().str.strip()
        return df, path
    return None, None


def load_all():
    S.transformer, S.tab, S.prep_tab, S.cal, S.final = None, {}, None, {}, None
    S.cuisine, S.problems = None, []
    mdir = C.DIRS["models"]
    print(f"Loading models from {mdir} ...")

    # calibrators + thresholds + model choice (written by compare_models.py)
    p = os.path.join(mdir, "calibration_all.pkl")
    if os.path.exists(p):
        S.cal = joblib.load(p)
    else:
        S.problems.append("calibration_all.pkl missing - run compare_models.py")
    p = os.path.join(mdir, "final_config.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            S.final = json.load(f)
        print(f"  final_config.json <- {p}")
    else:
        S.problems.append("final_config.json missing - run compare_models.py; using default model order")

    # transformer v2
    try:
        model, ck = M.load_checkpoint(os.path.join(mdir, "transformer_v2.pt"), DEVICE)
        prep = C.Preprocessor.load(os.path.join(mdir, "transformer_v2_prep.pkl"))
        S.transformer = dict(model=model, prep=prep, cfg=ck["cfg"])
        if "transformer_v2" not in S.cal:                      # fall back to its own calibrators
            own = os.path.join(mdir, "transformer_v2_calib.pkl")
            if os.path.exists(own):
                old = joblib.load(own)
                S.cal["transformer_v2"] = {t: {"isotonic": old[t]["isotonic"],
                                               "threshold": old[t]["threshold"]} for t in TASKS}
        print("  loaded transformer_v2")
    except FileNotFoundError:
        S.problems.append("transformer_v2: files not found - run train_transformer.py")
        print("  [skip] transformer_v2: files not found")
    except Exception as e:                                       # keep the API alive
        S.problems.append(f"transformer_v2: {type(e).__name__}: {e}")
        print(f"  [error] transformer_v2: {type(e).__name__}: {e}")

    # tabular models (logistic regression / MLP / XGBoost)
    try:
        S.prep_tab = C.Preprocessor.load(os.path.join(mdir, "baseline_prep.pkl"))
    except FileNotFoundError:
        S.problems.append("baseline_prep.pkl missing - run train_baselines.py")
    try:
        import shap
    except Exception:
        shap = None
    if S.prep_tab is not None:
        for name, kind in C.TABULAR_MODELS.items():
            mods = {}
            for task in TASKS:
                f = os.path.join(mdir, f"{name}_{TASK_Y[task]}.pkl")
                if os.path.exists(f):
                    mods[task] = joblib.load(f)
            if len(mods) < 2:
                continue
            expl = {}
            if shap is not None and name.startswith("xgb"):
                for task, m in mods.items():
                    try:
                        expl[task] = shap.TreeExplainer(m)
                    except Exception:
                        pass
            S.tab[name] = dict(kind=kind, models=mods, explainers=expl)
            print(f"  loaded {name}")

    try:
        S.cuisine, cuisine_path = load_cuisine_table()
    except Exception as e:
        S.cuisine, cuisine_path = None, None
        S.problems.append(f"cuisine table could not be read: {type(e).__name__}: {e}")
    if S.cuisine is not None:
        print(f"  cuisine table: {len(S.cuisine):,} dishes <- {cuisine_path}")
    else:
        S.problems.append("cuisine table not found (myanmar_cuisine*.csv / merged_myanmar_food_dataset*.xlsx)")
    print("Ready.")


@asynccontextmanager
async def lifespan(app):
    load_all()
    yield


# ══════════════════════════════════════════════════════════════════════════════
#  SCHEMAS  (written to work with pydantic v1 and v2)
# ══════════════════════════════════════════════════════════════════════════════
DailyNutrients = create_model(
    "DailyNutrients",
    **{f: (Optional[float], Field(None, ge=0)) for f in C.NUTRIENTS})


class Demographics(BaseModel):
    age: float = Field(..., ge=18, le=110, description="years")
    gender: int = Field(..., ge=1, le=2, description="1 = male, 2 = female")
    bmi: float = Field(..., ge=10, le=80)
    waist_cm: float = Field(..., ge=40, le=200)
    race_ethnicity: int = Field(6, ge=1, le=7, description="NHANES code; 6 = Asian (default)")
    education: int = Field(3, ge=1, le=5)
    poverty_ratio: float = Field(2.0, ge=0, le=5)
    weight_kg: Optional[float] = Field(None, ge=20, le=300)
    height_cm: Optional[float] = Field(None, ge=100, le=250)


class WeeklyRequest(BaseModel):
    weekly_log: List[DailyNutrients]
    demographics: Demographics
    model: str = Field("auto", description="auto | xgboost | transformer | or an exact model name")
    lang: str = Field("en", description="en | my")


class SingleDayRequest(BaseModel):
    daily_nutrients: DailyNutrients
    demographics: Demographics
    model: str = "auto"
    lang: str = Field("en", description="en | my")


class TaskResult(BaseModel):
    engine: str
    probability: float
    threshold: float
    high_threshold: Optional[float] = None
    screening_positive: bool
    risk_level: str
    risk_level_label: str = ""
    method: str
    top_drivers: List[Dict[str, Any]]


class PredictResponse(BaseModel):
    diabetes: TaskResult
    hypertension: TaskResult
    advice: List[str]
    notes: List[str]
    diet_check: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []
    swaps: List[Dict[str, Any]] = []
    history_id: Optional[int] = None
    disclaimer: str
    timestamp: str
    inference_ms: float


class DishItem(BaseModel):
    name: str
    servings: float = Field(1.0, gt=0, le=10)


class DishDay(BaseModel):
    dishes: List[DishItem]


class MealLogRequest(BaseModel):
    weekly_log: List[DishDay]
    demographics: Demographics
    model: str = Field("auto", description="auto | xgboost | transformer | or an exact model name")
    lang: str = Field("en", description="en | my")


class SearchRequest(BaseModel):
    query: Optional[str] = None
    category: Optional[str] = None
    limit: int = Field(10, ge=1, le=50)


class LookupRequest(BaseModel):
    dish_name: str


class AlternativesRequest(BaseModel):
    dish_name: str
    condition: str = Field("both", description="diabetes | hypertension | both")
    n_results: int = Field(5, ge=1, le=20)
    lang: str = Field("en", description="en | my")


class RegisterRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=8, max_length=128)
    full_name: str = Field("", max_length=120)
    language: str = Field("en", description="en | my")


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)


class LanguageRequest(BaseModel):
    language: str = Field(..., description="en | my")


def to_dict(m):
    return m.model_dump() if hasattr(m, "model_dump") else m.dict()


# ══════════════════════════════════════════════════════════════════════════════
#  INFERENCE
# ══════════════════════════════════════════════════════════════════════════════
def weekly_matrix(days: List[dict]) -> np.ndarray:
    """(7, 20) in raw units.  Missing -> NaN.  Fewer than 7 days: the logged days are cycled."""
    rows = []
    for i in range(C.SEQ_LEN):
        d = days[i % len(days)]
        rows.append([np.nan if d.get(f) is None else float(d[f]) for f in C.NUTRIENTS])
    return np.array(rows, dtype=np.float64)


def available(task: str) -> List[str]:
    out = [n for n in S.tab if task in S.cal.get(n, {})]
    if S.transformer is not None and task in S.cal.get("transformer_v2", {}):
        out.append("transformer_v2")
    return out


def pick_engine(requested: str, task: str) -> str:
    avail = available(task)
    if not avail:
        raise HTTPException(503, "No model is loaded. Train the models, run compare_models.py, "
                                 "and check /health.")
    if requested and requested != "auto":
        if requested in avail:
            return requested
        for cand in ALIASES.get(requested, []):
            if cand in avail:
                return cand
        raise HTTPException(400, f"Model '{requested}' is not available for {task}. Available: {avail}")
    if DEFAULT_MODEL.get(task) in avail:
        return DEFAULT_MODEL[task]
    chosen = (S.final or {}).get(task, {}).get("model")
    if chosen in avail:
        return chosen
    for key in ("xgb_extended", "xgb_static_diet", "transformer_v2", "lr_static_diet"):
        if key in avail:
            return key
    return avail[0]


def risk_level(p: float, thr: float, high: Optional[float] = None) -> str:
    """Low < alert threshold (Youden) <= Elevated < high threshold (90% specificity) <= High."""
    if p < thr:
        return "Low"
    if high is None:                                   # older artefacts without a high threshold
        high = thr + (1.0 - thr) / 2.0
    return "Elevated" if p < max(high, thr + 0.02) else "High"


def effect(v: float) -> str:
    return "raises risk" if v > 0 else "lowers risk"


def nan_mean_columns(weekly: np.ndarray) -> Dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {n: float(np.nanmean(weekly[:, j])) for j, n in enumerate(C.NUTRIENTS)}


def person_frame(weekly: np.ndarray, demo: dict) -> pd.DataFrame:
    """One-row frame with the same columns as the training CSV (+ diet_missing)."""
    avg = nan_mean_columns(weekly)
    row = {k: (np.nan if demo.get(k) is None else float(demo[k]))
           for k in ("age", "gender", "race_ethnicity", "education", "poverty_ratio",
                     "bmi", "waist_cm", "weight_kg", "height_cm")}
    for n, v in avg.items():
        row[f"{n}_avg"] = v
    cal = avg["calories"]
    ok = not math.isnan(cal) and cal > 0
    row["carb_pct_cal"] = avg["carbs_g"] * 4 / cal if ok else np.nan
    row["fat_pct_cal"] = avg["total_fat_g"] * 9 / cal if ok else np.nan
    row["protein_pct_cal"] = avg["protein_g"] * 4 / cal if ok else np.nan
    pot = avg["potassium_mg"]
    row["na_k_ratio"] = avg["sodium_mg"] / pot if (not math.isnan(pot) and pot > 0) else np.nan
    # When the models were trained only on people WITH a diet record (C.DROP_NO_DIET), this flag
    # is constant 0 in training.  Sending 1 would feed the networks an input they never learned
    # (random weights), so it stays 0; missing nutrients are median-imputed and reported in notes.
    row["diet_missing"] = 0 if C.DROP_NO_DIET else int(any(math.isnan(v) for v in avg.values()))
    return pd.DataFrame([row])


def calibrate(name: str, task: str, raw: float) -> float:
    return float(S.cal[name][task]["isotonic"].predict([raw])[0])


def score_tabular(name: str, task: str, df_row: pd.DataFrame):
    b = S.tab[name]
    X, feats = S.prep_tab.tabular(df_row, b["kind"])
    model = b["models"][task]
    raw = float(model.predict_proba(X)[0, 1])
    drivers, method = [], "calibrated probability"
    try:
        if task in b["explainers"]:
            sv = b["explainers"][task].shap_values(X)
            sv = np.asarray(sv[-1] if isinstance(sv, list) else sv).reshape(-1)
            method = "SHAP (log-odds)"
        elif name.startswith("lr"):
            sv = model.coef_[0] * X[0]
            method = "coefficient x value (log-odds)"
        else:
            sv = None
        if sv is not None:
            for i in np.argsort(-np.abs(sv))[:3]:
                drivers.append({"feature": feats[i], "contribution": round(float(sv[i]), 4),
                                "effect": effect(sv[i])})
    except Exception:
        drivers = []
    return calibrate(name, task, raw), drivers, method


def score_transformer(task: str, weekly: np.ndarray, df_row: pd.DataFrame):
    b = S.transformer
    prep, model = b["prep"], b["model"]
    week = C.fill_week(weekly, prep.nut_median)                 # NaN -> mean of other days / median
    seq = prep.scale_nutrients(week[None])                      # (1, 7, 20)
    sta = prep.static(df_row)
    d, h = M.predict_logits(model, seq, sta, DEVICE)
    raw = float(M.sigmoid((d if task == "diabetes" else h))[0])
    attr = M.integrated_gradients(model, seq, sta, task, steps=24, device=DEVICE)[0].sum(axis=0)
    never = np.isnan(weekly).all(axis=0)
    attr = np.where(never, 0.0, attr)                           # a blank nutrient cannot be a driver
    drivers = [{"feature": C.NUTRIENTS[i], "contribution": round(float(attr[i]), 4),
                "effect": effect(attr[i])} for i in np.argsort(-np.abs(attr))[:3]]
    return calibrate("transformer_v2", task, raw), drivers, \
        "Integrated Gradients (logit vs an average diet)"


def build_advice(lang: str, avg: dict, dm_pos: bool, htn_pos: bool) -> List[str]:
    return L.advice(lang, avg, dm_pos, htn_pos)


def diet_check(lang: str, avg: dict) -> List[dict]:
    return L.diet_check(lang, avg)


def run_prediction(days: List[dict], demo: dict, requested: str, *, lang: str = "en",
                   eaten: Optional[List[str]] = None, user: Optional[dict] = None,
                   mode: str = "nutrients", weekly_log: Optional[list] = None) -> PredictResponse:
    t0 = time.time()
    lang = L.normalize(lang)
    if not 1 <= len(days) <= C.SEQ_LEN:
        raise HTTPException(422, "weekly_log must contain between 1 and 7 days.")
    if demo.get("weight_kg") is None and demo.get("height_cm"):
        demo["weight_kg"] = demo["bmi"] * (demo["height_cm"] / 100.0) ** 2

    weekly = weekly_matrix(days)
    notes: List[str] = []
    given = int(np.sum(~np.isnan(weekly).all(axis=0)))
    if given < len(C.NUTRIENTS):
        key = "imputed" if C.DROP_NO_DIET else "imputed_flagged"
        notes.append(L.note(lang, key, given=given, total=len(C.NUTRIENTS)))
    if len(days) < C.SEQ_LEN:
        notes.append(L.note(lang, "days_repeated", n=len(days)))
    avg = nan_mean_columns(weekly)
    cal = avg["calories"]
    if not math.isnan(cal) and (cal < 1000 or cal > 5000):
        notes.append(L.note(lang, "intake_unusual", v=cal))

    df_row = person_frame(weekly, demo)
    results = {}
    for task in TASKS:
        engine = pick_engine(requested, task)
        if engine == "transformer_v2":
            prob, drivers, method = score_transformer(task, weekly, df_row)
        else:
            prob, drivers, method = score_tabular(engine, task, df_row)
        thr = float(S.cal[engine][task]["threshold"])
        high = S.cal[engine][task].get("high_threshold")
        level = risk_level(prob, thr, high)
        results[task] = TaskResult(
            engine=engine, probability=round(prob, 4), threshold=round(thr, 4),
            high_threshold=None if high is None else round(max(float(high), thr + 0.02), 4),
            screening_positive=bool(prob >= thr), risk_level=level,
            risk_level_label=L.risk_label(lang, level), method=method, top_drivers=drivers)
    dm_pos = results["diabetes"].screening_positive
    htn_pos = results["hypertension"].screening_positive
    dc = diet_check(lang, avg)
    advice = build_advice(lang, avg, dm_pos, htn_pos)

    recommendations: List[dict] = []
    swaps: List[dict] = []
    if S.cuisine is not None and not S.cuisine.empty:
        user_key = (str(user["id"]) if user else
                    f"{demo.get('age')}-{demo.get('gender')}-{demo.get('bmi')}-{demo.get('waist_cm')}")
        res_dict = {t: to_dict(results[t]) for t in TASKS}
        try:
            recommendations = R.recommend(
                S.cuisine, avg=avg, diet_items=dc, results=res_dict, eaten=eaten,
                lang=lang, user_key=user_key, dm_pos=dm_pos, htn_pos=htn_pos, n=6)
            swaps = R.suggest_swaps(
                S.cuisine, eaten=eaten, avg=avg, diet_items=dc, results=res_dict,
                lang=lang, user_key=user_key, dm_pos=dm_pos, htn_pos=htn_pos, n=3)
        except Exception as exc:                        # noqa: BLE001 - never fail a prediction
            notes.append(f"Recommendations unavailable: {type(exc).__name__}")

    result = PredictResponse(
        diabetes=results["diabetes"], hypertension=results["hypertension"],
        advice=advice, notes=notes, diet_check=dc, recommendations=recommendations,
        swaps=swaps, disclaimer=DISCLAIMER,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        inference_ms=round((time.time() - t0) * 1000, 1))

    if user:
        try:
            payload = result.model_dump() if hasattr(result, "model_dump") else result.dict()
            result.history_id = db.add_screening(
                int(user["id"]), mode=mode, model=requested, language=lang,
                demographics=demo, daily_nutrients=days, weekly_log=weekly_log,
                response=payload, recommendations=recommendations,
                inference_ms=result.inference_ms)
            result.notes.append(L.note(lang, "saved"))
        except db.DBUnavailable as exc:
            result.notes.append(f"History not saved: {exc}")
    return result


# ══════════════════════════════════════════════════════════════════════════════
#  CUISINE HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def need_cuisine() -> pd.DataFrame:
    if S.cuisine is None or S.cuisine.empty:
        raise HTTPException(503, "Cuisine table not loaded (myanmar_cuisine*.csv not found).")
    return S.cuisine


def find_dish(name: str) -> Optional[pd.Series]:
    df = need_cuisine()
    q = name.strip().lower()
    hit = df[df["_en"] == q]
    if hit.empty and "dish_name_burmese" in df.columns:
        hit = df[df["dish_name_burmese"].astype(str).str.strip() == name.strip()]
    if hit.empty:
        hit = df[df["_en"].str.contains(q, regex=False, na=False)]
    return None if hit.empty else hit.iloc[0]


def clean_records(df: pd.DataFrame) -> List[dict]:
    return df.astype(object).where(df.notnull(), None).to_dict(orient="records")


# ══════════════════════════════════════════════════════════════════════════════
#  APP
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(title="Diet-based diabetes / hypertension screening API", version="4.0.0",
              description=DISCLAIMER, lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.add_middleware(GZipMiddleware, minimum_size=1024)

if os.path.isdir(WEB_DIR):
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


@app.get("/", include_in_schema=False)
def webapp():
    index = os.path.join(WEB_DIR, "index.html")
    if os.path.isfile(index):
        return FileResponse(index)
    return {"message": "Diet risk API is running. Open /docs for the API."}


@app.get("/health", tags=["System"])
def health():
    return {
        "status": "ok" if any(available(t) for t in TASKS) else "no models loaded",
        "device": DEVICE,
        "available_models": {t: available(t) for t in TASKS},
        "default_model": {t: (pick_engine("auto", t) if available(t) else None) for t in TASKS},
        "cuisine_dishes": 0 if S.cuisine is None else int(len(S.cuisine)),
        "database": db.status(),
        "languages": list(L.LANGUAGES),
        "problems": S.problems,
    }


@app.get("/model/info", tags=["System"])
def model_info():
    card = os.path.join(C.DIRS["models"], "transformer_v2_card.json")
    return {"final_config": S.final,
            "loaded_transformer": S.transformer is not None,
            "loaded_tabular": list(S.tab.keys()),
            "transformer_card": (json.load(open(card, encoding="utf-8"))
                                 if os.path.exists(card) else None)}


@app.get("/meta", tags=["System"])
def meta():
    """Everything the UI needs to render the forms."""
    return {
        "nutrients": [{"key": k, "label": NUTRIENT_META.get(k, (k, ""))[0],
                       "unit": NUTRIENT_META.get(k, (k, ""))[1]}
                      for k in C.NUTRIENTS],
        "static_features": STATIC_FEATURES,
        "seq_len": C.SEQ_LEN,
        "cuisine_available": S.cuisine is not None,
        "available_models": {t: available(t) for t in TASKS},
        "disclaimer": DISCLAIMER,
        "languages": list(L.LANGUAGES),
        "database": db.status(),
    }


# ══════════════════════════════════════════════════════════════════════════════
#  AUTH  (sign up / sign in / profile / language)
# ══════════════════════════════════════════════════════════════════════════════
def _valid_email(email: str) -> bool:
    email = (email or "").strip()
    return "@" in email and "." in email.rsplit("@", 1)[-1] and " " not in email


@app.post("/auth/register", tags=["Account"])
def auth_register(req: RegisterRequest):
    """Create an account and return a bearer token."""
    email = req.email.strip().lower()
    if not _valid_email(email):
        raise HTTPException(422, "Please enter a valid email address.")
    try:
        user_id = db.create_user(email, req.full_name, auth.hash_password(req.password),
                                 language=req.language)
    except db.DuplicateEmail:
        raise HTTPException(409, "An account with this email already exists. Try signing in.")
    except db.DBUnavailable as exc:
        raise HTTPException(503, f"Account service unavailable: {exc}")
    row = db.get_user_by_id(user_id)
    db.touch_last_login(user_id)
    user = db.public_user(row)
    return {"token": auth.create_access_token(user_id, email), "token_type": "bearer",
            "user": user}


@app.post("/auth/login", tags=["Account"])
def auth_login(req: LoginRequest):
    """Sign in with email + password."""
    email = req.email.strip().lower()
    try:
        row = db.get_user_by_email(email)
    except db.DBUnavailable as exc:
        raise HTTPException(503, f"Account service unavailable: {exc}")
    if not row or not auth.verify_password(req.password, row["password_hash"]):
        raise HTTPException(401, "Incorrect email or password.")
    db.touch_last_login(int(row["id"]))
    user = db.public_user(row)
    return {"token": auth.create_access_token(int(row["id"]), email), "token_type": "bearer",
            "user": user}


@app.get("/auth/me", tags=["Account"])
def auth_me(user: dict = Depends(auth.current_user)):
    return {"user": user}


@app.put("/auth/language", tags=["Account"])
def auth_language(req: LanguageRequest, user: dict = Depends(auth.current_user)):
    try:
        db.update_user_language(int(user["id"]), req.language)
    except db.DBUnavailable as exc:
        raise HTTPException(503, f"Account service unavailable: {exc}")
    user = dict(user)
    user["language"] = L.normalize(req.language)
    return {"user": user}


# ══════════════════════════════════════════════════════════════════════════════
#  HISTORY  (per-user screening history)
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/history", tags=["History"])
def history_list(limit: int = 20, offset: int = 0, user: dict = Depends(auth.current_user)):
    try:
        return db.list_screenings(int(user["id"]), limit=limit, offset=offset)
    except db.DBUnavailable as exc:
        raise HTTPException(503, f"History service unavailable: {exc}")


@app.get("/history/{history_id}", tags=["History"])
def history_detail(history_id: int, user: dict = Depends(auth.current_user)):
    try:
        item = db.get_screening(int(user["id"]), history_id)
    except db.DBUnavailable as exc:
        raise HTTPException(503, f"History service unavailable: {exc}")
    if not item:
        raise HTTPException(404, "History entry not found.")
    return item


@app.delete("/history/{history_id}", tags=["History"])
def history_delete(history_id: int, user: dict = Depends(auth.current_user)):
    try:
        ok = db.delete_screening(int(user["id"]), history_id)
    except db.DBUnavailable as exc:
        raise HTTPException(503, f"History service unavailable: {exc}")
    if not ok:
        raise HTTPException(404, "History entry not found.")
    return {"ok": True, "deleted_id": history_id}


@app.post("/predict/weekly-log", response_model=PredictResponse, tags=["Prediction"])
def predict_weekly(req: WeeklyRequest, user: Optional[dict] = Depends(auth.optional_user)):
    """1-7 days of nutrients (any nutrient may be null) + demographics -> screening result."""
    days = [to_dict(d) for d in req.weekly_log]
    return run_prediction(days, to_dict(req.demographics), req.model, lang=req.lang,
                          user=user, mode="nutrients", weekly_log=days)


@app.post("/predict/single-day", response_model=PredictResponse, tags=["Prediction"])
def predict_single(req: SingleDayRequest, user: Optional[dict] = Depends(auth.optional_user)):
    """One typical day, repeated for a week."""
    days = [to_dict(req.daily_nutrients)]
    return run_prediction(days, to_dict(req.demographics), req.model, lang=req.lang,
                          user=user, mode="nutrients", weekly_log=days)


@app.post("/predict/meal-log", tags=["Prediction"])
def predict_meal_log(req: MealLogRequest, user: Optional[dict] = Depends(auth.optional_user)):
    """A week of Burmese dish lists -> cuisine lookup -> nutrient totals -> screening result."""
    if not 1 <= len(req.weekly_log) <= C.SEQ_LEN:
        raise HTTPException(422, "weekly_log must contain between 1 and 7 days.")
    lang = L.normalize(req.lang)
    days, matched, not_found = [], [], []
    for day in req.weekly_log:
        totals = {f: None for f in C.NUTRIENTS}
        for item in day.dishes:
            row = find_dish(item.name)
            if row is None:
                not_found.append(item.name)
                continue
            matched.append(str(row["dish_name"]))
            for col, feat in CUISINE_TO_NUTRIENT.items():
                if col in row.index and pd.notna(row[col]):
                    totals[feat] = (totals[feat] or 0.0) + float(row[col]) * item.servings
        days.append(totals)
    if not matched:
        raise HTTPException(422, "None of the supplied dishes could be matched in the cuisine table. "
                                 "Use /cuisine/search to find valid names.")
    weekly_log = [to_dict(day) for day in req.weekly_log]
    result = run_prediction(days, to_dict(req.demographics), req.model, lang=lang,
                            eaten=matched, user=user, mode="meal", weekly_log=weekly_log)
    if not_found:
        result.notes.append(L.note(lang, "dishes_not_found", list=", ".join(not_found)))
    if matched:
        result.notes.append(L.note(lang, "dishes_matched", n=len(matched), d=len(days)))
    return result


@app.post("/cuisine/lookup", tags=["Cuisine"])
def cuisine_lookup(req: LookupRequest):
    row = find_dish(req.dish_name)
    if row is None:
        raise HTTPException(404, f"'{req.dish_name}' not found. Try /cuisine/search.")
    out = {}
    for k, v in row.drop(labels=["_en"], errors="ignore").to_dict().items():
        if isinstance(v, float) and math.isnan(v):
            v = None
        elif hasattr(v, "item"):
            v = v.item()
        out[k] = v
    return out


@app.post("/cuisine/search", tags=["Cuisine"])
def cuisine_search(req: SearchRequest):
    df = need_cuisine()
    if req.category:
        df = df[df["category"].astype(str).str.lower() == req.category.lower()]
    if req.query:
        q = req.query.lower()
        m = df["_en"].str.contains(q, regex=False, na=False)
        if "dish_name_burmese" in df.columns:
            m |= df["dish_name_burmese"].astype(str).str.contains(req.query, regex=False, na=False)
        if "notes" in df.columns:
            m |= df["notes"].astype(str).str.lower().str.contains(q, regex=False, na=False)
        df = df[m]
    cols = [c for c in ("dish_name", "dish_name_burmese", "category", "calories_kcal", "carbs_g",
                        "protein_g", "sugar_g", "fiber_g", "sat_fat_g", "sodium_mg",
                        "glycemic_index", "fried_ratio", "notes") if c in df.columns]
    return clean_records(df[cols].head(req.limit))


@app.get("/cuisine/categories", tags=["Cuisine"])
def cuisine_categories():
    df = need_cuisine()
    return {"total_dishes": int(len(df)), "categories": df["category"].value_counts().to_dict()}


@app.post("/cuisine/to-nutrients", tags=["Cuisine"])
def cuisine_to_nutrients(req: DishDay):
    """
    Sum the dishes eaten in one day into the nutrient fields /predict expects.
    Nutrients the cuisine table does not contain are returned as null (NOT zero).
    """
    totals = {f: None for f in C.NUTRIENTS}
    matched, not_found = [], []
    for item in req.dishes:
        row = find_dish(item.name)
        if row is None:
            not_found.append(item.name)
            continue
        matched.append(row["dish_name"])
        for col, feat in CUISINE_TO_NUTRIENT.items():
            if col in row.index and pd.notna(row[col]):
                totals[feat] = (totals[feat] or 0.0) + float(row[col]) * item.servings
    return {"matched": matched, "not_found": not_found,
            "daily_nutrients": {k: (None if v is None else round(v, 2)) for k, v in totals.items()},
            "not_in_cuisine_table": [f for f in C.NUTRIENTS if f not in CUISINE_TO_NUTRIENT.values()],
            "note": "Log every meal and drink of the day; blank nutrients are filled with training medians."}


@app.post("/recommend/alternatives", tags=["Cuisine"])
def recommend_alternatives(req: AlternativesRequest):
    df = need_cuisine()
    src = find_dish(req.dish_name)
    if src is None:
        raise HTTPException(404, f"'{req.dish_name}' not found.")
    cand = df[(df["category"] == src["category"]) & (df["_en"] != str(src["dish_name"]).lower())].copy()
    if len(cand) < req.n_results:
        cand = df[df["_en"] != str(src["dish_name"]).lower()].copy()

    def norm(col):
        if col not in cand.columns:
            return pd.Series(0.5, index=cand.index)
        s = cand[col].astype(float)
        lo, hi = s.min(), s.max()
        return pd.Series(0.5, index=cand.index) if hi == lo else ((s - lo) / (hi - lo)).fillna(0.5)

    c = req.condition.lower()
    if c == "diabetes":
        cand["score"] = ((1 - norm("sugar_g")) * .35 + (1 - norm("glycemic_index")) * .35
                         + norm("fiber_g") * .20 + (1 - norm("fried_ratio")) * .10)
    elif c == "hypertension":
        cand["score"] = ((1 - norm("sodium_mg")) * .45 + norm("potassium_mg") * .30
                         + (1 - norm("sat_fat_g")) * .15 + norm("veg_ratio") * .10)
    else:
        cand["score"] = ((1 - norm("sugar_g")) * .18 + (1 - norm("glycemic_index")) * .18
                         + (1 - norm("sodium_mg")) * .22 + norm("potassium_mg") * .14
                         + norm("fiber_g") * .12 + norm("veg_ratio") * .08 + (1 - norm("fried_ratio")) * .08)
    top = cand.nlargest(req.n_results, "score")
    cols = [k for k in ("dish_name", "dish_name_burmese", "category", "calories_kcal", "sugar_g",
                        "sodium_mg", "fiber_g", "glycemic_index", "score") if k in top.columns]
    return {"original_dish": str(src["dish_name"]), "optimised_for": req.condition,
            "alternatives": clean_records(top[cols].round(3))}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_main:app", host="0.0.0.0", port=8000, reload=False)