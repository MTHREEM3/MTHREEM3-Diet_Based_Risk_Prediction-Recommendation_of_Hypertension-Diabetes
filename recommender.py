"""
recommender.py — personalised, model-aware Burmese food recommendations.

The old /recommend/alternatives endpoint scored dishes against a fixed formula,
so everyone got roughly the same list. This module builds a *need profile* from:

  * the guideline diet-check (which nutrients are high / low for THIS person),
  * the model result (positive diabetes / hypertension screens), and
  * the strongest SHAP / IG drivers returned by the model,

then ranks the cuisine table by how well each dish addresses those specific
needs. A deterministic per-user, per-day jitter breaks ties so two users with
similar profiles do not get an identical list, and the list rotates daily
without becoming random on every page refresh.
"""
from __future__ import annotations

import hashlib
import math
from datetime import date
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

# dish columns we can reward (high is good) or penalise (low is good)
LOW_COLS = ["sugar_g", "sodium_mg", "sat_fat_g", "glycemic_index", "fried_ratio"]
HIGH_COLS = ["fiber_g", "potassium_mg", "veg_ratio", "protein_g"]

# diet-check key -> (dish column, direction, weight)
DIET_TO_DISH = {
    "sugar_g": [("sugar_g", "low", 1.0), ("glycemic_index", "low", 0.5)],
    "sodium_mg": [("sodium_mg", "low", 1.0), ("potassium_mg", "high", 0.35)],
    "sat_fat_pct": [("sat_fat_g", "low", 0.7), ("fried_ratio", "low", 0.45)],
    "fiber_g": [("fiber_g", "high", 1.0)],
    "potassium_mg": [("potassium_mg", "high", 0.9)],
    "alcohol_g": [],  # not fixable by picking food
}

# model driver feature -> nutrient
DRIVER_MAP = {
    "sugar_g_avg": ("sugar_g", "low", 0.6),
    "sodium_mg_avg": ("sodium_mg", "low", 0.8),
    "sat_fat_g_avg": ("sat_fat_g", "low", 0.5),
    "fiber_g_avg": ("fiber_g", "high", 0.6),
    "potassium_mg_avg": ("potassium_mg", "high", 0.5),
    "carbs_g_avg": ("glycemic_index", "low", 0.3),
    "carb_pct_cal": ("glycemic_index", "low", 0.3),
    "na_k_ratio": ("sodium_mg", "low", 0.6),
    "fried_ratio": ("fried_ratio", "low", 0.4),
}

REASONS = {
    "en": {
        "low_sugar_g": "lower sugar",
        "low_sodium_mg": "lower sodium",
        "low_sat_fat_g": "lower saturated fat",
        "low_glycemic_index": "lower glycaemic index",
        "low_fried_ratio": "not deep-fried",
        "high_fiber_g": "higher fibre",
        "high_potassium_mg": "higher potassium",
        "high_veg_ratio": "more vegetables",
        "high_protein_g": "more protein",
    },
    "my": {
        "low_sugar_g": "သကြားနည်း",
        "low_sodium_mg": "ဆိုဒီယမ်နည်း",
        "low_sat_fat_g": "ပြည့်ဝဆီနည်း",
        "low_glycemic_index": "ဂလိုင်စီမစ်အညွှန်းနည်း",
        "low_fried_ratio": "ဆီကြော်မဟုတ်",
        "high_fiber_g": "ဖိုက်ဘာများ",
        "high_potassium_mg": "ပိုတက်စီယမ်များ",
        "high_veg_ratio": "ဟင်းသီးဟင်းရွက်များ",
        "high_protein_g": "ပရိုတင်းများ",
    },
}

SWAP_TEXT = {
    "en": {
        "sodium_mg": "cuts sodium by about {v:,.0f} mg",
        "sugar_g": "cuts sugar by about {v:,.1f} g",
        "sat_fat_g": "cuts saturated fat by about {v:,.1f} g",
        "glycemic_index": "lowers glycaemic index by about {v:,.0f}",
        "fried_ratio": "much less oil",
        "fiber_g": "adds about {v:,.1f} g fibre",
        "potassium_mg": "adds about {v:,.0f} mg potassium",
        "veg_ratio": "adds more vegetables",
        "protein_g": "adds about {v:,.1f} g protein",
    },
    "my": {
        "sodium_mg": "ဆိုဒီယမ်ကို {v:,.0f} မီလီဂရမ်ခန့် လျှော့ချသည်",
        "sugar_g": "သကြားကို {v:,.1f} ဂရမ်ခန့် လျှော့ချသည်",
        "sat_fat_g": "ပြည့်ဝဆီကို {v:,.1f} ဂရမ်ခန့် လျှော့ချသည်",
        "glycemic_index": "ဂလိုင်စီမစ်အညွှန်းကို {v:,.0f} ခန့် လျှော့ချသည်",
        "fried_ratio": "ဆီအလွန်နည်းသည်",
        "fiber_g": "ဖိုက်ဘာ {v:,.1f} ဂရမ်ခန့် ပိုပေးသည်",
        "potassium_mg": "ပိုတက်စီယမ် {v:,.0f} မီလီဂရမ်ခန့် ပိုပေးသည်",
        "veg_ratio": "ဟင်းသီးဟင်းရွက် ပိုပါသည်",
        "protein_g": "ပရိုတင်း {v:,.1f} ဂရမ်ခန့် ပိုပေးသည်",
    },
}

DEFAULT_NEEDS = {"low": {"sodium_mg": 0.5, "sugar_g": 0.4, "sat_fat_g": 0.3},
                 "high": {"fiber_g": 0.5, "potassium_mg": 0.35, "veg_ratio": 0.2}}


def _lang(lang: Optional[str]) -> str:
    return "my" if str(lang or "").lower().startswith("my") else "en"


def _sample2dict(obj) -> Dict[str, float]:
    if obj is None:
        return {}
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    elif hasattr(obj, "dict"):
        obj = obj.dict()
    out = {}
    for k, v in dict(obj).items():
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isnan(fv):
            out[k] = fv
    return out


# ──────────────────────────────────────────────────────────────────────────────
#  Need profile
# ──────────────────────────────────────────────────────────────────────────────
def build_needs(avg: Dict[str, Any], diet_items: List[dict], results: Dict[str, Any],
                dm_pos: bool, htn_pos: bool) -> Dict[str, Dict[str, float]]:
    low: Dict[str, float] = {}
    high: Dict[str, float] = {}

    def add(col, direction, weight):
        if weight <= 0:
            return
        bucket = low if direction == "low" else high
        bucket[col] = max(bucket.get(col, 0.0), float(weight))

    # 1) guideline diet-check problems for this person
    for item in diet_items or []:
        if item.get("status") in ("high", "watch"):
            for col, direction, weight in DIET_TO_DISH.get(item.get("key"), []):
                add(col, direction, weight)

    # 2) model positivity (guarantees a focus even with a clean diet check)
    if dm_pos:
        add("sugar_g", "low", 0.55)
        add("glycemic_index", "low", 0.4)
        add("fiber_g", "high", 0.4)
    if htn_pos:
        add("sodium_mg", "low", 0.55)
        add("potassium_mg", "high", 0.4)

    # 3) the model's own top drivers
    for task_result in (results or {}).values():
        for driver in (task_result.get("top_drivers") or []):
            mapped = DRIVER_MAP.get(str(driver.get("feature")))
            if not mapped:
                continue
            try:
                strength = float(driver.get("contribution") or 0.0)
            except (TypeError, ValueError):
                strength = 0.0
            col, direction, weight = mapped
            add(col, direction, weight * (1.0 if strength >= 0 else 0.6))

    if not low and not high:
        low = dict(DEFAULT_NEEDS["low"])
        high = dict(DEFAULT_NEEDS["high"])
    return {"low": low, "high": high}


# ──────────────────────────────────────────────────────────────────────────────
#  Scoring helpers
# ──────────────────────────────────────────────────────────────────────────────
def _norm_columns(df: pd.DataFrame) -> Dict[str, pd.Series]:
    out: Dict[str, pd.Series] = {}
    for col in set(LOW_COLS + HIGH_COLS):
        if col in df.columns:
            s = pd.to_numeric(df[col], errors="coerce")
        else:
            s = pd.Series(np.nan, index=df.index)
        lo, hi = s.min(), s.max()
        if pd.isna(lo) or pd.isna(hi) or hi == lo:
            out[col] = pd.Series(0.5, index=df.index)
        else:
            out[col] = ((s - lo) / (hi - lo)).fillna(0.5)
    return out


def _score_frame(df: pd.DataFrame, norm: Dict[str, pd.Series],
                 needs: Dict[str, Dict[str, float]]) -> pd.Series:
    total = sum(needs["low"].values()) + sum(needs["high"].values())
    if total <= 0:
        return pd.Series(0.0, index=df.index)
    score = pd.Series(0.0, index=df.index)
    for col, w in needs["low"].items():
        score = score + (1.0 - norm[col]) * (w / total)
    for col, w in needs["high"].items():
        score = score + norm[col] * (w / total)
    return score


def _jitter(user_key: str, name: str) -> float:
    raw = f"{user_key}|{name}|{date.today().isoformat()}".encode("utf-8")
    return (int(hashlib.md5(raw).hexdigest()[:8], 16) / 0xFFFFFFFF) * 0.04


def _reasons(lang: str, row: pd.Series, norm: Dict[str, pd.Series],
             needs: Dict[str, Dict[str, float]], index) -> List[str]:
    text = REASONS[lang]
    scored = []
    for col, w in needs["low"].items():
        strength = (1.0 - float(norm[col].loc[index]))
        if strength >= 0.6:
            scored.append((w * strength, text.get(f"low_{col}")))
    for col, w in needs["high"].items():
        strength = float(norm[col].loc[index])
        if strength >= 0.6:
            scored.append((w * strength, text.get(f"high_{col}")))
    scored = [s for s in scored if s[1]]
    scored.sort(reverse=True)
    return [s[1] for s in scored[:2]]


def _clean(value):
    if value is None:
        return None
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return value
    return None if math.isnan(fv) else round(fv, 2)


def _dish_payload(row: pd.Series, lang: str, norm, needs, idx, score_val) -> dict:
    return {
        "dish_name": str(row.get("dish_name") or ""),
        "dish_name_burmese": str(row.get("dish_name_burmese") or ""),
        "category": str(row.get("category") or ""),
        "calories_kcal": _clean(row.get("calories_kcal")),
        "sugar_g": _clean(row.get("sugar_g")),
        "sodium_mg": _clean(row.get("sodium_mg")),
        "fiber_g": _clean(row.get("fiber_g")),
        "potassium_mg": _clean(row.get("potassium_mg")),
        "sat_fat_g": _clean(row.get("sat_fat_g")),
        "glycemic_index": _clean(row.get("glycemic_index")),
        "score": round(float(score_val), 3),
        "reasons": _reasons(lang, row, norm, needs, idx),
    }


# ──────────────────────────────────────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────────────────────────────────────
def recommend(
    df: pd.DataFrame,
    *,
    avg: Dict[str, Any],
    diet_items: List[dict],
    results: Dict[str, Any],
    eaten: Optional[List[str]] = None,
    lang: Optional[str] = "en",
    user_key: str = "anon",
    dm_pos: bool = False,
    htn_pos: bool = False,
    n: int = 6,
) -> List[dict]:
    if df is None or df.empty:
        return []
    lang = _lang(lang)
    needs = build_needs(avg, diet_items, results, dm_pos, htn_pos)
    norm = _norm_columns(df)
    scores = _score_frame(df, norm, needs)

    eaten_lower = {str(x).strip().lower() for x in (eaten or [])}
    order = scores.sort_values(ascending=False).index

    picked: List[int] = []
    per_category: Dict[str, int] = {}
    for idx in order:
        name = str(df.at[idx, "dish_name"] if "dish_name" in df.columns else idx)
        if name.strip().lower() in eaten_lower:
            continue
        cat = str(df.at[idx, "category"]) if "category" in df.columns else ""
        if per_category.get(cat, 0) >= 2:
            continue
        per_category[cat] = per_category.get(cat, 0) + 1
        picked.append(idx)
        if len(picked) >= n:
            break

    out = []
    for idx in picked:
        raw_score = float(scores.loc[idx]) + _jitter(user_key, str(df.at[idx, "dish_name"]))
        out.append(_dish_payload(df.loc[idx], lang, norm, needs, idx, raw_score))
    out.sort(key=lambda d: -d["score"])
    focus = "both" if (dm_pos and htn_pos) else "diabetes" if dm_pos else \
        "hypertension" if htn_pos else "general"
    for item in out:
        item["focus"] = focus
    return out


def suggest_swaps(
    df: pd.DataFrame,
    *,
    eaten: Optional[List[str]],
    avg: Dict[str, Any],
    diet_items: List[dict],
    results: Dict[str, Any],
    lang: Optional[str] = "en",
    user_key: str = "anon",
    dm_pos: bool = False,
    htn_pos: bool = False,
    n: int = 3,
) -> List[dict]:
    if df is None or df.empty or not eaten or "dish_name" not in df.columns:
        return []
    lang = _lang(lang)
    needs = build_needs(avg, diet_items, results, dm_pos, htn_pos)
    norm = _norm_columns(df)
    scores = _score_frame(df, norm, needs)
    text = SWAP_TEXT[lang]

    # priority columns ordered by importance
    priority = sorted(
        [(col, "low", w) for col, w in needs["low"].items()] +
        [(col, "high", w) for col, w in needs["high"].items()],
        key=lambda t: -t[2],
    )

    by_name = {str(v).strip().lower(): i for i, v in df["dish_name"].items()}
    used_sources = set()
    used_targets = set()
    swaps: List[dict] = []

    for name in eaten:
        key = str(name).strip().lower()
        if key in used_sources or key not in by_name:
            continue
        src_idx = by_name[key]
        src = df.loc[src_idx]
        source_cat = str(src.get("category") or "")

        # pick the worst high-priority dimension for this dish
        worst = None
        for col, direction, weight in priority:
            norm_val = float(norm[col].loc[src_idx])
            severity = (norm_val if direction == "low" else 1.0 - norm_val)
            if severity >= 0.55:
                worst = (col, direction, weight, severity)
                break
        if worst is None:
            continue
        col, direction, _weight, _severity = worst

        candidates = df[df["category"].astype(str) == source_cat] if source_cat else df
        candidates = candidates.drop(index=src_idx, errors="ignore")
        if candidates.empty:
            candidates = df.drop(index=src_idx, errors="ignore")

        best = None
        best_gain = 0.0
        for cand_idx in candidates.index:
            cand_key = str(df.at[cand_idx, "dish_name"]).strip().lower()
            if cand_key in used_targets:
                continue
            src_v = pd.to_numeric(pd.Series([src.get(col)]), errors="coerce").iloc[0]
            can_v = pd.to_numeric(pd.Series([df.at[cand_idx, col]]), errors="coerce").iloc[0]
            if pd.isna(src_v) or pd.isna(can_v):
                continue
            gain = (float(src_v) - float(can_v)) if direction == "low" else (float(can_v) - float(src_v))
            if gain <= 0:
                continue
            combined = float(scores.loc[cand_idx]) + gain / (abs(float(src_v)) + 1e-6) * 0.1
            if combined > best_gain:
                best_gain = combined
                best = (cand_idx, gain, can_v)

        if best is None:
            continue
        cand_idx, gain, can_v = best
        used_sources.add(key)
        used_targets.add(str(df.at[cand_idx, "dish_name"]).strip().lower())

        abs_gain = abs(float(pd.to_numeric(pd.Series([src.get(col)]), errors="coerce").iloc[0]) - can_v)
        reason = text.get(col)
        try:
            reason = reason.format(v=abs_gain) if reason else None
        except (KeyError, ValueError):
            reason = text.get(col)
        swaps.append({
            "from": {
                "dish_name": str(src.get("dish_name") or ""),
                "dish_name_burmese": str(src.get("dish_name_burmese") or ""),
                "category": source_cat,
            },
            "to": _dish_payload(df.loc[cand_idx], lang, norm, needs, cand_idx,
                                float(scores.loc[cand_idx]) + _jitter(user_key, str(df.at[cand_idx, "dish_name"]))),
            "improved_nutrient": col,
            "reason": reason or "",
        })
        if len(swaps) >= n:
            break
    return swaps
