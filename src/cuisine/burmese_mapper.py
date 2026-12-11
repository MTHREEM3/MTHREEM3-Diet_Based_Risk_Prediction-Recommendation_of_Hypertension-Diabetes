"""
src/cuisine/burmese_mapper.py
==============================
Converts dish names (English or Burmese) from the Myanmar cuisine
nutrition dataset into DailyNutrients-compatible dicts.

Used by:
  - FastAPI /cuisine/to-nutrients endpoint
  - Meal logging prototype interface
  - Stage 2 inference pipeline (real meal logs)

Usage:
    from burmese_mapper import CuisineMapper

    mapper = CuisineMapper("myanmar_cuisine_nutrition_full.csv")

    # Single dish
    nutrients = mapper.dish_to_nutrients("Mohinga")

    # Multiple dishes in one day (summed)
    day_total = mapper.meals_to_daily_nutrients(
        ["Mohinga", "Chicken Curry", "Laphet Thoke"]
    )

    # 7-day weekly log from dish lists
    weekly = mapper.week_to_log([
        ["Mohinga", "Chicken Curry"],
        ["Shan Noodles", "Laphet Thoke"],
        ...  # 7 lists
    ])
"""

import os
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd

# Nutrient features expected by the model
NUTRIENT_FEATURES = [
    "calories",     "protein_g",    "carbs_g",      "sugar_g",
    "fiber_g",      "total_fat_g",  "sat_fat_g",    "cholesterol_mg",
    "sodium_mg",    "potassium_mg", "calcium_mg",   "magnesium_mg",
    "iron_mg",      "zinc_mg",      "vit_c_mg",     "vit_b6_mg",
    "vit_b12_mcg",  "vit_d_mcg",    "caffeine_mg",  "alcohol_g",
]

# CSV column → model feature name
CSV_TO_FEATURE = {
    "calories_kcal":  "calories",
    "protein_g":      "protein_g",
    "carbs_g":        "carbs_g",
    "sugar_g":        "sugar_g",
    "fiber_g":        "fiber_g",
    "total_fat_g":    "total_fat_g",
    "sat_fat_g":      "sat_fat_g",
    "cholesterol_mg": "cholesterol_mg",
    "sodium_mg":      "sodium_mg",
    "potassium_mg":   "potassium_mg",
    "calcium_mg":     "calcium_mg",
    "magnesium_mg":   "magnesium_mg",
    "iron_mg":        "iron_mg",
    "zinc_mg":        "zinc_mg",
    "vit_c_mg":       "vit_c_mg",
    "vit_b6_mg":      "vit_b6_mg",
    "vit_b12_mcg":    "vit_b12_mcg",
    "vit_d_mcg":      "vit_d_mcg",
    "caffeine_mg":    "caffeine_mg",
    "alcohol_g":      "alcohol_g",
}

# Missing nutrients must stay missing (NaN), never zero: the model fills NaN with
# the training median, while a hard zero would look like a starvation diet.
EMPTY_NUTRIENTS = {f: float("nan") for f in NUTRIENT_FEATURES}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE = PROJECT_ROOT / "merged_myanmar_food_dataset.xlsx"


class CuisineMapper:
    """
    Bidirectional lookup between dish names and nutritional features.
    Supports fuzzy matching, Burmese script lookup, and category filtering.
    """

    def __init__(self, csv_path: Optional[str] = None):
        path = Path(csv_path) if csv_path else DEFAULT_TABLE
        if not path.exists():
            raise FileNotFoundError(
                f"Cuisine table not found at '{path}'. "
                "Place merged_myanmar_food_dataset.xlsx in the project root."
            )
        if path.suffix.lower() in (".xlsx", ".xls"):
            self.df = pd.read_excel(path)
        else:
            self.df = pd.read_csv(path)
        self._build_index()
        print(f"[CuisineMapper] Loaded {len(self.df):,} dishes from '{path}'")

    def _build_index(self):
        """Build fast lookup dictionaries."""
        self._en_index = {}   # lower English name → row index
        self._my_index = {}   # Burmese name → row index

        for i, row in self.df.iterrows():
            en = str(row.get("dish_name", "")).strip().lower()
            my = str(row.get("dish_name_burmese", "")).strip()
            if en:
                self._en_index[en] = i
            if my and my != "nan":
                self._my_index[my] = i

    # ── Core lookup ───────────────────────────────────────────────────────────

    def find_dish(self, name: str) -> Optional[pd.Series]:
        """
        Find a dish row by English or Burmese name.
        Falls back to contains-match if exact match fails.

        Returns None if not found.
        """
        name_stripped = name.strip()
        name_lower    = name_stripped.lower()

        # 1. Exact English match
        if name_lower in self._en_index:
            return self.df.loc[self._en_index[name_lower]]

        # 2. Exact Burmese match
        if name_stripped in self._my_index:
            return self.df.loc[self._my_index[name_stripped]]

        # 3. Contains match (English)
        mask = self.df["dish_name"].str.lower().str.contains(
            name_lower, na=False, regex=False
        )
        if mask.any():
            return self.df[mask].iloc[0]

        # 4. Contains match (Burmese)
        if "dish_name_burmese" in self.df.columns:
            mask = self.df["dish_name_burmese"].str.contains(
                name_stripped, na=False, regex=False
            )
            if mask.any():
                return self.df[mask].iloc[0]

        return None

    def dish_to_nutrients(self, dish_name: str,
                          servings: float = 1.0) -> Dict[str, float]:
        """
        Convert a dish name to a nutrient dict scaled by servings.

        Parameters
        ----------
        dish_name : str — English or Burmese dish name
        servings  : float — multiplier (default 1.0 = one standard serving)

        Returns
        -------
        dict mapping NUTRIENT_FEATURES → float values
        """
        row = self.find_dish(dish_name)
        if row is None:
            print(f"  [CuisineMapper] WARNING: '{dish_name}' not found — values left blank.")
            return EMPTY_NUTRIENTS.copy()

        result = {}
        for csv_col, feat in CSV_TO_FEATURE.items():
            val = row.get(csv_col, np.nan)
            result[feat] = float(val) * servings if pd.notna(val) else float("nan")

        return result

    def meals_to_daily_nutrients(
        self,
        dish_names: List[str],
        servings: Optional[List[float]] = None,
    ) -> Dict[str, float]:
        """
        Sum nutrients across multiple dishes eaten in one day.

        Parameters
        ----------
        dish_names : list of str
        servings   : list of float (same length as dish_names), default 1.0 each

        Returns
        -------
        dict of daily total nutrients
        """
        if servings is None:
            servings = [1.0] * len(dish_names)

        totals = EMPTY_NUTRIENTS.copy()
        for dish, srv in zip(dish_names, servings):
            nutrients = self.dish_to_nutrients(dish, srv)
            for feat, val in nutrients.items():
                totals[feat] += val

        return totals

    def week_to_log(
        self,
        weekly_meals: List[List[str]],
        weekly_servings: Optional[List[List[float]]] = None,
    ) -> List[Dict[str, float]]:
        """
        Convert a full week of meal lists into a 7-day nutrient log.

        Parameters
        ----------
        weekly_meals    : list of 7 lists of dish names
        weekly_servings : list of 7 lists of serving multipliers (optional)

        Returns
        -------
        List of 7 daily nutrient dicts, ready for model input.

        Example:
            log = mapper.week_to_log([
                ["Mohinga", "Chicken Curry", "Laphet Thoke"],       # Day 1
                ["Shan Noodles", "Tom Yum Soup"],                   # Day 2
                ["Htamin Jaw", "Fish Curry", "Papaya Salad"],       # Day 3
                ["Pad Thai", "Mango Sticky Rice"],                  # Day 4
                ["Ramen", "Gyoza"],                                 # Day 5
                ["Mohinga", "Butter Bean Curry", "Pennywort Salad"],# Day 6
                ["Biryani", "Raita"],                               # Day 7
            ])
        """
        meals = [list(m) for m in weekly_meals]   # do not mutate the caller's list
        if not meals:
            meals = [[]]
        while len(meals) < 7:
            meals.append(list(meals[-1]))          # pad by repeating the last day
        meals = meals[:7]

        if weekly_servings is None:
            weekly_servings = [None] * 7

        return [
            self.meals_to_daily_nutrients(day_meals, srvs)
            for day_meals, srvs in zip(meals, weekly_servings)
        ]

    # ── Search & recommendations ──────────────────────────────────────────────

    def search(self, query: str = "", category: str = "",
               limit: int = 10) -> pd.DataFrame:
        """Search dishes by name keyword and/or category."""
        df = self.df.copy()
        if category:
            df = df[df["category"].str.lower() == category.lower()]
        if query:
            q    = query.lower()
            mask = (df["dish_name"].str.lower().str.contains(q, na=False) |
                    df.get("dish_name_burmese", pd.Series([""])).str.contains(
                        query, na=False))
            df = df[mask]
        return df.head(limit)

    def healthier_alternatives(
        self,
        dish_name: str,
        condition: str = "both",
        n: int = 5,
    ) -> pd.DataFrame:
        """
        Return n healthier alternatives for a given dish optimised
        for diabetes ('diabetes'), hypertension ('hypertension'), or 'both'.
        """
        row = self.find_dish(dish_name)
        if row is None:
            raise ValueError(f"Dish '{dish_name}' not found in database.")

        category   = row.get("category", "")
        candidates = self.df[
            (self.df["category"] == category) &
            (self.df["dish_name"].str.lower() != dish_name.lower())
        ].copy()

        if len(candidates) < n:
            candidates = self.df[
                self.df["dish_name"].str.lower() != dish_name.lower()
            ].copy()

        def norm(col):
            if col not in candidates.columns:
                return pd.Series(0.5, index=candidates.index)
            mn, mx = candidates[col].min(), candidates[col].max()
            if mx == mn:
                return pd.Series(0.5, index=candidates.index)
            return (candidates[col] - mn) / (mx - mn)

        if condition == "diabetes":
            candidates["score"] = (
                (1 - norm("sugar_g"))          * 0.35 +
                (1 - norm("glycemic_index"))    * 0.35 +
                norm("fiber_g")                * 0.20 +
                (1 - norm("fried_ratio"))       * 0.10
            )
        elif condition == "hypertension":
            candidates["score"] = (
                (1 - norm("sodium_mg"))         * 0.45 +
                norm("potassium_mg")            * 0.30 +
                (1 - norm("sat_fat_g"))         * 0.15 +
                norm("veg_ratio")               * 0.10
            )
        else:
            candidates["score"] = (
                (1 - norm("sugar_g"))           * 0.18 +
                (1 - norm("glycemic_index"))     * 0.18 +
                (1 - norm("sodium_mg"))          * 0.22 +
                norm("potassium_mg")             * 0.14 +
                norm("fiber_g")                  * 0.12 +
                norm("veg_ratio")                * 0.08 +
                (1 - norm("fried_ratio"))        * 0.08
            )

        top = candidates.nlargest(n, "score")
        cols = ["dish_name", "dish_name_burmese", "category",
                "calories_kcal", "sugar_g", "sodium_mg",
                "fiber_g", "glycemic_index", "score", "notes"]
        cols = [c for c in cols if c in top.columns]
        return top[cols].round(3).reset_index(drop=True)

    # ── Nutrition profile ─────────────────────────────────────────────────────

    def nutrition_profile(self, dish_name: str) -> Dict[str, Any]:
        """
        Return a rich nutrition profile for a dish including
        health flags and risk indicators.
        """
        row = self.find_dish(dish_name)
        if row is None:
            return {"error": f"'{dish_name}' not found."}

        sodium   = float(row.get("sodium_mg",   0) or 0)
        sugar    = float(row.get("sugar_g",      0) or 0)
        sat_fat  = float(row.get("sat_fat_g",    0) or 0)
        gi       = float(row.get("glycemic_index", 50) or 50)
        fiber    = float(row.get("fiber_g",      0) or 0)
        fried    = float(row.get("fried_ratio",  0) or 0)

        flags = []
        if sodium > 800:
            flags.append("⚠️ High sodium — hypertension risk")
        if sugar > 25:
            flags.append("⚠️ High sugar — diabetes risk")
        if sat_fat > 10:
            flags.append("⚠️ High saturated fat — cardiovascular risk")
        if gi > 70:
            flags.append("⚠️ High glycemic index — rapid blood sugar spike")
        if fried > 0.5:
            flags.append("⚠️ Deep-fried — high in unhealthy fats")
        if fiber >= 5:
            flags.append("✅ Good source of dietary fiber")
        if sodium < 400 and sugar < 10:
            flags.append("✅ Low sodium and sugar — heart-friendly")

        return {
            "dish_name":         row.get("dish_name"),
            "dish_name_burmese": row.get("dish_name_burmese"),
            "category":          row.get("category"),
            "serving_size_g":    row.get("serving_size_g"),
            "calories_kcal":     row.get("calories_kcal"),
            "macros": {
                "carbs_g":    row.get("carbs_g"),
                "protein_g":  row.get("protein_g"),
                "fat_g":      row.get("total_fat_g"),
                "fiber_g":    fiber,
                "sugar_g":    sugar,
            },
            "key_micros": {
                "sodium_mg":    sodium,
                "potassium_mg": row.get("potassium_mg"),
                "calcium_mg":   row.get("calcium_mg"),
                "iron_mg":      row.get("iron_mg"),
            },
            "risk_indicators": {
                "glycemic_index": gi,
                "fried_ratio":    fried,
                "veg_ratio":      row.get("veg_ratio"),
            },
            "health_flags": flags,
            "notes": row.get("notes"),
        }

    # ── Statistics ────────────────────────────────────────────────────────────

    def category_stats(self) -> pd.DataFrame:
        """Return mean nutritional values per category."""
        num_cols = ["calories_kcal","carbs_g","sugar_g","fiber_g",
                    "protein_g","total_fat_g","sodium_mg","potassium_mg"]
        num_cols = [c for c in num_cols if c in self.df.columns]
        return self.df.groupby("category")[num_cols].mean().round(1)

    @property
    def categories(self) -> List[str]:
        return sorted(self.df["category"].dropna().unique().tolist())

    def __len__(self):
        return len(self.df)

    def __repr__(self):
        return f"CuisineMapper({len(self.df)} dishes, {len(self.categories)} categories)"


# ── Demo / smoke test ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    csv = sys.argv[1] if len(sys.argv) > 1 else "myanmar_cuisine_nutrition_full.csv"

    try:
        mapper = CuisineMapper(csv)
    except FileNotFoundError as e:
        print(e); exit(1)

    print(f"\n{repr(mapper)}")
    print(f"Categories: {mapper.categories}\n")

    # Single dish lookup
    dish = "Mohinga"
    n = mapper.dish_to_nutrients(dish)
    print(f"Nutrients in {dish}:")
    for k, v in n.items():
        if v > 0:
            print(f"  {k}: {v:.1f}")

    # Profile
    print(f"\nProfile for 'Laphet Thoke':")
    p = mapper.nutrition_profile("Laphet Thoke")
    for k, v in p.items():
        print(f"  {k}: {v}")

    # Weekly log
    week = mapper.week_to_log([
        ["Mohinga", "Chicken Curry"],
        ["Shan Noodles", "Laphet Thoke"],
        ["Htamin Jaw", "Fish Curry", "Papaya Salad"],
        ["Pad Thai", "Mango Sticky Rice"],
        ["Ramen", "Gyoza"],
        ["Mohinga", "Butter Bean Curry"],
        ["Biryani", "Raita"],
    ])
    print(f"\nWeekly log generated: {len(week)} days")
    avg_sodium = sum(d["sodium_mg"] for d in week) / 7
    print(f"Average daily sodium: {avg_sodium:.0f} mg "
          f"({'⚠️ HIGH' if avg_sodium > 2300 else '✅ OK'})")

    # Alternatives
    print(f"\nHealthier alternatives to 'Wet Thar Hin' (for hypertension):")
    alts = mapper.healthier_alternatives("Wet Thar Hin", condition="hypertension", n=3)
    print(alts[["dish_name","sodium_mg","score"]].to_string(index=False))