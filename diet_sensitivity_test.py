"""
diet_sensitivity_test.py - does the deployed model react to diet at all?
=========================================================================
Start the API first (uvicorn api_main:app), then run:

    python diet_sensitivity_test.py                       # http://127.0.0.1:8000
    python diet_sensitivity_test.py --base http://localhost:8000

For three fixed people it changes ONLY the diet (typical, healthy, high sugar, high salt, both
bad) and prints the predicted risk for every loaded model.  The last column is the spread
(max - min, in percentage points).  A small spread means the model's risk comes from age, BMI
and waist, not from what the person eats.  No extra packages needed.
"""
import argparse
import json
import urllib.request

TYPICAL = dict(calories=2100, protein_g=80, carbs_g=260, sugar_g=95, fiber_g=16, total_fat_g=80,
               sat_fat_g=26, cholesterol_mg=290, sodium_mg=3400, potassium_mg=2600, calcium_mg=950,
               magnesium_mg=310, iron_mg=14, zinc_mg=11, vit_c_mg=85, vit_b6_mg=2.0,
               vit_b12_mcg=5.0, vit_d_mcg=4.5, caffeine_mg=160, alcohol_g=5)
DIETS = {
    "healthy":   dict(sugar_g=40, sodium_mg=1800, fiber_g=32, sat_fat_g=14, potassium_mg=3800),
    "typical":   {},
    "high sugar": dict(sugar_g=220, carbs_g=400, calories=2600),
    "high salt": dict(sodium_mg=6500),
    "both bad":  dict(sugar_g=220, carbs_g=400, calories=2600, sodium_mg=6500, fiber_g=6,
                      potassium_mg=1500, sat_fat_g=40),
}
PEOPLE = {
    "F 45, BMI 24, waist 85 (your test)": dict(age=45, gender=2, bmi=24, waist_cm=85),
    "F 65, BMI 29, waist 100":            dict(age=65, gender=2, bmi=29, waist_cm=100),
    "M 55, BMI 32, waist 110":            dict(age=55, gender=1, bmi=32, waist_cm=110),
}


def call(base, path, body=None):
    req = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    base = ap.parse_args().base.rstrip("/")
    models = sorted({m for v in call(base, "/health")["available_models"].values() for m in v})
    for model in models:
        print(f"\n=== model: {model} ===   (risk %, diabetes / hypertension)")
        print(f"{'person':<38}" + "".join(f"{d:>14}" for d in DIETS) + f"{'spread pp':>16}")
        for pname, demo in PEOPLE.items():
            dm, ht = [], []
            for extra in DIETS.values():
                r = call(base, "/predict/single-day", {"daily_nutrients": {**TYPICAL, **extra},
                         "demographics": demo, "model": model})
                dm.append(r["diabetes"]["probability"] * 100)
                ht.append(r["hypertension"]["probability"] * 100)
            cells = "".join(f"{a:>7.1f}/{b:<6.1f}" for a, b in zip(dm, ht))
            print(f"{pname:<38}{cells}{max(dm) - min(dm):>7.1f}/{max(ht) - min(ht):<7.1f}")
    print("\nSpread = biggest change in risk caused by diet alone. Compare it with the gap between "
          "the three people: if people differ by 10-30 points and diets by 1-2, the model is "
          "driven by age/BMI/waist.")


if __name__ == "__main__":
    main()