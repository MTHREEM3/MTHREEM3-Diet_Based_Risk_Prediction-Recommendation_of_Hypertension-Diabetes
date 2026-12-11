"""
NHANES Data Collection & Merging Pipeline
==========================================
Project : Diet-Based Risk Prediction of Diabetes and Hypertension
          Using Deep Learning with Burmese Cuisine Support

FIX: CDC reorganised their file paths in 2024/2025.
     Old: https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/DEMO_J.XPT
     New: https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J.XPT

Requirements
------------
    pip install pandas requests numpy
"""

import os
import io
import requests
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────
#  1. FILE MANIFEST — CORRECT CDC URLS (2024+)
# ─────────────────────────────────────────────

# New CDC base path pattern:
#   https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{start_year}/DataFiles/{filename}
# For the P-cycle (2017-2020), start_year = 2017 and filename = P_DEMO.XPT etc.

CYCLES = {
    "2015-2016": {"year": "2015", "suffix": "I"},
    "2017-2018": {"year": "2017", "suffix": "J"},
    "2017-2020": {"year": "2017", "suffix": "P"},   # P-cycle, year folder = 2017
}

FILE_STEMS = ["DEMO", "DR1TOT", "DR2TOT", "DIQ", "BPQ", "BPX", "BMX", "GHB"]

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"

OUTPUT_DIR = "nhanes_raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def build_url(cycle_key, stem):
    cfg    = CYCLES[cycle_key]
    year   = cfg["year"]
    suffix = cfg["suffix"]
    if suffix == "P":
        filename = f"P_{stem}.XPT"
    else:
        filename = f"{stem}_{suffix}.XPT"
    url = f"{BASE}/{year}/DataFiles/{filename}"
    return url, filename


# ─────────────────────────────────────────────
#  2. DOWNLOAD WITH VALIDATION
# ─────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "application/octet-stream, */*",
    "Referer": "https://wwwn.cdc.gov/nchs/nhanes/",
}


def is_valid_xpt(path):
    """XPT files start with ASCII 'HEADER RECORD*' or SAS-specific bytes."""
    if not os.path.exists(path):
        return False
    size = os.path.getsize(path)
    if size < 80:
        return False
    with open(path, "rb") as f:
        header = f.read(80)
    # Valid SAS XPORT: first 80 bytes are ASCII and contain 'HEADER RECORD'
    return b"HEADER RECORD" in header


def download_file(url, dest_path):
    if is_valid_xpt(dest_path):
        print(f"  [SKIP] {os.path.basename(dest_path)}")
        return True

    if os.path.exists(dest_path):
        os.remove(dest_path)   # remove corrupted file

    print(f"  [GET]  {url}")
    try:
        with requests.get(url, headers=HEADERS, timeout=120, stream=True) as r:
            if r.status_code != 200:
                print(f"  [FAIL] HTTP {r.status_code}")
                return False
            # Check Content-Type — CDC returns text/html for 404-like redirects
            ct = r.headers.get("Content-Type", "")
            if "html" in ct.lower():
                print(f"  [FAIL] Server returned HTML (not a file). URL may have moved.")
                return False
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=65536):
                    f.write(chunk)
        if is_valid_xpt(dest_path):
            size_kb = os.path.getsize(dest_path) // 1024
            print(f"  [OK]   {os.path.basename(dest_path)} ({size_kb:,} KB)")
            return True
        else:
            print(f"  [FAIL] File saved but XPT header invalid.")
            os.remove(dest_path)
            return False
    except Exception as e:
        print(f"  [ERROR] {e}")
        return False


def download_all():
    manifest = []
    for cycle_key in CYCLES:
        print(f"\n── Cycle {cycle_key} ──")
        for stem in FILE_STEMS:
            url, filename = build_url(cycle_key, stem)
            dest = os.path.join(OUTPUT_DIR, f"{cycle_key}_{filename}")
            if download_file(url, dest):
                manifest.append((cycle_key, stem, dest))
            else:
                print(f"  [SKIP] {stem} not available for {cycle_key}")
    return manifest


# ─────────────────────────────────────────────
#  3. LOAD XPT → DATAFRAME
# ─────────────────────────────────────────────

def load_xpt(path):
    """Try pandas read_sas (works for XPT v5 & v8 in modern pandas)."""
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_sas(path, format="xport", encoding=enc)
            # Normalise column names to uppercase strings
            df.columns = [
                c.decode("utf-8").upper() if isinstance(c, bytes) else str(c).upper()
                for c in df.columns
            ]
            return df
        except Exception:
            continue
    # Last resort: load bytes first then parse
    try:
        with open(path, "rb") as f:
            raw = f.read()
        df = pd.read_sas(io.BytesIO(raw), format="xport", encoding="latin-1")
        df.columns = [str(c).upper() for c in df.columns]
        return df
    except Exception as e:
        print(f"    [LOAD ERROR] {path}: {e}")
        return None


# ─────────────────────────────────────────────
#  4. EXTRACT COLUMNS
# ─────────────────────────────────────────────

def _sel(df, col_map, warn=False):
    keep = {k: v for k, v in col_map.items() if k in df.columns}
    lost = [k for k in col_map if k not in df.columns]
    if lost and warn:
        print(f"    WARNING: NHANES columns not found and skipped: {lost}")
    return df[list(keep.keys())].rename(columns=keep)


def extract_demo(df):
    return _sel(df, {
        "SEQN": "participant_id", "RIDAGEYR": "age",
        "RIAGENDR": "gender", "RIDRETH3": "race_ethnicity",
        "DMDEDUC2": "education", "INDFMPIR": "poverty_ratio",
        "WTMEC2YR": "exam_weight", "WTMECPRP": "exam_weight_p",
    })

def extract_diet(df, day):
    p = f"DR{day}T"
    return _sel(df, {
        "SEQN": "participant_id",
        f"DR{day}DRSTZ": f"diet_status_d{day}",
        f"{p}KCAL": f"calories_d{day}",    f"{p}PROT": f"protein_g_d{day}",
        f"{p}CARB": f"carbs_g_d{day}",     f"{p}SUGR": f"sugar_g_d{day}",
        f"{p}FIBE": f"fiber_g_d{day}",     f"{p}TFAT": f"total_fat_g_d{day}",
        f"{p}SFAT": f"sat_fat_g_d{day}",   f"{p}CHOL": f"cholesterol_mg_d{day}",
        f"{p}SODI":      f"sodium_mg_d{day}",
        f"{p}POTA":      f"potassium_mg_d{day}",
        f"{p}CALC":      f"calcium_mg_d{day}",
        f"{p}MAGN":      f"magnesium_mg_d{day}",
        f"{p}IRON":      f"iron_mg_d{day}",
        f"{p}ZINC":      f"zinc_mg_d{day}",
        f"{p}VC":        f"vit_c_mg_d{day}",
        f"{p}VB6":       f"vit_b6_mg_d{day}",
        f"{p}VB12":      f"vit_b12_mcg_d{day}",
        f"{p}VD":        f"vit_d_mcg_d{day}",
        f"{p}CAFF":      f"caffeine_mg_d{day}",
        f"{p}ALCO":      f"alcohol_g_d{day}",
    }, warn=True)

def extract_diq(df):
    return _sel(df, {
        "SEQN": "participant_id",
        "DIQ010": "diabetes_diagnosed",
        "DIQ160": "prediabetes",
        "DIQ050": "taking_insulin",
        "DIQ070": "taking_dm_pills",
    })

def extract_bpx(df):
    return _sel(df, {
        "SEQN": "participant_id",
        "BPXSY1": "sys1", "BPXSY2": "sys2", "BPXSY3": "sys3", "BPXSY4": "sys4",
        "BPXDI1": "dia1", "BPXDI2": "dia2", "BPXDI3": "dia3", "BPXDI4": "dia4",
    })

def extract_bpq(df):
    return _sel(df, {
        "SEQN": "participant_id",
        "BPQ020": "htn_diagnosed",
        "BPQ040A": "bp_meds",
    })

def extract_bmx(df):
    return _sel(df, {
        "SEQN": "participant_id",
        "BMXBMI": "bmi", "BMXWAIST": "waist_cm",
        "BMXWT": "weight_kg", "BMXHT": "height_cm",
    })

def extract_ghb(df):
    return _sel(df, {"SEQN": "participant_id", "LBXGH": "hba1c_pct"})


EXTRACTORS = {
    "DEMO":   extract_demo,
    "DR1TOT": lambda df: extract_diet(df, 1),
    "DR2TOT": lambda df: extract_diet(df, 2),
    "DIQ":    extract_diq,
    "BPX":    extract_bpx,
    "BPQ":    extract_bpq,
    "BMX":    extract_bmx,
    "GHB":    extract_ghb,
}


# ─────────────────────────────────────────────
#  5. MERGE
# ─────────────────────────────────────────────

def merge_cycle(cycle_key, manifest):
    files = {stem: path for (ck, stem, path) in manifest if ck == cycle_key}
    base = None
    for stem, path in files.items():
        print(f"  {stem} ...", end=" ", flush=True)
        raw = load_xpt(path)
        if raw is None:
            print("FAILED — skipped")
            continue
        ext = EXTRACTORS[stem](raw)
        ext["cycle"] = cycle_key
        print(f"{len(raw):,} rows  →  {ext.shape[1]-2} cols kept")
        if base is None:
            base = ext
        else:
            base = base.merge(
                ext.drop(columns=["cycle"], errors="ignore"),
                on="participant_id", how="left"
            )
    return base


def merge_all(manifest):
    frames = []
    for cycle_key in CYCLES:
        print(f"\n── {cycle_key} ──")
        f = merge_cycle(cycle_key, manifest)
        if f is not None:
            frames.append(f)
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────
#  6. FEATURE ENGINEERING
# ─────────────────────────────────────────────

NUTRIENTS = [
    "calories", "protein_g", "carbs_g", "sugar_g", "fiber_g",
    "total_fat_g", "sat_fat_g", "cholesterol_mg", "sodium_mg",
    "potassium_mg", "calcium_mg", "magnesium_mg", "iron_mg", "zinc_mg",
    "vit_c_mg", "vit_b6_mg", "vit_b12_mcg", "vit_d_mcg",
    "caffeine_mg", "alcohol_g",
]


def engineer(df):
    # Average 2-day dietary recalls
    for n in NUTRIENTS:
        d1, d2, avg = f"{n}_d1", f"{n}_d2", f"{n}_avg"
        if d1 in df.columns and d2 in df.columns:
            df[avg] = df[[d1, d2]].mean(axis=1, skipna=True)
        elif d1 in df.columns:
            df[avg] = df[d1]

    # Average BP readings (0 = missing in NHANES)
    sys_cols = [c for c in ["sys1","sys2","sys3","sys4"] if c in df.columns]
    dia_cols = [c for c in ["dia1","dia2","dia3","dia4"] if c in df.columns]
    if sys_cols:
        df["systolic_avg"]  = df[sys_cols].replace(0, np.nan).mean(axis=1)
    if dia_cols:
        df["diastolic_avg"] = df[dia_cols].replace(0, np.nan).mean(axis=1)

    # DIABETES LABEL
    def dlabel(row):
        h = row.get("hba1c_pct", np.nan)
        d = row.get("diabetes_diagnosed", np.nan)
        if pd.notna(h):
            if h >= 6.5: return 1.0
            if h <  5.7: return 0.0
        if d == 1: return 1.0
        if d in (2, 3): return 0.0
        return np.nan

    # HYPERTENSION LABEL
    def hlabel(row):
        s    = row.get("systolic_avg",  np.nan)
        d    = row.get("diastolic_avg", np.nan)
        diag = row.get("htn_diagnosed", np.nan)
        meds = row.get("bp_meds",       np.nan)
        if diag == 1 or meds == 1: return 1.0
        if pd.notna(s) and pd.notna(d):
            return 1.0 if (s >= 140 or d >= 90) else 0.0
        if diag == 2: return 0.0
        return np.nan

    df["diabetes_label"]     = df.apply(dlabel, axis=1)
    df["hypertension_label"] = df.apply(hlabel, axis=1)

    # Derived ratios
    cal = df.get("calories_avg", pd.Series(dtype=float)).replace(0, np.nan)
    if "carbs_g_avg"    in df.columns: df["carb_pct_cal"]     = (df["carbs_g_avg"]    * 4) / cal
    if "total_fat_g_avg"in df.columns: df["fat_pct_cal"]      = (df["total_fat_g_avg"]* 9) / cal
    if "protein_g_avg"  in df.columns: df["protein_pct_cal"]  = (df["protein_g_avg"]  * 4) / cal
    if "sodium_mg_avg"  in df.columns and "potassium_mg_avg" in df.columns:
        df["na_k_ratio"] = df["sodium_mg_avg"] / df["potassium_mg_avg"].replace(0, np.nan)

    return df


# ─────────────────────────────────────────────
#  7. CLEAN
# ─────────────────────────────────────────────

def clean(df):
    if "age" in df.columns:
        df = df[df["age"] >= 18].copy()
    df = df.dropna(subset=["diabetes_label","hypertension_label"], how="all")
    for c in ["diabetes_diagnosed","prediabetes","taking_insulin","taking_dm_pills",
              "htn_diagnosed","bp_meds","education"]:
        if c in df.columns:
            df[c] = df[c].replace({7:np.nan, 9:np.nan, 77:np.nan, 99:np.nan})
    drop = (
        [c for c in df.columns if c.endswith("_d1") or c.endswith("_d2")] +
        [c for c in ["sys1","sys2","sys3","sys4","dia1","dia2","dia3","dia4"] if c in df.columns]
    )
    return df.drop(columns=drop, errors="ignore").reset_index(drop=True)


# ─────────────────────────────────────────────
#  8. FINAL COLUMN ORDER
# ─────────────────────────────────────────────

FINAL = [
    "participant_id", "cycle",
    "age", "gender", "race_ethnicity", "education", "poverty_ratio",
    "bmi", "waist_cm", "weight_kg", "height_cm",
    "hba1c_pct", "systolic_avg", "diastolic_avg",
    "calories_avg", "protein_g_avg", "carbs_g_avg", "sugar_g_avg",
    "fiber_g_avg", "total_fat_g_avg", "sat_fat_g_avg", "cholesterol_mg_avg",
    "sodium_mg_avg", "potassium_mg_avg", "calcium_mg_avg", "magnesium_mg_avg",
    "iron_mg_avg", "zinc_mg_avg", "vit_c_mg_avg", "vit_b6_mg_avg",
    "vit_b12_mcg_avg", "vit_d_mcg_avg", "caffeine_mg_avg", "alcohol_g_avg",
    "carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio",
    "diabetes_label", "hypertension_label",
]


# ─────────────────────────────────────────────
#  9. MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("NHANES Pipeline — Diabetes & Hypertension Project")
    print("=" * 60)

    print("\n[1/5] Downloading XPT files from CDC...")
    manifest = download_all()

    if not manifest:
        print("\n❌ No files downloaded.")
        print("   Please manually download the files from:")
        print("   https://wwwn.cdc.gov/nchs/nhanes/")
        print("   and place them in the nhanes_raw/ folder.")
        return

    print(f"\n   {len(manifest)} files ready.")

    print("\n[2/5] Loading and merging cycles...")
    merged = merge_all(manifest)
    print(f"\n   Combined (raw): {merged.shape}")

    print("\n[3/5] Engineering features and labels...")
    merged = engineer(merged)

    print("\n[4/5] Cleaning...")
    merged = clean(merged)
    print(f"   Final shape: {merged.shape}")

    print("\n[5/5] Saving CSV...")
    final = merged[[c for c in FINAL if c in merged.columns]]

    print(f"\n{'═'*52}")
    print(f"  Participants    : {len(final):,}")
    print(f"  Feature columns : {final.shape[1]}")
    if "diabetes_label" in final.columns:
        v = final["diabetes_label"].value_counts(dropna=True)
        print(f"  Diabetes        : {int(v.get(1,0)):,} positive | {int(v.get(0,0)):,} negative")
    if "hypertension_label" in final.columns:
        v = final["hypertension_label"].value_counts(dropna=True)
        print(f"  Hypertension    : {int(v.get(1,0)):,} positive | {int(v.get(0,0)):,} negative")
    print(f"\n  Missing % (top 8 columns):")
    miss = (final.isnull().mean() * 100).sort_values(ascending=False).head(8)
    for col, pct in miss.items():
        bar = "█" * int(pct / 5)
        print(f"    {col:<35} {pct:5.1f}%  {bar}")
    print(f"{'═'*52}")

    out = "nhanes_merged_dataset.csv"
    final.to_csv(out, index=False)
    print(f"\n✅  Saved → {out}")


if __name__ == "__main__":
    main()