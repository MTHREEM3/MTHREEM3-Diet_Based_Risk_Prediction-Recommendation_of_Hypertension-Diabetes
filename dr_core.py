"""
dr_core.py  —  shared core for the Diet-Risk project (v3)
==========================================================
No PyTorch in here, so the baseline / comparison scripts run without it.

What this file fixes compared with the Stage 2 / Stage 3 scripts
-----------------------------------------------------------------
 1. Rows with a missing label are DROPPED (before they were silently counted as negatives).
 2. Diabetes target = diabetes only (y_dm).  Pre-diabetes is no longer counted as positive.
 3. ONE participant-level train / val / test split, saved to disk and reused by EVERY model.
    The test set is real NHANES rows only (the synthetic "balanced" rows are not used).
 4. Duplicate people (NHANES 2017-2018 is also inside 2017-Mar 2020) are detected and dropped.
 5. Missing nutrients: median-imputed with TRAIN medians + an explicit `diet_missing` flag.
 6. No silent zero-filling of absent nutrient columns (it raises an error instead).
 7. Leakage guard: BP, HbA1c, glucose and the labels can never be used as features.
 8. The 7-day sequence is simulated in RAW units (log-normal, mean-preserving) and the SAME
    generator is used for train / val / test (before: noise on z-scores for train only).
 9. Calibration (isotonic, fitted on validation) + F-beta thresholds chosen on validation.
10. Bootstrap confidence intervals and paired model comparison helpers.

Environment overrides (optional):
    DR_CSV  path to nhanes_merged_dataset.csv
    DR_OUT  output folder (default: the v3 policy folder, e.g. outputs_v3_optimpute)
    DR_DROP_NULLS  1 (default) = complete-case, drop every row with a null; 0 = keep + impute
    DR_DEDUP       1 (default) = drop duplicate people
    DR_CV_FOLDS    folds for balance_experiment.py (default 5)
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────────────────────
#  Paths / config
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.environ.get(
    "DR_CSV", os.path.join(PROJECT_DIR, "data", "processed", "nhanes_merged_dataset.csv"))
# v3 data policy ------------------------------------------------------------------------
#  DR_DROP_NULLS=1 (default): complete-case analysis - every row with a null in ANY column the
#                 models use is dropped; nothing is imputed.   0 = keep and impute (sensitivity run)
#  DR_DEDUP=1 (default):      drop duplicate people (2017-2018 is also inside 2017-Mar 2020).
#                 Turning this off lets the same person sit in train AND test -> optimistic scores.
DROP_NULLS = os.environ.get("DR_DROP_NULLS", "1") == "1"
DEDUP = os.environ.get("DR_DEDUP", "1") == "1"
#  DR_IMPUTE_OPTIONAL=1:      (with DROP_NULLS=1) rows are NOT dropped for nulls in the optional columns
#                 poverty_ratio, education, weight_kg, height_cm (+ derived % columns). Those are filled with
#                 the TRAIN median, exactly like the app does with its default form values. Diet, age, sex,
#                 ethnic group, BMI and waist are still strictly complete-case.  Default 0 = drop everything.
IMPUTE_OPTIONAL = os.environ.get("DR_IMPUTE_OPTIONAL", "0") == "1"
OPTIONAL_COLS = ["poverty_ratio", "education", "weight_kg", "height_cm",
                 "carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio"]
DROP_NO_DIET = DROP_NULLS            # alias kept for api_main.py
CV_FOLDS = int(os.environ.get("DR_CV_FOLDS", "5"))
_OUT_ENV = os.environ.get("DR_OUT")
if _OUT_ENV and not os.path.isabs(_OUT_ENV):
    _OUT_ENV = os.path.join(PROJECT_DIR, _OUT_ENV)      # allow DR_OUT=outputs_v3_optimpute
OUT_DIR = _OUT_ENV or os.path.join(
    PROJECT_DIR, "outputs_v3_imputed" if not DROP_NULLS
    else "outputs_v3_optimpute" if IMPUTE_OPTIONAL else "outputs_v3")
DIRS = {k: os.path.join(OUT_DIR, k) for k in ("models", "preds", "plots", "tables", "splits")}
SPLIT_PATH = os.path.join(DIRS["splits"], "split.npz")

SEED = 42
SEQ_LEN = 7
# How the alert threshold is chosen on the VALIDATION set:
#   "youden" = maximise sensitivity + specificity - 1  (balanced; flags far fewer people)
#   "fbeta"  = maximise F-beta with the betas below      (recall-heavy; flags many people)
THRESHOLD_RULE = "youden"
DM_BETA = 1.0
HTN_BETA = 1.0

# Sequence simulation (see simulate_weeks)
SIGMA_SHARED = 0.25   # day-to-day variation shared by all nutrients (eating more/less that day)
SIGMA_EACH = 0.15     # extra per-nutrient variation

NUTRIENTS = [
    "calories", "protein_g", "carbs_g", "sugar_g", "fiber_g", "total_fat_g",
    "sat_fat_g", "cholesterol_mg", "sodium_mg", "potassium_mg", "calcium_mg",
    "magnesium_mg", "iron_mg", "zinc_mg", "vit_c_mg", "vit_b6_mg",
    "vit_b12_mcg", "vit_d_mcg", "caffeine_mg", "alcohol_g",
]
NUT_COLS = [f"{n}_avg" for n in NUTRIENTS]          # column names in the CSV

STATIC_NUM = ["age", "bmi", "waist_cm", "poverty_ratio"]
CATEGORIES = {"gender": [1, 2], "race_ethnicity": [1, 2, 3, 4, 6, 7]}
EXTRA_NUM = ["education", "weight_kg", "height_cm",
             "carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio"]

REQUIRED = NUT_COLS + STATIC_NUM + list(CATEGORIES) + ["diabetes_label", "hypertension_label"]

# Tabular models that use diet inputs (name -> feature set).  Used by the API and compare_models.
TABULAR_MODELS = {"lr_static_diet": "static+diet", "mlp_static_diet": "static+diet",
                  "xgb_static_diet": "static+diet", "xgb_extended": "extended"}

# Columns that must NEVER be a model input (they define or leak the labels).
FORBIDDEN = {"systolic_avg", "diastolic_avg", "hba1c_pct", "glucose", "fasting_glucose",
             "diabetes_label", "hypertension_label", "diabetes_soft", "y_dm", "y_htn",
             "bp_sys", "bp_dia", "insulin"}

# Columns used to recognise the same person appearing twice (2017-18 vs 2017-Mar 2020).
DEDUP_COLS = ["age", "gender", "race_ethnicity", "bmi", "waist_cm", "weight_kg", "height_cm",
              "calories_avg", "protein_g_avg", "carbs_g_avg", "total_fat_g_avg"]


def ensure_dirs():
    for d in DIRS.values():
        os.makedirs(d, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
#  Data
# ──────────────────────────────────────────────────────────────────────────────
def load_dataset(csv_path: str = CSV_PATH, verbose: bool = True) -> pd.DataFrame:
    """Load + clean the REAL NHANES file.  Returns a frame with y_dm, y_htn, diet_missing."""
    df = pd.read_csv(csv_path)
    n_raw = len(df)

    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"CSV is missing required columns: {missing_cols}\n"
                         "(They are NOT zero-filled any more — fix the data pipeline.)")

    # 1) drop rows with a missing label (do not treat them as negatives)
    df = df.dropna(subset=["diabetes_label", "hypertension_label"]).copy()
    n_nolabel = n_raw - len(df)

    # 2) drop duplicate people
    n_before = len(df)
    for idc in ("seqn", "SEQN", "participant_id"):
        if idc in df.columns:
            df = df.drop_duplicates(subset=[idc])
    cols = [c for c in DEDUP_COLS if c in df.columns]
    key = df[cols].round(4)
    has_data = key.notna().all(axis=1)
    dup = key.duplicated(keep="first") & has_data
    if DEDUP:
        df = df[~dup].copy()
    elif verbose:
        print("[data] WARNING: DR_DEDUP=0 - duplicate people are KEPT; test scores will be optimistic.")
    n_dups = n_before - len(df)

    # 3) complete-case analysis: drop every row with a null in a column the models use
    n_null, null_report, null_info = 0, None, None
    if DROP_NULLS:
        used = REQUIRED + [c for c in EXTRA_NUM if c in df.columns]
        if IMPUTE_OPTIONAL:
            used = [c for c in used if c not in OPTIONAL_COLS]
        null_report = df[used].isna().sum().sort_values(ascending=False)
        diet_like = set(NUT_COLS) | {"carb_pct_cal", "fat_pct_cal", "protein_pct_cal", "na_k_ratio"}
        other = [c for c in used if c not in diet_like]
        no_diet = df[NUT_COLS].isna().any(axis=1)
        other_only = df[other].isna().any(axis=1) & ~no_diet
        core_other = [c for c in other if c not in OPTIONAL_COLS]
        recover = other_only & ~df[core_other].isna().any(axis=1)
        null_info = dict(no_diet=int(no_diet.sum()), other_only=int(other_only.sum()),
                         recoverable=int(recover.sum()),
                         cols={c: int(null_report[c]) for c in other if null_report[c] > 0})
        n_b = len(df)
        df = df.dropna(subset=used).copy()
        n_null = n_b - len(df)

    df = df.reset_index(drop=True)
    df["y_dm"] = (df["diabetes_label"] >= 0.5).astype(int)       # diabetes ONLY
    df["y_htn"] = (df["hypertension_label"] >= 0.5).astype(int)
    df["diet_missing"] = df[NUT_COLS].isna().any(axis=1).astype(int)

    if verbose:
        print(f"[data] {csv_path}")
        print(f"[data] raw rows {n_raw:,} | dropped (missing label) {n_nolabel:,} | "
              f"dropped (duplicate people) {n_dups:,} | dropped (nulls) {n_null:,} | kept {len(df):,}")
        print(f"[data] diabetes  : {df.y_dm.sum():,} pos ({df.y_dm.mean():.1%})")
        print(f"[data] hypertens.: {df.y_htn.sum():,} pos ({df.y_htn.mean():.1%})")
        print(f"[data] rows with ANY missing nutrient: {df.diet_missing.sum():,} "
              f"({df.diet_missing.mean():.1%}) | with ALL nutrients missing: "
              f"{int(df[NUT_COLS].isna().all(axis=1).sum()):,}")
        worst = df[NUT_COLS].isna().mean().sort_values(ascending=False).head(5)
        print("[data] most-missing nutrients: " +
              ", ".join(f"{k} {v:.1%}" for k, v in worst.items()))
        if null_info is not None:
            print(f"[data] rows lost to nulls: no dietary record {null_info['no_diet']:,} | "
                  f"missing only a NON-diet value {null_info['other_only']:,}")
            if not IMPUTE_OPTIONAL:
                print(f"[data] of those, {null_info['recoverable']:,} are missing ONLY optional columns "
                      f"(poverty_ratio / education / weight / height) -> keep them with  set DR_IMPUTE_OPTIONAL=1")
            if null_info["cols"]:
                print("[data] non-diet columns with nulls (rows): " + ", ".join(
                    f"{k}: {v:,}" for k, v in sorted(null_info["cols"].items(), key=lambda kv: -kv[1])))
    return df


def fingerprint(df: pd.DataFrame) -> str:
    h = pd.util.hash_pandas_object(df[["y_dm", "y_htn", "age"]], index=False).values
    return hashlib.sha1(h.tobytes()).hexdigest()[:12]


def get_split(df: pd.DataFrame, seed: int = SEED, force: bool = False, verbose: bool = True):
    """70 / 15 / 15 stratified split, created once and reused by every script."""
    ensure_dirs()
    fp = fingerprint(df)
    if os.path.exists(SPLIT_PATH) and not force:
        z = np.load(SPLIT_PATH, allow_pickle=False)
        if str(z["fingerprint"]) != fp:
            raise RuntimeError(
                "The dataset changed since the split was created.\n"
                f"Delete {SPLIT_PATH} (and the files in outputs_v3/preds) and re-run all "
                "training scripts so that every model uses the same split.")
        tr, va, te = z["train"], z["val"], z["test"]
    else:
        idx = np.arange(len(df))
        strat = (df["y_dm"] * 2 + df["y_htn"]).values
        tv, te = train_test_split(idx, test_size=0.15, stratify=strat, random_state=seed)
        tr, va = train_test_split(tv, test_size=0.15 / 0.85, stratify=strat[tv],
                                  random_state=seed)
        np.savez(SPLIT_PATH, train=tr, val=va, test=te, fingerprint=np.array(fp))
        if verbose:
            print(f"[split] created {SPLIT_PATH}")
    if verbose:
        print(f"[split] train {len(tr):,} | val {len(va):,} | test {len(te):,}  (fingerprint {fp})")
    return tr, va, te


# ──────────────────────────────────────────────────────────────────────────────
#  Preprocessing (everything is FITTED ON TRAIN ONLY)
# ──────────────────────────────────────────────────────────────────────────────
class NumBlock:
    """Median-impute -> (optional log1p) -> standardise, for a group of numeric columns."""

    def __init__(self, cols, log=False):
        self.cols, self.log = list(cols), log

    def fit(self, df):
        self.cols = [c for c in self.cols if c in df.columns]
        x = df[self.cols].astype(float)
        self.med = x.median().fillna(0.0)
        xi = x.fillna(self.med).values
        xi = np.log1p(np.clip(xi, 0, None)) if self.log else xi
        self.mu = xi.mean(axis=0)
        self.sd = xi.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        return self

    def raw_imputed(self, df):
        return df[self.cols].astype(float).fillna(self.med).values

    def scale_raw(self, arr):
        arr = np.asarray(arr, dtype=np.float64)
        if self.log:
            arr = np.log1p(np.clip(arr, 0, None))
        return ((arr - self.mu) / self.sd).astype(np.float32)

    def transform(self, df):
        return self.scale_raw(self.raw_imputed(df))


class Preprocessor:
    """
    nutrients : 20 daily nutrients (log1p + standardise)
    static    : age, bmi, waist_cm, poverty_ratio (standardised) + one-hot gender, race
                (+ the diet_missing flag, only when rows with nulls are kept and imputed)
    extra     : education, weight, height, % calories, Na/K  (only for the 'extended' set)
    coded()   : numeric block + integer-coded categories (what SMOTE-NC needs)
    expand()  : coded() -> final one-hot design matrix.   tabular() = expand(coded())
    """

    def fit(self, df_train):
        self.nut = NumBlock(NUT_COLS, log=True).fit(df_train)
        self.sta = NumBlock(STATIC_NUM, log=False).fit(df_train)
        self.ext = NumBlock(EXTRA_NUM, log=False).fit(df_train)
        self.nut_median = dict(zip(NUT_COLS, self.nut.med.values))
        self.use_flag = not DROP_NULLS          # after complete-case the flag is constant 0
        return self

    # --- helpers ---------------------------------------------------------------
    @staticmethod
    def _codes(values, cats):
        """category value -> integer code (unknown -> len(cats) = all-zero one-hot)"""
        lut = {c: i for i, c in enumerate(cats)}
        return np.array([lut.get(v, len(cats)) for v in values], dtype=np.float32)

    def _cat_codes(self, df):
        return np.stack([self._codes(df[c].values, cats) for c, cats in CATEGORIES.items()], axis=1)

    @staticmethod
    def _onehot(codes):
        out = [(codes[:, j:j + 1] == np.arange(len(cats))[None, :]).astype(np.float32)
               for j, cats in enumerate(CATEGORIES.values())]
        return np.concatenate(out, axis=1)

    def _flag(self, df):
        flag = (df["diet_missing"].values if "diet_missing" in df.columns
                else df[NUT_COLS].isna().any(axis=1).values)
        return np.asarray(flag, dtype=np.float32)[:, None]

    # --- static vector (transformer) -----------------------------------------
    @property
    def static_names(self):
        names = list(self.sta.cols)
        for col, cats in CATEGORIES.items():
            names += [f"{col}={c}" for c in cats]
        return names + (["diet_missing"] if getattr(self, "use_flag", True) else [])

    def static(self, df):
        parts = [self.sta.transform(df), self._onehot(self._cat_codes(df))]
        if getattr(self, "use_flag", True):
            parts.append(self._flag(df))
        return np.concatenate(parts, axis=1).astype(np.float32)

    # --- nutrient helpers ----------------------------------------------------
    def nutrients_raw(self, df):
        """(N, 20) raw averages (train medians fill nulls when DROP_NULLS=0)."""
        return self.nut.raw_imputed(df)

    def scale_nutrients(self, raw):
        """raw (..., 20) -> standardised (..., 20)"""
        return self.nut.scale_raw(raw)

    # --- flat table for the baselines ---------------------------------------
    def coded(self, df, kind):
        """kind: 'static' | 'static+diet' | 'extended' -> numeric (+flag) block + 2 code columns."""
        parts = [self.sta.transform(df)]
        if kind in ("static+diet", "extended"):
            parts.append(self.nut.transform(df))
        if kind == "extended":
            parts.append(self.ext.transform(df))
        if getattr(self, "use_flag", True):
            parts.append(self._flag(df))
        parts.append(self._cat_codes(df))
        return np.concatenate(parts, axis=1).astype(np.float32)

    @staticmethod
    def cat_index(Xc):
        n = len(CATEGORIES)
        return list(range(Xc.shape[1] - n, Xc.shape[1]))

    def expand(self, Xc):
        n = len(CATEGORIES)
        return np.concatenate([Xc[:, :-n], self._onehot(np.rint(Xc[:, -n:]))], axis=1).astype(np.float32)

    def feature_names(self, kind):
        names = list(self.sta.cols)
        if kind in ("static+diet", "extended"):
            names += NUT_COLS
        if kind == "extended":
            names += list(self.ext.cols)
        if getattr(self, "use_flag", True):
            names += ["diet_missing"]
        for col, cats in CATEGORIES.items():
            names += [f"{col}={c}" for c in cats]
        return names

    def tabular(self, df, kind):
        names = self.feature_names(kind)
        assert not (set(names) & FORBIDDEN), "forbidden (leaky) feature selected"
        return self.expand(self.coded(df, kind)), names

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# ──────────────────────────────────────────────────────────────────────────────
#  7-day sequence generator
# ──────────────────────────────────────────────────────────────────────────────
def simulate_weeks(avg_raw, rng, days=SEQ_LEN, sigma_shared=SIGMA_SHARED, sigma_each=SIGMA_EACH,
                   sigma_scale=None):
    """
    avg_raw : (N, 20) average daily intake in RAW units.
    returns : (N, days, 20) raw weeks whose mean over the days EQUALS avg_raw exactly.

    NHANES only has a 1-2 day recall per person, so a real 7-day diary does not exist for
    these participants.  The week is generated as   avg * shared_day_factor * nutrient_factor
    (log-normal, so values stay >= 0 and 0 stays 0), then rescaled to keep the weekly mean.
    The weekly mean is therefore the only real information; the day-to-day pattern is
    synthetic regularisation, and it is generated the same way for train, val and test.
    """
    avg_raw = np.asarray(avg_raw, dtype=np.float64)
    n, k = avg_raw.shape
    # sigma_scale (n,) lets every person get a different amount of day-to-day variation
    # (0 = seven identical days).  Training uses a random scale so the model learns to rely on
    # the weekly MEAN and does not over-react to the noise pattern; val/test use scale 1.
    sc = np.ones(n) if sigma_scale is None else np.asarray(sigma_scale, dtype=np.float64)
    s_sh = (sigma_shared * sc)[:, None, None]
    s_ea = (sigma_each * sc)[:, None, None]
    shared = rng.lognormal(-0.5 * s_sh ** 2, s_sh, size=(n, days, 1))
    each = rng.lognormal(-0.5 * s_ea ** 2, s_ea, size=(n, days, k))
    m = shared * each
    m = m / m.mean(axis=1, keepdims=True)
    return avg_raw[:, None, :] * m


def fill_week(seq_raw, medians):
    """
    Real weekly logs: seq_raw (D, 20) with NaN for 'not recorded'.
    A missing value takes the mean of that nutrient over the other days; a nutrient that is
    missing on every day takes the TRAIN median.  (Never zero: zero would mean 'ate none'.)
    """
    seq = np.array(seq_raw, dtype=np.float64, copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        col_mean = np.nanmean(seq, axis=0)
    med = np.array([medians[c] for c in NUT_COLS], dtype=np.float64)
    col_mean = np.where(np.isnan(col_mean), med, col_mean)
    r, c = np.where(np.isnan(seq))
    seq[r, c] = col_mean[c]
    return seq


# ──────────────────────────────────────────────────────────────────────────────
#  Metrics
# ──────────────────────────────────────────────────────────────────────────────
def best_threshold(y, p, beta, grid=None):
    """Alert threshold on VALIDATION data.  Rule set by THRESHOLD_RULE (see top of file)."""
    grid = np.linspace(0.02, 0.98, 193) if grid is None else grid
    y, p = np.asarray(y).astype(int), np.asarray(p)
    best_t, best = 0.5, -np.inf
    for t in grid:
        pred = p >= t
        if THRESHOLD_RULE == "youden":
            score = pred[y == 1].mean() + (~pred[y == 0]).mean() - 1.0
        else:
            score = fbeta_score(y, pred.astype(int), beta=beta, zero_division=0)
        if score > best:
            best_t, best = float(t), float(score)
    return best_t, best


def fit_calibrator(y_val, p_val):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_val, y_val)
    return iso


def point_metrics(y, p_raw, p_cal, thr, beta):
    """AUC/PR-AUC from raw scores (ranking), Brier + thresholded metrics from calibrated p."""
    pred = (p_cal >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        n=int(len(y)), prevalence=float(np.mean(y)),
        AUC=float(roc_auc_score(y, p_raw)), PR_AUC=float(average_precision_score(y, p_raw)),
        Brier=float(brier_score_loss(y, p_cal)), threshold=float(thr),
        Recall=float(recall_score(y, pred, zero_division=0)),
        Precision=float(precision_score(y, pred, zero_division=0)),
        Specificity=float(tn / max(tn + fp, 1)), FlagRate=float((tp + fp) / max(len(y), 1)),
        F1=float(f1_score(y, pred, zero_division=0)),
        Fbeta=float(fbeta_score(y, pred, beta=beta, zero_division=0)),
        TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))


def bootstrap_ci(y, p, func=roc_auc_score, n_boot=1000, seed=SEED, alpha=0.05):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        vals.append(func(y[i], p[i]))
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_auc_diff(y, p_a, p_b, n_boot=1000, seed=SEED):
    """AUC(a) - AUC(b) with a paired bootstrap 95% CI (same resampled rows for both)."""
    rng = np.random.default_rng(seed)
    y, p_a, p_b = np.asarray(y), np.asarray(p_a), np.asarray(p_b)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.quantile(d, [0.025, 0.975])
    return float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)), float(lo), float(hi)


# ──────────────────────────────────────────────────────────────────────────────
#  Prediction files shared by all model scripts
# ──────────────────────────────────────────────────────────────────────────────
def save_preds(name, df, idx_val, idx_test, p_dm_val, p_htn_val, p_dm_test, p_htn_test):
    """One CSV per model with RAW probabilities for the val and test rows."""
    ensure_dirs()
    fp = fingerprint(df)
    rows = []
    for split, idx, pd_, ph_ in (("val", idx_val, p_dm_val, p_htn_val),
                                 ("test", idx_test, p_dm_test, p_htn_test)):
        rows.append(pd.DataFrame({
            "row_id": idx, "split": split,
            "y_dm": df["y_dm"].values[idx], "y_htn": df["y_htn"].values[idx],
            "diet_missing": df["diet_missing"].values[idx],
            "p_dm": np.asarray(pd_, dtype=float), "p_htn": np.asarray(ph_, dtype=float),
            "fingerprint": fp}))
    out = pd.concat(rows, ignore_index=True)
    path = os.path.join(DIRS["preds"], f"{name}.csv")
    out.to_csv(path, index=False)
    return path


def write_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)