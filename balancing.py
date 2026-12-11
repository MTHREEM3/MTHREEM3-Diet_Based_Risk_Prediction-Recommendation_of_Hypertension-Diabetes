"""
balancing.py - class-imbalance techniques (v3)
==============================================
Every technique is applied to the TRAINING rows only.  Validation and test rows are never
resampled, so all reported numbers are on the real class distribution.

Techniques, from simplest to most complex:
    none           train on the data as it is (threshold tuning + calibration handle the imbalance)
    class_weight   cost-sensitive learning: errors on the rare class cost more (no rows change)
    random_under   randomly drop majority rows until classes are equal
    random_over    randomly repeat minority rows until classes are equal
    smotenc        SMOTE-NC: synthetic minority rows by interpolating between neighbours;
                   numeric columns are interpolated, sex / ethnic group are copied (not blended)
    smotenc_tomek  SMOTE-NC, then remove Tomek links (borderline majority/minority pairs)
    smotenc_enn    SMOTE-NC, then Edited-Nearest-Neighbours cleaning (removes noisy rows)

Resampling shifts predicted probabilities upwards, which is why compare_models.py recalibrates
every model on the untouched validation set.
"""
import json
import os

import numpy as np

import dr_core as C

TECHNIQUES = ["none", "class_weight", "random_under", "random_over",
              "smotenc", "smotenc_tomek", "smotenc_enn"]
SIMPLICITY = {t: i for i, t in enumerate(TECHNIQUES)}          # lower = simpler
CHOICE_PATH = os.path.join(C.DIRS["models"], "balance_choice.json")


def make_sampler(name, cat_idx, seed=C.SEED):
    if name in ("none", "class_weight"):
        return None
    from imblearn.combine import SMOTEENN, SMOTETomek
    from imblearn.over_sampling import SMOTENC, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    if name == "random_under":
        return RandomUnderSampler(random_state=seed)
    if name == "random_over":
        return RandomOverSampler(random_state=seed)
    smote = SMOTENC(categorical_features=cat_idx, k_neighbors=5, random_state=seed)
    if name == "smotenc":
        return smote
    if name == "smotenc_tomek":
        return SMOTETomek(smote=smote, random_state=seed)
    if name == "smotenc_enn":
        return SMOTEENN(smote=smote, random_state=seed)
    raise ValueError(f"unknown balancing technique: {name}")


def resample(name, Xc, y, cat_idx, seed=C.SEED):
    """Xc = prep.coded(...) matrix (numeric block + integer category codes).  Train rows only."""
    sampler = make_sampler(name, cat_idx, seed)
    if sampler is None:
        return Xc, np.asarray(y)
    Xr, yr = sampler.fit_resample(Xc, np.asarray(y))
    return np.asarray(Xr, dtype=np.float32), np.asarray(yr)


def neg_pos_ratio(y):
    y = np.asarray(y)
    return float((y == 0).sum() / max((y == 1).sum(), 1))


def load_choice():
    """{'y_dm': {'lr': tech, 'xgb': tech}, 'y_htn': {...}}  written by balance_experiment.py"""
    if os.path.exists(CHOICE_PATH):
        with open(CHOICE_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


def technique_for(task, family):
    """Environment override DR_BALANCE=<technique> forces one technique for everything."""
    forced = os.environ.get("DR_BALANCE")
    if forced:
        if forced not in TECHNIQUES:
            raise ValueError(f"DR_BALANCE must be one of {TECHNIQUES}")
        return forced
    ch = load_choice()
    if ch is None:
        raise SystemExit("No balance_choice.json found. Run  python balance_experiment.py  first "
                         "(or force a technique with  set DR_BALANCE=class_weight).")
    return ch[task][family]