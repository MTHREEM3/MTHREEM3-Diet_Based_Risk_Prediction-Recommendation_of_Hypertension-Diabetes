"""
nutrient_model.py
=================
Shared by model_stage3_compare.py and api_main.py.  Keep it in the SAME folder as them.

Why this file exists
--------------------
* The API crashed with
      size mismatch for input_proj.0.weight: checkpoint [256, 20] vs current model [128, 20]
  because the network size was hard-coded (d_model=128) while your checkpoints were trained
  with d_model=256.  Here the architecture is READ FROM THE CHECKPOINT, so any Stage 2 run loads.
* One definition of the network (layer names identical to the Stage 2 scripts) for every script.
* One registry of model file names.  If your files are named differently, edit
  TRANSFORMER_FILES / XGB_FILES below -- nothing else needs to change.
* locate() finds files in the usual places (project folder, data/processed, outputs/models ...)
  so it no longer matters which folder you run a script from.
"""

import os
import glob
import json
import math

import numpy as np
import joblib
import torch
import torch.nn as nn

# ──────────────────────────────────────────────────────────────────────────────
#  Feature definitions (must match Stage 2)
# ──────────────────────────────────────────────────────────────────────────────
NUTRIENT_FEATURES = [
    "calories", "protein_g", "carbs_g", "sugar_g", "fiber_g", "total_fat_g",
    "sat_fat_g", "cholesterol_mg", "sodium_mg", "potassium_mg", "calcium_mg",
    "magnesium_mg", "iron_mg", "zinc_mg", "vit_c_mg", "vit_b6_mg",
    "vit_b12_mcg", "vit_d_mcg", "caffeine_mg", "alcohol_g",
]
STATIC_FEATURES = ["age", "gender", "race_ethnicity", "bmi", "waist_cm", "poverty_ratio"]
SEQ_LEN = 7

# raw CSV column  ->  model feature name
COL_MAP = {f"{n}_avg": n for n in NUTRIENT_FEATURES}

# Used only if an XGBoost preprocessor does not remember its own column names.
XGB_DEFAULT_FEATURES = [
    "age", "gender", "race_ethnicity", "education", "poverty_ratio", "bmi", "waist_cm",
    "weight_kg", "height_cm", "calories_avg", "protein_g_avg", "carbs_g_avg", "sugar_g_avg",
    "fiber_g_avg", "total_fat_g_avg", "sat_fat_g_avg", "cholesterol_mg_avg", "iron_mg_avg",
    "zinc_mg_avg", "caffeine_mg_avg", "alcohol_g_avg", "carb_pct_cal", "fat_pct_cal",
    "protein_pct_cal",
]

# ──────────────────────────────────────────────────────────────────────────────
#  File registry  — EDIT THESE NAMES if yours differ
# ──────────────────────────────────────────────────────────────────────────────
TRANSFORMER_FILES = {
    "transformer_original": dict(
        weights="transformer_best.pt",
        preproc="transformer_preprocessors.pkl",
        card="transformer_model_card.json",
        saved_thresholds="transformer_thresholds.pkl",
    ),
    "transformer_balanced": dict(
        weights="transformer_best_balanced.pt",
        preproc="transformer_preprocessors_balanced.pkl",
        card="transformer_model_card_balanced.json",
        saved_thresholds="transformer_thresholds_balanced.pkl",
    ),
}

XGB_FILES = {
    "diabetes": dict(
        model="xgb_diabetes.pkl",
        prep="preprocessor_diabetes.pkl",
        threshold="threshold_diabetes.pkl",
    ),
    "hypertension": dict(
        model="xgb_hypertension.pkl",
        prep="preprocessor_hypertension.pkl",
        threshold="threshold_hypertension.pkl",
    ),
}

# ──────────────────────────────────────────────────────────────────────────────
#  Finding files
# ──────────────────────────────────────────────────────────────────────────────
HERE = os.path.dirname(os.path.abspath(__file__))


def search_dirs():
    cands = [os.getcwd(), HERE]
    for sub in ("data/processed", "data", "outputs", "outputs/models",
                "data/processed/outputs", "data/processed/outputs/models", "models"):
        cands.append(os.path.join(HERE, *sub.split("/")))
    # Do NOT search the parent directory: it can contain unrelated files with
    # similar names and silently loads the wrong model/dataset.
    seen, out = set(), []
    for d in cands:
        d = os.path.normpath(d)
        if d not in seen and os.path.isdir(d):
            seen.add(d)
            out.append(d)
    return out


def locate(name, required=True):
    """Return the full path of `name`, searching the usual project folders."""
    if name and os.path.isabs(name):
        if os.path.exists(name):
            return name
    elif name:
        for d in search_dirs():
            p = os.path.join(d, name)
            if os.path.exists(p):
                return p
    if required:
        raise FileNotFoundError(f"'{name}' not found. Looked in: " + " | ".join(search_dirs()))
    return None


def find_candidates(pattern):
    """All files matching a glob pattern in the usual folders (newest first)."""
    hits = set()
    for d in search_dirs():
        hits.update(glob.glob(os.path.join(d, pattern)))
    return sorted(hits, key=os.path.getmtime, reverse=True)


# ──────────────────────────────────────────────────────────────────────────────
#  Network  (layer names identical to Stage 2 so the state_dict loads)
# ──────────────────────────────────────────────────────────────────────────────
class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=7, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class NutrientTransformer(nn.Module):
    def __init__(self, n_nutrients=20, n_static=6, d_model=256, nhead=8,
                 num_layers=4, d_ff=512, dropout=0.2):
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(n_nutrients, d_model), nn.LayerNorm(d_model))
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=SEQ_LEN, dropout=dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers,
                                                 norm=nn.LayerNorm(d_model))
        self.static_enc = nn.Sequential(
            nn.Linear(n_static, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.GELU())
        self.fusion = nn.Sequential(
            nn.Linear(d_model + 64, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout * 0.5))
        self.diabetes_head = nn.Linear(64, 1)
        self.hypertension_head = nn.Linear(64, 1)

    def forward(self, seq, static):
        x = self.transformer(self.pos_enc(self.input_proj(seq)))
        shared = self.fusion(torch.cat([x.mean(dim=1), self.static_enc(static)], dim=1))
        dm_logit = self.diabetes_head(shared).squeeze(-1)
        htn_logit = self.hypertension_head(shared).squeeze(-1)
        return torch.sigmoid(dm_logit), torch.sigmoid(htn_logit), dm_logit, htn_logit


def build_from_state_dict(sd, nhead=8):
    """Create a NutrientTransformer whose size matches the checkpoint, then load it."""
    d_model = sd["input_proj.0.weight"].shape[0]
    n_nut = sd["input_proj.0.weight"].shape[1]
    n_static = sd["static_enc.0.weight"].shape[1]
    d_ff = sd["transformer.layers.0.linear1.weight"].shape[0]
    n_layers = len({k.split(".")[2] for k in sd if k.startswith("transformer.layers.")})
    if d_model % nhead != 0:
        raise ValueError(f"d_model={d_model} is not divisible by nhead={nhead}")
    model = NutrientTransformer(n_nut, n_static, d_model, nhead, n_layers, d_ff)
    model.load_state_dict(sd)
    return model


def load_transformer_bundle(files, device="cpu", verbose=True):
    """Load weights + the preprocessors that were fitted in Stage 2."""
    wpath = locate(files["weights"])
    ppath = locate(files["preproc"])
    ckpt = torch.load(wpath, map_location=device, weights_only=True)
    sd = ckpt["model_state"] if isinstance(ckpt, dict) and "model_state" in ckpt else ckpt

    nhead = 8
    cpath = locate(files.get("card", ""), required=False)
    if cpath:
        try:
            with open(cpath, encoding="utf-8") as f:
                arch = json.load(f).get("architecture", {})
            nhead = int(arch.get("n_heads", arch.get("nhead", 8)))
        except Exception:
            pass

    model = build_from_state_dict(sd, nhead).to(device).eval()
    prep = joblib.load(ppath)
    bundle = dict(
        model=model, device=device, nhead=nhead,
        nut_imp=prep["nut_imp"], nut_scl=prep["nut_scl"],
        sta_imp=prep["sta_imp"], sta_scl=prep["sta_scl"],
        nutrient_features=list(prep.get("nutrient_features", NUTRIENT_FEATURES)),
        static_features=list(prep.get("static_features", STATIC_FEATURES)),
        weights_path=wpath, preproc_path=ppath,
    )
    if verbose:
        d_model = sd["input_proj.0.weight"].shape[0]
        print(f"  loaded {os.path.basename(wpath)}  (d_model={d_model}, heads={nhead})  <- {wpath}")
    return bundle


def normalise(bundle, seq_raw, static_raw):
    """Raw units (NaN allowed) -> standardised arrays.  NaN is filled with the TRAINING median."""
    seq_raw = np.asarray(seq_raw, dtype=np.float64)
    static_raw = np.asarray(static_raw, dtype=np.float64)
    n, t, f = seq_raw.shape
    flat = bundle["nut_scl"].transform(bundle["nut_imp"].transform(seq_raw.reshape(-1, f)))
    seq_n = flat.reshape(n, t, f).astype(np.float32)
    sta_n = bundle["sta_scl"].transform(bundle["sta_imp"].transform(static_raw)).astype(np.float32)
    return seq_n, sta_n


@torch.no_grad()
def predict_normalised(bundle, seq_n, sta_n, batch=2048):
    model, dev = bundle["model"], bundle["device"]
    dm, htn = [], []
    for i in range(0, len(seq_n), batch):
        s = torch.from_numpy(np.ascontiguousarray(seq_n[i:i + batch])).to(dev)
        t = torch.from_numpy(np.ascontiguousarray(sta_n[i:i + batch])).to(dev)
        d, h, _, _ = model(s, t)
        dm.append(d.cpu().numpy())
        htn.append(h.cpu().numpy())
    return np.concatenate(dm), np.concatenate(htn)


def integrated_gradients(bundle, seq_n, sta_n, target="diabetes", steps=20):
    """
    Integrated Gradients for the standardised sequence.
    Baseline = all zeros in standardised space = the AVERAGE NHANES diet (not a 'zero-nutrient' diet).
    Returns (N, 7, 20): contribution of each day/nutrient to the probability, relative to that baseline.
    """
    model, dev = bundle["model"], bundle["device"]
    model.eval()
    seq = torch.from_numpy(np.ascontiguousarray(seq_n)).to(dev)
    sta = torch.from_numpy(np.ascontiguousarray(sta_n)).to(dev)
    base = torch.zeros_like(seq)
    total = torch.zeros_like(seq)
    for a in torch.linspace(0.0, 1.0, steps):
        x = (base + a * (seq - base)).requires_grad_(True)
        dm, htn, _, _ = model(x, sta)
        out = dm.sum() if target == "diabetes" else htn.sum()
        total += torch.autograd.grad(out, x)[0]
    return ((seq - base) * total / steps).detach().cpu().numpy()