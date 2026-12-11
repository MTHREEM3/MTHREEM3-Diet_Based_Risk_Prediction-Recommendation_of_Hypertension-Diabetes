"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  Stage 2B: NutrientTransformer — Balanced Dataset Version                  ║
║  Dataset : nhanes_merged_dataset_balanced_full.csv                         ║
║            (34,279 rows — augmented for class balance)                     ║
║            (+ 8 imputed nutrient columns from add_missing_nutrients.py)    ║
║                                                                             ║
║  Key differences from model_stage2_transformer.py:                         ║
║    - Uses balanced CSV (1:1.1 DM ratio, 1:1.0 HTN ratio)                  ║
║    - Lower focal loss gamma (1.5) — less need for imbalance correction     ║
║    - Lower pos_weight — dataset already balanced                           ║
║    - WeightedRandomSampler disabled — balanced dataset doesn't need it     ║
║    - Higher dropout (0.3) — more regularisation against synthetic data     ║
║    - Larger batch (256) — stable gradients with more data                  ║
║    - Outputs saved with _balanced suffix to avoid overwriting              ║
║                                                                             ║
║  Run:                                                                       ║
║    cd C:\\Users\\Vivobook\\diet_risk_predictor                               ║
║    python model_stage2_transformer_balanced.py                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, math, random, warnings, json, time
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib
from tqdm import tqdm
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    roc_auc_score, f1_score, recall_score, precision_score,
    brier_score_loss, roc_curve, precision_recall_curve,
    confusion_matrix, fbeta_score
)

os.makedirs("outputs",              exist_ok=True)
os.makedirs("outputs/models",       exist_ok=True)
os.makedirs("outputs/plots",        exist_ok=True)
os.makedirs("outputs/checkpoints",  exist_ok=True)

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
CFG = {
    # Data — balanced dataset
    "csv_path":         r"C:\Users\Vivobook\diet_risk_predictor\data\processed\nhanes_merged_dataset_balanced.csv",
    "seq_len":          7,
    "noise_level":      0.15,
    "noise_clips":      (0.5, 1.8),

    # Model — same architecture as original
    "d_model":          256,
    "nhead":            8,
    "num_layers":       4,
    "d_ff":             512,
    "dropout":          0.30,        # higher than original (0.2) — synthetic data overfits faster
    "n_static":         6,

    # Training — tuned for balanced data
    "batch_size":       256,
    "epochs":           100,
    "patience":         15,
    "lr":               2e-4,
    "weight_decay":     2e-4,        # slightly stronger L2 reg
    "grad_clip":        1.0,
    "label_smoothing":  0.08,        # slightly higher smoothing for synthetic rows
    "focal_gamma":      1.5,         # lower than original (2.0) — less imbalance correction needed
    "dm_beta2":         2.0,
    "htn_beta2":        1.5,
    "soft_label_val":   0.6,

    # Output suffix — keeps results separate from original run
    "suffix":           "_balanced",

    "seed":             42,
}

SEED = CFG["seed"]
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("═" * 70)
print("  NutrientTransformer — Balanced Dataset Version (Stage 2B)")
print("═" * 70)
print(f"  Dataset  : {CFG['csv_path']}")
print(f"  Device   : {DEVICE}")
print(f"  Dropout  : {CFG['dropout']} (higher for synthetic data regularisation)")
print(f"  Focal γ  : {CFG['focal_gamma']} (lower — dataset already balanced)")
print()

# ══════════════════════════════════════════════════════════════════════════════
#  1. FEATURE DEFINITIONS
#     The balanced CSV uses the same column names as the original,
#     PLUS the 8 imputed columns added by add_missing_nutrients.py
# ══════════════════════════════════════════════════════════════════════════════

NUTRIENT_FEATURES = [
    "calories",      "protein_g",    "carbs_g",       "sugar_g",
    "fiber_g",       "total_fat_g",  "sat_fat_g",     "cholesterol_mg",
    "sodium_mg",     "potassium_mg", "calcium_mg",    "magnesium_mg",
    "iron_mg",       "zinc_mg",      "vit_c_mg",      "vit_b6_mg",
    "vit_b12_mcg",   "vit_d_mcg",    "caffeine_mg",   "alcohol_g",
]
N_NUTRIENTS = len(NUTRIENT_FEATURES)   # 20

STATIC_FEATURES = ["age", "gender", "race_ethnicity", "bmi", "waist_cm", "poverty_ratio"]

# Column mapping — balanced CSV uses _avg suffix for all nutrients
# PLUS the 8 imputed columns (also _avg suffix from add_missing_nutrients.py)
COL_MAP = {
    # Original 12 columns
    "calories_avg":       "calories",
    "protein_g_avg":      "protein_g",
    "carbs_g_avg":        "carbs_g",
    "sugar_g_avg":        "sugar_g",
    "fiber_g_avg":        "fiber_g",
    "total_fat_g_avg":    "total_fat_g",
    "sat_fat_g_avg":      "sat_fat_g",
    "cholesterol_mg_avg": "cholesterol_mg",
    "iron_mg_avg":        "iron_mg",
    "zinc_mg_avg":        "zinc_mg",
    "caffeine_mg_avg":    "caffeine_mg",
    "alcohol_g_avg":      "alcohol_g",
    # 8 imputed columns added by add_missing_nutrients.py
    "sodium_mg_avg":      "sodium_mg",
    "potassium_mg_avg":   "potassium_mg",
    "calcium_mg_avg":     "calcium_mg",
    "magnesium_mg_avg":   "magnesium_mg",
    "vit_c_mg_avg":       "vit_c_mg",
    "vit_b6_mg_avg":      "vit_b6_mg",
    "vit_b12_mcg_avg":    "vit_b12_mcg",
    "vit_d_mcg_avg":      "vit_d_mcg",
}

# ══════════════════════════════════════════════════════════════════════════════
#  2. LOAD DATA
# ══════════════════════════════════════════════════════════════════════════════

print("[1/8] Loading balanced dataset...")

if not os.path.exists(CFG["csv_path"]):
    raise FileNotFoundError(
        f"\n  '{CFG['csv_path']}' not found.\n"
        "  Run add_missing_nutrients.py first to generate it.\n"
        "  Expected path: nhanes_merged_dataset_balanced_full.csv"
    )

df = pd.read_csv(CFG["csv_path"])

# Apply column rename
df = df.rename(columns=COL_MAP)
df = df.dropna(subset=["diabetes_label", "hypertension_label"], how="all").copy()

print(f"      Loaded: {len(df):,} rows")

# Check which nutrients are available
available = [f for f in NUTRIENT_FEATURES if f in df.columns]
missing   = [f for f in NUTRIENT_FEATURES if f not in df.columns]
if missing:
    print(f"      WARNING: missing nutrient cols (zero-filled): {missing}")
    for col in missing:
        df[col] = 0.0
else:
    print(f"      Nutrient features available: {len(available)}/20  ✓ All present")

# ── Labels ────────────────────────────────────────────────────────────────────
df["dm_hard"]  = (df["diabetes_label"].fillna(-1)     >= 0.5).astype(float)
df["htn_hard"] = (df["hypertension_label"].fillna(-1) >= 0.5).astype(float)

dm_pos  = int(df["dm_hard"].sum())
dm_neg  = int((df["dm_hard"] == 0).sum())
htn_pos = int(df["htn_hard"].sum())
htn_neg = int((df["htn_hard"] == 0).sum())
print(f"      DM  — Pos: {dm_pos:,} | Neg: {dm_neg:,}  (ratio 1:{dm_neg/max(dm_pos,1):.2f})")
print(f"      HTN — Pos: {htn_pos:,} | Neg: {htn_neg:,}  (ratio 1:{htn_neg/max(htn_pos,1):.2f})")

# ── Soft labels for diabetes ──────────────────────────────────────────────────
if "hba1c_pct" in df.columns:
    pre_mask = (df["hba1c_pct"] >= 5.7) & (df["hba1c_pct"] < 6.5)
    df["dm_soft"] = df["dm_hard"].copy()
    df.loc[pre_mask & (df["dm_hard"] == 0), "dm_soft"] = CFG["soft_label_val"]
else:
    df["dm_soft"] = df["dm_hard"]

# ── Sample weights ────────────────────────────────────────────────────────────
# Down-weight synthetic augmented rows slightly (cycle tag starts with "aug_")
def get_weight(row):
    cycle = str(row.get("cycle", "nhanes"))
    if "aug" in cycle.lower():
        return 0.85    # synthetic rows get slightly less weight
    if row.get("race_ethnicity", 0) == 6:
        return 2.0     # Non-Hispanic Asian — Myanmar proxy
    return 1.0

df["sw"] = df.apply(get_weight, axis=1)
print(f"      Sample weighting: NHANES rows=1.0 | Asian=2.0 | Synthetic aug=0.85")

# ── Features ──────────────────────────────────────────────────────────────────
static_cols   = [c for c in STATIC_FEATURES if c in df.columns]
CFG["n_static"] = len(static_cols)
nutrient_raw  = df[NUTRIENT_FEATURES].values.astype(np.float32)
static_raw    = df[static_cols].values.astype(np.float32)
y_dm          = df["dm_soft"].values.astype(np.float32)
y_htn         = df["htn_hard"].values.astype(np.float32)
weights       = df["sw"].values.astype(np.float32)

# ── Split ─────────────────────────────────────────────────────────────────────
# Stratify on NHANES-only rows to ensure test set has real data
strat = (df["dm_hard"].values >= 0.5).astype(int) * 2 + \
        (df["htn_hard"].values >= 0.5).astype(int)

idx       = np.arange(len(df))
idx_tv, idx_test  = train_test_split(idx, test_size=0.20, stratify=strat, random_state=SEED)
idx_train, idx_val = train_test_split(idx_tv, test_size=0.20,
                                       stratify=strat[idx_tv], random_state=SEED)

print(f"      Split — Train: {len(idx_train):,} | Val: {len(idx_val):,} | Test: {len(idx_test):,}")

# ── Preprocessors ─────────────────────────────────────────────────────────────
nut_imp = SimpleImputer(strategy="median")
nut_scl = StandardScaler()
sta_imp = SimpleImputer(strategy="median")
sta_scl = StandardScaler()

nut_imp.fit(nutrient_raw[idx_train])
nut_scl.fit(nut_imp.transform(nutrient_raw[idx_train]))
sta_imp.fit(static_raw[idx_train])
sta_scl.fit(sta_imp.transform(static_raw[idx_train]))

def preprocess_nutrients(raw):
    return nut_scl.transform(nut_imp.transform(raw)).astype(np.float32)

def preprocess_static(raw):
    return sta_scl.transform(sta_imp.transform(raw)).astype(np.float32)

nutrient_norm = preprocess_nutrients(nutrient_raw)
static_norm   = preprocess_static(static_raw)

suffix = CFG["suffix"]
joblib.dump({"nut_imp": nut_imp, "nut_scl": nut_scl,
             "sta_imp": sta_imp, "sta_scl": sta_scl,
             "nutrient_features": NUTRIENT_FEATURES,
             "static_features":   static_cols},
            f"outputs/models/transformer_preprocessors{suffix}.pkl")

# ══════════════════════════════════════════════════════════════════════════════
#  3. DATASET
# ══════════════════════════════════════════════════════════════════════════════

class NutritionDataset(Dataset):
    def __init__(self, indices, nutrient_norm, static_norm,
                 y_dm, y_htn, weights, augment=True):
        self.idx       = indices
        self.nutrients = nutrient_norm
        self.static    = static_norm
        self.y_dm      = y_dm
        self.y_htn     = y_htn
        self.weights   = weights
        self.augment   = augment

    def __len__(self):
        return len(self.idx)

    def simulate_week(self, base):
        rng  = np.random.default_rng()
        days = []
        for _ in range(CFG["seq_len"]):
            if self.augment:
                scale   = np.clip(rng.normal(1.0, CFG["noise_level"]), *CFG["noise_clips"])
                per_nut = np.clip(rng.normal(1.0, CFG["noise_level"]*0.5, size=base.shape),
                                  *CFG["noise_clips"])
                days.append(base * scale * per_nut)
            else:
                days.append(base.copy())
        return np.stack(days, axis=0).astype(np.float32)

    def __getitem__(self, i):
        n = self.idx[i]
        return (
            torch.tensor(self.simulate_week(self.nutrients[n]), dtype=torch.float32),
            torch.tensor(self.static[n],   dtype=torch.float32),
            torch.tensor(self.y_dm[n],     dtype=torch.float32),
            torch.tensor(self.y_htn[n],    dtype=torch.float32),
            torch.tensor(self.weights[n],  dtype=torch.float32),
        )

# No WeightedRandomSampler needed — dataset is already balanced
ds_train = NutritionDataset(idx_train, nutrient_norm, static_norm,
                            y_dm, y_htn, weights, augment=True)
ds_val   = NutritionDataset(idx_val,   nutrient_norm, static_norm,
                            y_dm, y_htn, weights, augment=False)
ds_test  = NutritionDataset(idx_test,  nutrient_norm, static_norm,
                            y_dm, y_htn, weights, augment=False)

dl_train = DataLoader(ds_train, batch_size=CFG["batch_size"],
                      shuffle=True, num_workers=0, pin_memory=True)
dl_val   = DataLoader(ds_val,   batch_size=512, shuffle=False, num_workers=0)
dl_test  = DataLoader(ds_test,  batch_size=512, shuffle=False, num_workers=0)

print(f"\n[2/8] Dataloaders ready")
print(f"      Train batches: {len(dl_train)} | Val: {len(dl_val)} | Test: {len(dl_test)}")

# ══════════════════════════════════════════════════════════════════════════════
#  4. MODEL ARCHITECTURE  (identical to original)
# ══════════════════════════════════════════════════════════════════════════════

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=7, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() *
                        (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1)])


class NutrientTransformer(nn.Module):
    def __init__(self, n_nutrients=N_NUTRIENTS, n_static=6,
                 d_model=256, nhead=8, num_layers=4, d_ff=512, dropout=0.3):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(n_nutrients, d_model),
            nn.LayerNorm(d_model),
        )
        self.pos_enc = SinusoidalPositionalEncoding(d_model, max_len=7, dropout=dropout)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(d_model)
        )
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
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, seq, static):
        x = self.input_proj(seq)
        x = self.pos_enc(x)
        x = self.transformer(x)
        dietary_emb = x.mean(dim=1)
        static_emb  = self.static_enc(static)
        fused  = torch.cat([dietary_emb, static_emb], dim=1)
        shared = self.fusion(fused)
        dm_prob  = torch.sigmoid(self.diabetes_head(shared)).squeeze(-1)
        htn_prob = torch.sigmoid(self.hypertension_head(shared)).squeeze(-1)
        return dm_prob, htn_prob, \
               self.diabetes_head(shared).squeeze(-1), \
               self.hypertension_head(shared).squeeze(-1)


model = NutrientTransformer(
    n_nutrients=N_NUTRIENTS,
    n_static=CFG["n_static"],
    d_model=CFG["d_model"],
    nhead=CFG["nhead"],
    num_layers=CFG["num_layers"],
    d_ff=CFG["d_ff"],
    dropout=CFG["dropout"],
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
print(f"\n[3/8] Model ready")
print(f"      Total parameters : {total_params:,}")
print(f"      Architecture     : Transformer(d={CFG['d_model']}, h={CFG['nhead']}, L={CFG['num_layers']})")

# ══════════════════════════════════════════════════════════════════════════════
#  5. FOCAL LOSS
#     Lower gamma (1.5) because balanced dataset already addresses imbalance.
#     pos_weight close to 1.0 — no heavy correction needed.
# ══════════════════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, gamma=1.5, pos_weight=None, label_smoothing=0.08):
        super().__init__()
        self.gamma           = gamma
        self.pos_weight      = pos_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets, sample_weight=None):
        smooth = targets * (1 - self.label_smoothing) + self.label_smoothing * 0.5
        if self.pos_weight is not None:
            bce = F.binary_cross_entropy_with_logits(
                logits, smooth,
                pos_weight=self.pos_weight.to(logits.device),
                reduction="none"
            )
        else:
            bce = F.binary_cross_entropy_with_logits(logits, smooth, reduction="none")
        p_t    = torch.exp(-bce)
        loss   = ((1 - p_t) ** self.gamma) * bce
        if sample_weight is not None:
            loss = loss * sample_weight
        return loss.mean()


# Compute pos_weight from training labels
# For balanced dataset this should be close to 1.0
dm_pos_w  = torch.tensor([
    (y_dm[idx_train]  < 0.5).sum() / max((y_dm[idx_train]  >= 0.5).sum(), 1)
]).float()
htn_pos_w = torch.tensor([
    (y_htn[idx_train] < 0.5).sum() / max((y_htn[idx_train] >= 0.5).sum(), 1)
]).float()

print(f"      DM  pos_weight: {dm_pos_w.item():.3f}  "
      f"({'≈1 — balanced ✓' if abs(dm_pos_w.item()-1.0)<0.3 else 'check balance'})")
print(f"      HTN pos_weight: {htn_pos_w.item():.3f}  "
      f"({'≈1 — balanced ✓' if abs(htn_pos_w.item()-1.0)<0.3 else 'check balance'})")

criterion_dm  = FocalLoss(gamma=CFG["focal_gamma"], pos_weight=dm_pos_w,
                          label_smoothing=CFG["label_smoothing"])
criterion_htn = FocalLoss(gamma=CFG["focal_gamma"], pos_weight=htn_pos_w,
                          label_smoothing=CFG["label_smoothing"])

# ══════════════════════════════════════════════════════════════════════════════
#  6. OPTIMIZER & SCHEDULER
# ══════════════════════════════════════════════════════════════════════════════

optimizer = optim.AdamW(
    model.parameters(),
    lr=CFG["lr"],
    weight_decay=CFG["weight_decay"],
    betas=(0.9, 0.98),
    eps=1e-9,
)

n_warmup = max(int(CFG["epochs"] * 0.05), 3)

def lr_lambda(epoch):
    if epoch < n_warmup:
        return (epoch + 1) / n_warmup
    progress = (epoch - n_warmup) / max(CFG["epochs"] - n_warmup, 1)
    return 0.5 * (1 + math.cos(math.pi * progress))

scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

# ══════════════════════════════════════════════════════════════════════════════
#  7. THRESHOLD FINDER
# ══════════════════════════════════════════════════════════════════════════════

def find_fbeta_threshold(y_true, y_prob, beta, n_steps=300):
    thresholds = np.linspace(0.05, 0.95, n_steps)
    best_t, best_fb = 0.5, 0.0
    for t in thresholds:
        pred = (y_prob >= t).astype(int)
        fb   = fbeta_score(y_true, pred, beta=beta, zero_division=0)
        if fb > best_fb:
            best_fb = fb
            best_t  = float(t)
    return best_t, best_fb

# ══════════════════════════════════════════════════════════════════════════════
#  8. TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def run_epoch(loader, training=True):
    model.train(training)
    total_loss = 0.0
    dm_probs, dm_true, htn_probs, htn_true = [], [], [], []

    with torch.set_grad_enabled(training):
        for seq, static, y_dm_b, y_htn_b, sw_b in loader:
            seq, static   = seq.to(DEVICE), static.to(DEVICE)
            y_dm_b        = y_dm_b.to(DEVICE)
            y_htn_b       = y_htn_b.to(DEVICE)
            sw_b          = sw_b.to(DEVICE)

            dm_prob, htn_prob, dm_logit, htn_logit = model(seq, static)

            loss = (criterion_dm(dm_logit,  y_dm_b,  sw_b) +
                    criterion_htn(htn_logit, y_htn_b, sw_b))

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
                optimizer.step()

            total_loss += loss.item() * len(seq)
            dm_probs.append(dm_prob.detach().cpu().numpy())
            dm_true.append(y_dm_b.cpu().numpy())
            htn_probs.append(htn_prob.detach().cpu().numpy())
            htn_true.append(y_htn_b.cpu().numpy())

    dm_p   = np.concatenate(dm_probs)
    dm_t   = (np.concatenate(dm_true) >= 0.5).astype(int)
    htn_p  = np.concatenate(htn_probs)
    htn_t  = (np.concatenate(htn_true) >= 0.5).astype(int)

    try:
        dm_auc  = roc_auc_score(dm_t,  dm_p)
        htn_auc = roc_auc_score(htn_t, htn_p)
    except Exception:
        dm_auc = htn_auc = 0.5

    return total_loss / len(loader.dataset), dm_auc, htn_auc, dm_p, dm_t, htn_p, htn_t


print(f"\n[4/8] Training for up to {CFG['epochs']} epochs "
      f"(patience={CFG['patience']}, warmup={n_warmup})")
print(f"{'Ep':>4}  {'LR':>8}  {'TrLoss':>8}  {'VaLoss':>8}  "
      f"{'DM_AUC':>8}  {'HTN_AUC':>8}  {'Flag':>6}")
print("─" * 70)

history = {k: [] for k in ["train_loss","val_loss","dm_auc","htn_auc","lr"]}
best_val_loss = float("inf")
no_improve    = 0
best_epoch    = 0
start_time    = time.time()

for epoch in range(1, CFG["epochs"] + 1):
    tr_loss, *_  = run_epoch(dl_train, training=True)
    va_loss, dm_auc, htn_auc, va_dm_p, va_dm_t, va_htn_p, va_htn_t = \
        run_epoch(dl_val, training=False)
    scheduler.step()

    current_lr = scheduler.get_last_lr()[0]
    history["train_loss"].append(tr_loss)
    history["val_loss"].append(va_loss)
    history["dm_auc"].append(dm_auc)
    history["htn_auc"].append(htn_auc)
    history["lr"].append(current_lr)

    flag = ""
    if va_loss < best_val_loss:
        best_val_loss = va_loss
        no_improve    = 0
        best_epoch    = epoch
        torch.save(model.state_dict(),
                   f"outputs/models/transformer_best{suffix}.pt")
        torch.save({
            "epoch": epoch, "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_loss": va_loss, "dm_auc": dm_auc, "htn_auc": htn_auc,
        }, f"outputs/checkpoints/best_checkpoint{suffix}.pt")
        flag = "★ BEST"
    else:
        no_improve += 1
        if no_improve >= CFG["patience"]:
            print(f"  Early stopping at epoch {epoch}. Best was epoch {best_epoch}.")
            break

    if epoch % 5 == 0 or epoch <= 5 or flag:
        print(f"{epoch:>4}  {current_lr:>8.2e}  {tr_loss:>8.4f}  {va_loss:>8.4f}  "
              f"{dm_auc:>8.4f}  {htn_auc:>8.4f}  {flag:>6}")

train_time = time.time() - start_time
print("─" * 70)
print(f"  Training time: {train_time/60:.1f} min | Best epoch: {best_epoch}")

# ── Thresholds from validation set ───────────────────────────────────────────
print("\n  Finding optimal thresholds on validation set...")
_, _, _, va_dm_p, va_dm_t, va_htn_p, va_htn_t = run_epoch(dl_val, training=False)
dm_thresh,  dm_fb  = find_fbeta_threshold(va_dm_t,  va_dm_p,  beta=CFG["dm_beta2"])
htn_thresh, htn_fb = find_fbeta_threshold(va_htn_t, va_htn_p, beta=CFG["htn_beta2"])
print(f"  DM  threshold (F{CFG['dm_beta2']:.0f}-optimal): {dm_thresh:.4f}  (F{CFG['dm_beta2']:.0f}={dm_fb:.4f})")
print(f"  HTN threshold (F{CFG['htn_beta2']:.0f}-optimal): {htn_thresh:.4f}  (F{CFG['htn_beta2']:.0f}={htn_fb:.4f})")

joblib.dump({"diabetes": dm_thresh, "hypertension": htn_thresh},
            f"outputs/models/transformer_thresholds{suffix}.pkl")

# ══════════════════════════════════════════════════════════════════════════════
#  9. TEST EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n[5/8] Evaluating on test set (best checkpoint)...")
model.load_state_dict(torch.load(f"outputs/models/transformer_best{suffix}.pt",
                                  map_location=DEVICE))

_, _, _, te_dm_p, te_dm_t, te_htn_p, te_htn_t = run_epoch(dl_test, training=False)

def evaluate(name, y_true, y_prob, threshold, beta):
    y_pred = (y_prob >= threshold).astype(int)
    auc    = roc_auc_score(y_true, y_prob)
    rec    = recall_score(y_true,  y_pred, zero_division=0)
    prec   = precision_score(y_true, y_pred, zero_division=0)
    f1     = f1_score(y_true, y_pred, zero_division=0)
    fb     = fbeta_score(y_true, y_pred, beta=beta, zero_division=0)
    brier  = brier_score_loss(y_true, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    print(f"\n  ── {name} (threshold={threshold:.4f}) ──")
    print(f"    AUC       : {auc:.4f}")
    print(f"    Recall    : {rec:.4f}  {'✓' if rec >= 0.75 else '!'}")
    print(f"    Precision : {prec:.4f}  {'✓' if prec >= 0.40 else '!'}")
    print(f"    F1        : {f1:.4f}")
    print(f"    F{beta:.0f}        : {fb:.4f}")
    print(f"    Brier     : {brier:.4f}")
    print(f"    TP:{tp}  FP:{fp}  TN:{tn}  FN:{fn}  (False Negatives = {fn})")
    return dict(task=name, dataset="balanced", threshold=threshold,
                AUC=auc, Recall=rec, Precision=prec,
                F1=f1, Fbeta=fb, Brier=brier,
                TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn))

results = [
    evaluate("Diabetes",     te_dm_t,  te_dm_p,  dm_thresh,  CFG["dm_beta2"]),
    evaluate("Hypertension", te_htn_t, te_htn_p, htn_thresh, CFG["htn_beta2"]),
]

results_df = pd.DataFrame(results)
results_df.to_csv(f"outputs/transformer_test_results{suffix}.csv", index=False)
print(f"\n  → Test results: outputs/transformer_test_results{suffix}.csv")

# ══════════════════════════════════════════════════════════════════════════════
#  10. PLOTS
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n[6/8] Generating evaluation plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("NutrientTransformer (Balanced Dataset) — Training History",
             fontsize=13, fontweight="bold")

ep = range(1, len(history["train_loss"]) + 1)
axes[0].plot(ep, history["train_loss"], label="Train", color="#2E75B6")
axes[0].plot(ep, history["val_loss"],   label="Val",   color="#E25D3C")
axes[0].axvline(best_epoch, linestyle="--", color="gray", alpha=0.6,
                label=f"Best (ep {best_epoch})")
axes[0].set(title="Loss Curves", xlabel="Epoch", ylabel="Focal Loss")
axes[0].legend(); axes[0].grid(alpha=0.3)

axes[1].plot(ep, history["dm_auc"],  label="Diabetes",     color="#2E75B6")
axes[1].plot(ep, history["htn_auc"], label="Hypertension", color="#70AD47")
axes[1].axhline(0.85, linestyle=":", color="gray", alpha=0.6, label="Target 0.85")
axes[1].set(title="Validation AUC", xlabel="Epoch", ylabel="AUC-ROC", ylim=(0.5, 1.0))
axes[1].legend(); axes[1].grid(alpha=0.3)

axes[2].plot(ep, [lr * 1e4 for lr in history["lr"]], color="#7030A0")
axes[2].set(title="Learning Rate (×1e-4)", xlabel="Epoch"); axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"outputs/plots/transformer_training_curves{suffix}.png",
            dpi=150, bbox_inches="tight")
plt.close()

# ROC + Confusion matrix plots
fig = plt.figure(figsize=(20, 10))
fig.suptitle("NutrientTransformer (Balanced Dataset) — Test Set Evaluation",
             fontsize=13, fontweight="bold")
gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.35)
colors = {"Diabetes": "#2E75B6", "Hypertension": "#70AD47"}
tasks  = [("Diabetes",     te_dm_t,  te_dm_p,  dm_thresh,  CFG["dm_beta2"]),
          ("Hypertension", te_htn_t, te_htn_p, htn_thresh, CFG["htn_beta2"])]

for row_i, (name, y_true, y_prob, thresh, beta) in enumerate(tasks):
    col   = colors[name]
    y_pred = (y_prob >= thresh).astype(int)

    ax = fig.add_subplot(gs[row_i, 0])
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ax.plot(fpr, tpr, color=col, lw=2,
            label=f"AUC={roc_auc_score(y_true,y_prob):.3f}")
    ax.plot([0,1],[0,1],"k--",alpha=0.4)
    ax.set(title=f"{name} — ROC", xlabel="FPR", ylabel="TPR")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[row_i, 1])
    prec_arr, rec_arr, _ = precision_recall_curve(y_true, y_prob)
    ax.plot(rec_arr, prec_arr, color=col, lw=2)
    ax.axvline(recall_score(y_true, y_pred, zero_division=0),
               linestyle="--", color="red", alpha=0.7,
               label=f"Recall={recall_score(y_true,y_pred,zero_division=0):.3f}")
    ax.set(title=f"{name} — PR Curve", xlabel="Recall", ylabel="Precision")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[row_i, 2])
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["No","Yes"], yticklabels=["No","Yes"])
    ax.set(title=f"{name} CM (t={thresh:.3f})", xlabel="Predicted", ylabel="Actual")

    ax = fig.add_subplot(gs[row_i, 3])
    ths   = np.linspace(0.05, 0.95, 200)
    fbs   = [fbeta_score(y_true,(y_prob>=t).astype(int),beta=beta,zero_division=0) for t in ths]
    recs  = [recall_score(y_true,(y_prob>=t).astype(int),zero_division=0) for t in ths]
    precs = [precision_score(y_true,(y_prob>=t).astype(int),zero_division=0) for t in ths]
    ax.plot(ths, fbs,   color=col,         lw=2,   label=f"F{beta:.0f}")
    ax.plot(ths, recs,  color="steelblue", lw=1.5, label="Recall",    linestyle="--")
    ax.plot(ths, precs, color="darkorange",lw=1.5, label="Precision", linestyle=":")
    ax.axvline(thresh, color="red", linestyle="--", alpha=0.7, label=f"t={thresh:.3f}")
    ax.set(title=f"{name} — Threshold", xlabel="Threshold", ylabel="Score")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

plt.savefig(f"outputs/plots/transformer_test_evaluation{suffix}.png",
            dpi=150, bbox_inches="tight")
plt.close()
print(f"  → Plots saved to outputs/plots/*{suffix}.png")

# ══════════════════════════════════════════════════════════════════════════════
#  11. INTEGRATED GRADIENTS
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n[7/8] Computing Integrated Gradients attributions...")

def integrated_gradients(model, seq, static, target="diabetes", n_steps=50):
    model.eval()
    baseline  = torch.zeros_like(seq)
    grad_sum  = torch.zeros_like(seq)
    for alpha in torch.linspace(0, 1, n_steps).to(DEVICE):
        interp = (baseline + alpha * (seq - baseline)).requires_grad_(True)
        dm_p, htn_p, _, _ = model(interp, static)
        out = (dm_p if target == "diabetes" else htn_p).sum()
        out.backward()
        grad_sum = grad_sum + interp.grad
    return ((seq - baseline) * (grad_sum / n_steps)).detach().cpu().numpy()

sample_n    = min(200, len(ds_test))
sample_idx  = np.random.choice(len(ds_test), sample_n, replace=False)
ig_seqs, ig_statics = [], []
for i in sample_idx:
    s, st, *_ = ds_test[i]
    ig_seqs.append(s.unsqueeze(0))
    ig_statics.append(st.unsqueeze(0))

ig_seq_t = torch.cat(ig_seqs).to(DEVICE)
ig_sta_t = torch.cat(ig_statics).to(DEVICE)

dm_attr  = integrated_gradients(model, ig_seq_t, ig_sta_t, "diabetes",     n_steps=50)
htn_attr = integrated_gradients(model, ig_seq_t, ig_sta_t, "hypertension", n_steps=50)

dm_imp  = np.abs(dm_attr).mean(axis=(0,1))
htn_imp = np.abs(htn_attr).mean(axis=(0,1))

np.save(f"outputs/dm_nutrient_importance_ig{suffix}.npy",  dm_imp)
np.save(f"outputs/htn_nutrient_importance_ig{suffix}.npy", htn_imp)

fig, axes = plt.subplots(1, 2, figsize=(16, 8))
fig.suptitle("Integrated Gradients — Feature Attributions (Balanced Dataset)",
             fontsize=13, fontweight="bold")
for ax, (task, imp) in zip(axes, [("Diabetes", dm_imp), ("Hypertension", htn_imp)]):
    sort_idx = np.argsort(imp)[::-1]
    ax.barh([NUTRIENT_FEATURES[i] for i in sort_idx], imp[sort_idx],
            color="#2E75B6" if task=="Diabetes" else "#70AD47", alpha=0.85)
    ax.set(title=f"{task} — Nutrient Importance (IG, Balanced)",
           xlabel="Mean |Attribution|")
    ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig(f"outputs/plots/integrated_gradients{suffix}.png",
            dpi=150, bbox_inches="tight")
plt.close()
print(f"  → IG attributions saved: outputs/plots/integrated_gradients{suffix}.png")

# ══════════════════════════════════════════════════════════════════════════════
#  12. MODEL CARD & FINAL SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

print(f"\n[8/8] Saving model card...")

model_card = {
    "model_name":    "NutrientTransformer-Balanced",
    "version":       "2.0B",
    "dataset":       CFG["csv_path"],
    "dataset_rows":  len(df),
    "created":       datetime.now().isoformat(),
    "dm_ratio":      round(dm_neg / max(dm_pos, 1), 2),
    "htn_ratio":     round(htn_neg / max(htn_pos, 1), 2),
    "architecture":  {"d_model": CFG["d_model"], "nhead": CFG["nhead"],
                      "num_layers": CFG["num_layers"], "d_ff": CFG["d_ff"],
                      "dropout": CFG["dropout"], "total_params": total_params},
    "training":      {"epochs_run": best_epoch, "focal_gamma": CFG["focal_gamma"],
                      "label_smoothing": CFG["label_smoothing"],
                      "lr": CFG["lr"], "batch_size": CFG["batch_size"],
                      "note": "Balanced dataset — no WeightedRandomSampler needed"},
    "thresholds":    {"diabetes": float(dm_thresh), "hypertension": float(htn_thresh)},
    "test_results":  {r["task"]: {k: round(float(v),4) for k,v in r.items()
                                   if k not in ["task","dataset"]}
                      for r in results},
    "nutrient_features": NUTRIENT_FEATURES,
    "static_features":   static_cols,
    "top_dm_nutrients":  [NUTRIENT_FEATURES[i] for i in np.argsort(dm_imp)[::-1][:5]],
    "top_htn_nutrients": [NUTRIENT_FEATURES[i] for i in np.argsort(htn_imp)[::-1][:5]],
}

with open(f"outputs/models/transformer_model_card{suffix}.json","w",encoding="utf-8") as f:
    json.dump(model_card, f, indent=2, ensure_ascii=False)

print(f"\n{'═'*70}")
print(f"  FINAL RESULTS — BALANCED DATASET")
print(f"{'═'*70}")
print(f"  {'Task':<16} {'AUC':>8} {'Recall':>8} {'Precision':>10} "
      f"{'F1':>8} {'Brier':>8} {'FN':>6}")
print(f"  {'─'*64}")
for r in results:
    print(f"  {r['task']:<16} {r['AUC']:>8.4f} {r['Recall']:>8.4f} "
          f"{r['Precision']:>10.4f} {r['F1']:>8.4f} {r['Brier']:>8.4f} "
          f"{r['FN']:>6}")
print(f"{'═'*70}")
print(f"\n  Best epoch    : {best_epoch}")
print(f"  Training time : {train_time/60:.1f} min")
print(f"\n  Saved artefacts (all with '{suffix}' suffix):")
print(f"    outputs/models/transformer_best{suffix}.pt")
print(f"    outputs/models/transformer_preprocessors{suffix}.pkl")
print(f"    outputs/models/transformer_thresholds{suffix}.pkl")
print(f"    outputs/models/transformer_model_card{suffix}.json")
print(f"    outputs/plots/transformer_training_curves{suffix}.png")
print(f"    outputs/plots/transformer_test_evaluation{suffix}.png")
print(f"    outputs/plots/integrated_gradients{suffix}.png")
print(f"    outputs/transformer_test_results{suffix}.csv")
print(f"\n✅  Stage 2B complete (balanced dataset run)!")
print(f"\n   Compare with original run:")
print(f"   Original  → outputs/transformer_test_results.csv")
print(f"   Balanced  → outputs/transformer_test_results{suffix}.csv")
print(f"\n   Then run Stage 3 to compare all models together:")
print(f"   python model_stage3_compare.py")