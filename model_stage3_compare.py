"""
Stage 3 — Fair comparison of the deployed models
================================================
Models compared
    xgboost (diabetes)      xgboost (hypertension)
    transformer_original    transformer_balanced

What is different from the first Stage 3, and why
-------------------------------------------------
1. REAL participants only.  The balanced CSV contains thousands of synthetic rows.  Synthetic rows are
   generated per class, so they are easy to separate and make a balanced-data model look better than
   it is.  Every number below is computed on real NHANES participants that the model never trained on.
2. Diabetes means DIABETES (HbA1c >= 6.5 or doctor-diagnosed) for every model.  The Stage 2 scripts
   gave pre-diabetic rows a soft label of 0.6 and then scored "label >= 0.5" as positive, so the
   Transformer was being scored on diabetes + pre-diabetes.  Here all models use the same hard label.
3. Each model is tested on ITS OWN held-out split, rebuilt exactly as its training script built it.
   (The models were trained on different splits, so no single test set is unseen by all of them.)
4. Decision thresholds are re-tuned the same way for every model: F2 for diabetes, F1.5 for
   hypertension, on the real-only VALIDATION rows (never on test rows).
5. 95% bootstrap intervals on AUC, so you can see which differences are real and which are noise.

Outputs (in ./outputs)
    stage3_comparison.csv, plots/stage3_roc.png, plots/stage3_metrics.png,
    models/final_config.json   <- the API reads this to choose the model and threshold per disease

Run (from the project folder, with nutrient_model.py next to this file):
    python model_stage3_compare.py
"""

import os
import sys
import json
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# Windows consoles default to cp1252 and crash on the box-drawing characters used below.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (roc_auc_score, roc_curve, recall_score, precision_score,
                             f1_score, fbeta_score, brier_score_loss, confusion_matrix)

import nutrient_model as nm

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════════
SEED = 42                       # the seed used in Stage 1 and Stage 2
N_BOOT = 1000
BETA = {"diabetes": 2.0, "hypertension": 1.5}
FORCE_CHOICE = {"diabetes": None, "hypertension": None}   # e.g. {"diabetes": "xgboost", ...}

# CSV each Transformer was trained on (row order must be unchanged since training)
TRANSFORMER_CSV = {
    "transformer_original": "nhanes_merged_dataset_full.csv",
    "transformer_balanced": "nhanes_merged_dataset_balanced_full.csv",
}
# CSV each XGBoost model was trained on.  Stage 1 now trains on real participants
# only, using a 64/16/20 split saved in outputs/models/split_manifest_<task>.json.
XGB_CSV = {
    "diabetes": "nhanes_merged_dataset.csv",
    "hypertension": "nhanes_merged_dataset.csv",
}
LABEL_COL = {"diabetes": "diabetes_label", "hypertension": "hypertension_label"}

OUT_DIR = os.path.join(nm.HERE, "outputs")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
MODEL_DIR = os.path.join(OUT_DIR, "models")
for _d in (PLOT_DIR, MODEL_DIR):
    os.makedirs(_d, exist_ok=True)

COLORS = {"xgboost": "#2E75B6", "transformer_original": "#E25D3C", "transformer_balanced": "#70AD47"}


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def hard_label(df, col):
    """Same rule as Stage 1 / Stage 2: positive if label >= 0.5, missing counts as negative."""
    return (df[col].fillna(-1) >= 0.5).astype(int).values


def synthetic_mask(df):
    m = np.zeros(len(df), dtype=bool)
    for col in ("cycle", "participant_id"):
        if col in df.columns:
            m |= df[col].astype(str).str.startswith("aug").values
    return m


def tune_threshold(y, p, beta):
    grid = np.linspace(0.02, 0.98, 193)
    scores = [fbeta_score(y, (p >= t).astype(int), beta=beta, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def evaluate(y, p, thr, beta):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(
        AUC=roc_auc_score(y, p),
        Recall=recall_score(y, pred, zero_division=0),
        Precision=precision_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        Fbeta=fbeta_score(y, pred, beta=beta, zero_division=0),
        Brier=brier_score_loss(y, p),
        TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn),
    )


def bootstrap_auc(y, p, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    aucs = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        aucs.append(roc_auc_score(y[idx], p[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return float(lo), float(hi)


def hint(filename):
    stem = os.path.splitext(filename)[0].split("_v")[0]
    found = nm.find_candidates(stem + "*")
    if found:
        print("        files with a similar name:")
        for f in found[:6]:
            print("          ", os.path.basename(f))
    print("        -> edit the file names at the top of nutrient_model.py if yours differ.")


def load_manifest_splits(task, df):
    """Exact folds written by Stage 1, matched back by participant_id."""
    path = nm.locate(f"split_manifest_{task}.json", required=False)
    if not path or "participant_id" not in df.columns:
        return None
    try:
        with open(path, encoding="utf-8") as f:
            manifest = json.load(f)
        ids = manifest["participant_ids"]
    except Exception:
        return None
    pos = {pid: i for i, pid in enumerate(df["participant_id"].astype(str))}
    splits = []
    for name in ("train", "val", "test"):
        idx = np.array([pos[p] for p in ids[name] if p in pos], dtype=int)
        if len(idx) == 0:
            return None
        splits.append(idx)
    print(f"  split source : {os.path.basename(path)}")
    return splits[0], splits[1], splits[2]


def record(rows, curves, model_key, task, y, p, thr, beta, n_syn, auc_all, extra=None):
    m = evaluate(y, p, thr, beta)
    lo, hi = bootstrap_auc(y, p)
    row = dict(task=task, model=model_key, n_test=len(y), n_pos=int(y.sum()),
               threshold=round(thr, 3), beta=beta, AUC_lo=lo, AUC_hi=hi,
               AUC_all_rows=auc_all, synthetic_rows_excluded=n_syn, **m)
    if extra:
        row.update(extra)
    rows.append(row)
    curves[(model_key, task)] = (y, p)


# ══════════════════════════════════════════════════════════════════════════════
#  TRANSFORMERS
# ══════════════════════════════════════════════════════════════════════════════
def run_transformer(key, csv_name, rows, curves, thr_table):
    print(f"\n── {key} " + "─" * (60 - len(key)))
    try:
        bundle = nm.load_transformer_bundle(nm.TRANSFORMER_FILES[key], "cpu")
        csv_path = nm.locate(csv_name)
    except FileNotFoundError as e:
        print(f"  [skip] {e}")
        hint(nm.TRANSFORMER_FILES[key]["weights"])
        return

    df = pd.read_csv(csv_path).rename(columns=nm.COL_MAP)
    df = df.dropna(subset=["diabetes_label", "hypertension_label"], how="all").reset_index(drop=True)
    miss = [c for c in bundle["nutrient_features"] + bundle["static_features"] if c not in df.columns]
    if miss:
        print(f"  [skip] {os.path.basename(csv_path)} lacks columns the model needs: {miss}")
        return

    dm, ht = hard_label(df, "diabetes_label"), hard_label(df, "hypertension_label")
    syn = synthetic_mask(df)

    # split rebuilt exactly as in Stage 2 (stratified on the DM x HTN combination)
    strat = dm * 2 + ht
    idx = np.arange(len(df))
    idx_tv, idx_test = train_test_split(idx, test_size=0.20, stratify=strat, random_state=SEED)
    idx_train, idx_val = train_test_split(idx_tv, test_size=0.20, stratify=strat[idx_tv], random_state=SEED)
    print(f"  data      : {os.path.basename(csv_path)}  ({len(df):,} rows, {syn.sum():,} synthetic)")
    print(f"  split     : train {len(idx_train):,} | val {len(idx_val):,} | test {len(idx_test):,}  "
          f"(Stage 2 should have printed the same numbers)")

    # what Stage 2 actually scored as "diabetes"
    if "hba1c_pct" in df.columns:
        pre = ((df["hba1c_pct"] >= 5.7) & (df["hba1c_pct"] < 6.5)).values & (dm == 0)
        n_te = len(idx_test)
        both = (dm | pre)[idx_test].sum()
        print(f"  label check (test rows): true diabetes {dm[idx_test].sum():,} ({dm[idx_test].mean():.1%}) | "
              f"diabetes OR pre-diabetes {both:,} ({both / n_te:.1%})  "
              f"<- Stage 2 scored the second number")

    sel = np.concatenate([idx_val, idx_test])
    seq_raw = np.repeat(df[bundle["nutrient_features"]].values[sel][:, None, :], nm.SEQ_LEN, axis=1)
    sta_raw = df[bundle["static_features"]].values[sel]
    seq_n, sta_n = nm.normalise(bundle, seq_raw, sta_raw)
    p_dm, p_ht = nm.predict_normalised(bundle, seq_n, sta_n)
    nv = len(idx_val)

    val_real, test_real = ~syn[idx_val], ~syn[idx_test]
    thr_table.setdefault(key, {})
    for task, y_all, p_all in (("diabetes", dm, p_dm), ("hypertension", ht, p_ht)):
        thr = tune_threshold(y_all[idx_val][val_real], p_all[:nv][val_real], BETA[task])
        y_te, p_te = y_all[idx_test][test_real], p_all[nv:][test_real]
        auc_all = roc_auc_score(y_all[idx_test], p_all[nv:])
        record(rows, curves, key, task, y_te, p_te, thr, BETA[task],
               int((~test_real).sum()), auc_all)
        thr_table[key][task] = thr


# ══════════════════════════════════════════════════════════════════════════════
#  XGBOOST
# ══════════════════════════════════════════════════════════════════════════════
def run_xgb(task, rows, curves, thr_table):
    print(f"\n── xgboost / {task} " + "─" * (50 - len(task)))
    files = nm.XGB_FILES[task]
    try:
        model = joblib.load(nm.locate(files["model"]))
        prep = joblib.load(nm.locate(files["prep"]))
        csv_path = nm.locate(XGB_CSV[task])
    except FileNotFoundError as e:
        print(f"  [skip] {e}")
        hint(files["model"])
        return

    df = pd.read_csv(csv_path)
    # Stage 1 drops rows without this task's label before splitting, so do the same here.
    df = df.dropna(subset=[LABEL_COL[task]]).reset_index(drop=True)
    y = hard_label(df, LABEL_COL[task])
    syn = synthetic_mask(df)

    # Prefer the exact folds saved by Stage 1.  Fall back to the same split recipe.
    split = load_manifest_splits(task, df)
    if split is not None:
        idx_train, idx_val, idx_test = split
    else:
        idx = np.arange(len(df))
        idx_tv, idx_test = train_test_split(idx, test_size=0.20, stratify=y, random_state=SEED)
        idx_train, idx_val = train_test_split(
            idx_tv, test_size=0.20, stratify=y[idx_tv], random_state=SEED)
    print(f"  data      : {os.path.basename(csv_path)}  ({len(df):,} rows, {syn.sum():,} synthetic)")
    print(f"  split     : train {len(idx_train):,} | val {len(idx_val):,} | test {len(idx_test):,}  "
          f"<- compare with the 'Test:' line Stage 1 printed for this task")

    feat = list(getattr(prep, "feature_names_in_", []))
    if not feat:
        print("  note: preprocessor has no stored column names; using the default 24-column list")
        feat = nm.XGB_DEFAULT_FEATURES
    missing = [c for c in feat if c not in df.columns]
    if missing:
        print(f"  WARNING: columns the model expects but this CSV lacks (filled with medians): {missing}")
    X = df.reindex(columns=feat)
    p = model.predict_proba(prep.transform(X))[:, 1]

    # sanity check that the split was reproduced: a 400-tree XGBoost fits its own training rows
    # far better than unseen rows.  A gap near zero means the 'test' rows were probably in training.
    gap = roc_auc_score(y[idx_train], p[idx_train]) - roc_auc_score(y[idx_test], p[idx_test])
    flag = "OK" if gap > 0.02 else "SUSPICIOUS - the split probably differs from Stage 1"
    print(f"  split check: train AUC - test AUC = {gap:+.3f}  [{flag}]")

    val_real, test_real = ~syn[idx_val], ~syn[idx_test]
    thr = tune_threshold(y[idx_val][val_real], p[idx_val][val_real], BETA[task])
    saved = nm.locate(files.get("threshold", ""), required=False)
    if saved:
        try:
            print(f"  (threshold file found: {float(joblib.load(saved)):.3f}; "
                  f"re-tuned on real validation rows: {thr:.3f})")
        except Exception:
            pass
    # Persist the tuned threshold so the API can use it even without final_config.json.
    thr_path = os.path.join(MODEL_DIR, os.path.basename(files["threshold"]))
    joblib.dump(float(thr), thr_path)
    print(f"  threshold saved -> {thr_path}")
    record(rows, curves, "xgboost", task, y[idx_test][test_real], p[idx_test][test_real],
           thr, BETA[task], int((~test_real).sum()), roc_auc_score(y[idx_test], p[idx_test]),
           extra=dict(split_gap=round(gap, 3)))
    thr_table.setdefault("xgboost", {})[task] = thr


# ══════════════════════════════════════════════════════════════════════════════
#  OUTPUTS
# ══════════════════════════════════════════════════════════════════════════════
def make_plots(df, curves):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, task in zip(axes, ("diabetes", "hypertension")):
        for (model_key, t), (y, p) in curves.items():
            if t != task:
                continue
            fpr, tpr, _ = roc_curve(y, p)
            auc = roc_auc_score(y, p)
            ax.plot(fpr, tpr, lw=2.2, color=COLORS.get(model_key, "gray"),
                    label=f"{model_key} (AUC {auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
        ax.set(title=f"{task.capitalize()} - real held-out participants",
               xlabel="False positive rate", ylabel="True positive rate")
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "stage3_roc.png"), dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, task in zip(axes, ("diabetes", "hypertension")):
        sub = df[df.task == task].reset_index(drop=True)
        if sub.empty:
            continue
        x = np.arange(len(sub))
        w = 0.2
        err = np.array([sub.AUC - sub.AUC_lo, sub.AUC_hi - sub.AUC])
        ax.bar(x - 1.5 * w, sub.AUC, w, yerr=err, capsize=3, label="AUC (95% CI)", color="#2E75B6")
        ax.bar(x - 0.5 * w, sub.Recall, w, label="Recall", color="#70AD47")
        ax.bar(x + 0.5 * w, sub.Precision, w, label="Precision", color="#ED7D31")
        ax.bar(x + 1.5 * w, sub.F1, w, label="F1", color="#7F7F7F")
        ax.set_xticks(x)
        ax.set_xticklabels(sub.model, rotation=12)
        ax.set(title=f"{task.capitalize()} - at the validation-tuned threshold", ylim=(0, 1.05))
        ax.legend(fontsize=8, ncol=4, loc="upper center")
        ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "stage3_metrics.png"), dpi=150)
    plt.close()


def choose(df, task):
    sub = df[df.task == task].sort_values("AUC", ascending=False)
    forced = FORCE_CHOICE.get(task)
    if forced and forced in set(sub.model):
        return forced, "forced by FORCE_CHOICE"
    best = sub.iloc[0]
    tied = sub[(sub.AUC_hi >= best.AUC_lo) & (sub.model != best.model)].model.tolist()
    why = "highest AUC on real held-out participants"
    if tied:
        why += f" (statistically tied with: {', '.join(tied)} - the 95% intervals overlap)"
    return best.model, why


def main():
    print("═" * 72)
    print("  Stage 3 - fair comparison (real participants only, diabetes = diabetes)")
    print("═" * 72)
    print("  search folders:")
    for d in nm.search_dirs():
        print("   ", d)

    rows, curves, thr_table = [], {}, {}
    for key, csv_name in TRANSFORMER_CSV.items():
        run_transformer(key, csv_name, rows, curves, thr_table)
    for task in ("diabetes", "hypertension"):
        run_xgb(task, rows, curves, thr_table)

    if not rows:
        raise SystemExit("\nNo model could be evaluated - see the [skip] messages above.")

    df = pd.DataFrame(rows).sort_values(["task", "AUC"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(os.path.join(OUT_DIR, "stage3_comparison.csv"), index=False)

    show = df.copy()
    show["AUC (95% CI)"] = show.apply(lambda r: f"{r.AUC:.3f} ({r.AUC_lo:.3f}-{r.AUC_hi:.3f})", axis=1)
    cols = ["task", "model", "n_test", "n_pos", "AUC (95% CI)", "Recall", "Precision", "F1",
            "Fbeta", "FN", "FP", "threshold", "AUC_all_rows"]
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print("\n" + "═" * 72)
    print("  RESULTS  (real held-out participants; thresholds tuned on real validation rows)")
    print("═" * 72)
    print(show[cols].round(3).to_string(index=False))
    print("\n  AUC_all_rows = AUC on the model's whole test split INCLUDING synthetic rows.")
    print("  A large gap between AUC_all_rows and AUC means synthetic rows were flattering the model.")

    make_plots(df, curves)

    final = {"created": datetime.now().isoformat(timespec="seconds"),
             "protocol": "real held-out NHANES rows; diabetes = HbA1c>=6.5 or diagnosed; "
                         "thresholds tuned on real validation rows (F2 diabetes, F1.5 hypertension)",
             "thresholds": {k: {t: round(v, 4) for t, v in d.items()} for k, d in thr_table.items()}}
    print("\n" + "═" * 72)
    print("  CHOSEN MODEL PER DISEASE")
    print("═" * 72)
    for task in ("diabetes", "hypertension"):
        if (df.task == task).any():
            model_key, why = choose(df, task)
            r = df[(df.task == task) & (df.model == model_key)].iloc[0]
            final[task] = dict(model=model_key, why=why, threshold=round(float(r.threshold), 4),
                               auc=round(float(r.AUC), 4), recall=round(float(r.Recall), 4),
                               precision=round(float(r.Precision), 4))
            print(f"  {task:<13} -> {model_key}   [{why}]")
    path = os.path.join(MODEL_DIR, "final_config.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(final, f, indent=2)

    print(f"\n  saved: {os.path.join(OUT_DIR, 'stage3_comparison.csv')}")
    print(f"         {os.path.join(PLOT_DIR, 'stage3_roc.png')}")
    print(f"         {os.path.join(PLOT_DIR, 'stage3_metrics.png')}")
    print(f"         {path}   <- the API reads this file")
   


if __name__ == "__main__":
    main()