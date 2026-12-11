"""
train_transformer.py — NutrientTransformer v3 (fixed pipeline, 7-day sequences kept)
=====================================================================================
Fixes versus model_stage2_transformer.py
  * trains on diabetes ONLY (y_dm) and evaluates on diabetes ONLY (no pre-diabetes leak)
  * missing-label rows are dropped; duplicate people are dropped; test set = real rows only
  * uses the shared saved split (identical to the baselines)
  * the week is simulated in RAW units (mean-preserving) with the SAME generator for
    train / val / test; train gets a fresh random week every epoch (with a random amount of
    day-to-day variation, so seven identical days and real diaries both work), val/test fixed
  * plain BCE (no sampler + pos_weight + focal stacking) so probabilities stay sensible,
    then isotonic calibration on the validation set, thresholds chosen on validation only
  * smaller network (d_model 64): 15k rows do not need 2M parameters
  * the model card is generated from the SAME config that trained the model

NOTE on honesty: NHANES has 1-2 recalled days per person.  The 7 days are synthetic, the
weekly MEAN is the real signal.  This is stated in the model card.

Run:  python train_transformer.py            (set DR_EPOCHS=3 for a quick smoke test)
"""
import copy
import os
import time

import joblib
import matplotlib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dr_core as C  # noqa: E402
import dr_model as M  # noqa: E402
import balancing as B  # noqa: E402

CFG = dict(
    d_model=64, nhead=4, num_layers=2, d_ff=128, dropout=0.2,
    batch_size=256, epochs=int(os.environ.get("DR_EPOCHS", 120)), patience=15, warmup=5,
    lr=3e-4, weight_decay=1e-2, grad_clip=1.0,
    days=C.SEQ_LEN, sigma_shared=C.SIGMA_SHARED, sigma_each=C.SIGMA_EACH,
    asian_weight=1.0,      # set 2.0 to up-weight Asian rows (Myanmar proxy); calibrate afterwards
    tta=5, seed=C.SEED,
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def bce_np(y, logit, pw=1.0):
    # weighted BCE: positives count `pw` times (pw=1 -> ordinary BCE)
    return float(np.mean(pw * y * np.logaddexp(0.0, -logit) + (1 - y) * np.logaddexp(0.0, logit)))


def main():
    C.ensure_dirs()
    seed = CFG["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"device: {DEVICE}")

    df = C.load_dataset()
    tr, va, te = C.get_split(df)
    prep = C.Preprocessor().fit(df.iloc[tr])
    d_tr, d_va, d_te = df.iloc[tr], df.iloc[va], df.iloc[te]

    avg_tr, avg_va, avg_te = (prep.nutrients_raw(d) for d in (d_tr, d_va, d_te))
    sta_tr, sta_va, sta_te = (prep.static(d) for d in (d_tr, d_va, d_te))
    y_tr = np.stack([d_tr.y_dm.values, d_tr.y_htn.values], 1).astype(np.float32)
    y_va = np.stack([d_va.y_dm.values, d_va.y_htn.values], 1).astype(np.float32)
    w_tr = np.where(d_tr.race_ethnicity.values == 6, CFG["asian_weight"], 1.0).astype(np.float32)

    # class imbalance: cost-sensitive loss.  One network serves both tasks, so row-resampling
    # (SMOTE etc.) is not possible; instead the positive class is weighted per task.
    #   DR_TF_BALANCE = auto (default: follow balance_choice.json) | none | pos_weight
    mode = os.environ.get("DR_TF_BALANCE", "auto")
    choice = B.load_choice() or {}

    def pos_w(task, y):
        on = (mode == "pos_weight") or (mode == "auto" and choice.get(task, {}).get("xgb", "none") != "none")
        return float((1 - y.mean()) / y.mean()) if on else 1.0

    pw_dm, pw_htn = pos_w("y_dm", y_tr[:, 0]), pos_w("y_htn", y_tr[:, 1])
    CFG["pos_weight"] = {"diabetes": round(pw_dm, 3), "hypertension": round(pw_htn, 3)}
    print(f"class weights (positive class): diabetes x{pw_dm:.2f} | hypertension x{pw_htn:.2f}")

    kw = dict(days=CFG["days"], sigma_shared=CFG["sigma_shared"], sigma_each=CFG["sigma_each"])
    seq_va = M.make_weeks(prep, avg_va, seed + 1, **kw)        # fixed validation weeks

    model = M.build_model(CFG, sta_tr.shape[1]).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_params:,} | static dim {sta_tr.shape[1]} | "
          f"train {len(tr):,} val {len(va):,} test {len(te):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"],
                            betas=(0.9, 0.98))
    E, W = CFG["epochs"], min(CFG["warmup"], max(1, CFG["epochs"] // 4))

    def lr_lambda(ep):
        if ep < W:
            return (ep + 1) / W
        return 0.5 * (1 + np.cos(np.pi * (ep - W) / max(E - W, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    bce_dm = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pw_dm, device=DEVICE))
    bce_htn = nn.BCEWithLogitsLoss(reduction="none", pos_weight=torch.tensor(pw_htn, device=DEVICE))
    rng = np.random.default_rng(seed)

    hist = dict(train=[], val=[], auc_dm=[], auc_htn=[])
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    t0 = time.time()
    print(f"\n{'ep':>3} {'train':>8} {'val':>8} {'DM AUC':>8} {'HTN AUC':>8}")
    for ep in range(1, E + 1):
        # a NEW synthetic week for every participant every epoch (regularisation)
        # random amount of day-to-day variation per person (0 = identical days ... 1.6x normal)
        seq_tr = M.make_weeks(prep, avg_tr, int(rng.integers(1_000_000_000)),
                              sigma_scale=rng.uniform(0.0, 1.6, len(tr)), **kw)
        perm = rng.permutation(len(tr))
        model.train()
        tot = 0.0
        for i in range(0, len(perm), CFG["batch_size"]):
            b = perm[i:i + CFG["batch_size"]]
            s = torch.from_numpy(seq_tr[b]).to(DEVICE)
            t = torch.from_numpy(sta_tr[b]).to(DEVICE)
            y = torch.from_numpy(y_tr[b]).to(DEVICE)
            w = torch.from_numpy(w_tr[b]).to(DEVICE)
            d, h = model(s, t)
            loss = ((bce_dm(d, y[:, 0]) + bce_htn(h, y[:, 1])) * w).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
            tot += loss.item() * len(b)
        sched.step()

        d_log, h_log = M.predict_logits(model, seq_va, sta_va, DEVICE)
        v_loss = bce_np(y_va[:, 0], d_log, pw_dm) + bce_np(y_va[:, 1], h_log, pw_htn)
        a_dm, a_htn = roc_auc_score(y_va[:, 0], d_log), roc_auc_score(y_va[:, 1], h_log)
        hist["train"].append(tot / len(tr)); hist["val"].append(v_loss)
        hist["auc_dm"].append(a_dm); hist["auc_htn"].append(a_htn)

        flag = ""
        if v_loss < best - 1e-5:
            best, best_ep, bad = v_loss, ep, 0
            best_state = copy.deepcopy(model.state_dict())
            flag = " *"
        else:
            bad += 1
        if ep <= 3 or ep % 5 == 0 or flag:
            print(f"{ep:>3} {tot / len(tr):>8.4f} {v_loss:>8.4f} {a_dm:>8.4f} {a_htn:>8.4f}{flag}")
        if bad >= CFG["patience"]:
            print(f"early stop at epoch {ep}; best epoch {best_ep}")
            break
    print(f"training time {(time.time() - t0) / 60:.1f} min | best epoch {best_ep}")
    model.load_state_dict(best_state)
    model.eval()

    # ── predictions (average of several simulated weeks) ─────────────────────
    seeds_va = [seed + 1000 + k for k in range(CFG["tta"])]
    seeds_te = [seed + 2000 + k for k in range(CFG["tta"])]
    p_dm_va, p_htn_va = M.predict_proba_tta(model, prep, avg_va, sta_va, seeds_va, CFG, DEVICE)
    p_dm_te, p_htn_te = M.predict_proba_tta(model, prep, avg_te, sta_te, seeds_te, CFG, DEVICE)
    C.save_preds("transformer_v2", df, va, te, p_dm_va, p_htn_va, p_dm_te, p_htn_te)

    # ── calibration + thresholds (validation only) ───────────────────────────
    cal = {}
    results = {}
    for key, ytag, beta, pv, pt in (("diabetes", "y_dm", C.DM_BETA, p_dm_va, p_dm_te),
                                    ("hypertension", "y_htn", C.HTN_BETA, p_htn_va, p_htn_te)):
        iso = C.fit_calibrator(d_va[ytag].values, pv)
        thr, _ = C.best_threshold(d_va[ytag].values, iso.predict(pv), beta)
        cal[key] = {"isotonic": iso, "threshold": thr, "beta": beta}
        m = C.point_metrics(d_te[ytag].values, pt, iso.predict(pt), thr, beta)
        lo, hi = C.bootstrap_ci(d_te[ytag].values, pt)
        m["AUC_CI95"] = [lo, hi]
        results[key] = m
        print(f"\n── {key} (test, real NHANES rows, thr={thr:.3f}) ──")
        print(f"  prevalence {m['prevalence']:.1%} | AUC {m['AUC']:.4f} [{lo:.4f}, {hi:.4f}] | "
              f"PR-AUC {m['PR_AUC']:.4f} | Brier {m['Brier']:.4f}")
        print(f"  recall {m['Recall']:.3f} | precision {m['Precision']:.3f} | "
              f"F1 {m['F1']:.3f} | F{beta:g} {m['Fbeta']:.3f} | "
              f"TP {m['TP']} FP {m['FP']} TN {m['TN']} FN {m['FN']}")

    # ── save artefacts ───────────────────────────────────────────────────────
    mdir = C.DIRS["models"]
    M.save_checkpoint(os.path.join(mdir, "transformer_v2.pt"), model, CFG, sta_tr.shape[1],
                      extra={"best_epoch": best_ep})
    prep.save(os.path.join(mdir, "transformer_v2_prep.pkl"))
    joblib.dump(cal, os.path.join(mdir, "transformer_v2_calib.pkl"))

    # ── Integrated Gradients (nutrient importance) ───────────────────────────
    n_ig = min(300, len(te))
    sel = np.random.default_rng(seed).choice(len(te), n_ig, replace=False)
    seq_ig = M.make_weeks(prep, avg_te[sel], seed + 3, **kw)
    ig = {}
    for key in ("diabetes", "hypertension"):
        a = M.integrated_gradients(model, seq_ig, sta_te[sel], key, steps=32, device=DEVICE)
        ig[key] = np.abs(a).mean(axis=(0, 1))
    import pandas as pd
    ig_df = pd.DataFrame({"nutrient": C.NUTRIENTS, "diabetes": ig["diabetes"],
                          "hypertension": ig["hypertension"]})
    ig_df.to_csv(os.path.join(C.DIRS["tables"], "transformer_v2_ig_importance.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a_, key, col in zip(ax, ("diabetes", "hypertension"), ("#2E75B6", "#70AD47")):
        o = ig_df.sort_values(key)
        a_.barh(o["nutrient"], o[key], color=col)
        a_.set_title(f"{key.capitalize()} — nutrient importance (Integrated Gradients)")
        a_.set_xlabel("mean |attribution| vs. the average diet")
    plt.tight_layout()
    plt.savefig(os.path.join(C.DIRS["plots"], "transformer_v2_ig.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(hist["train"], label="train"); ax[0].plot(hist["val"], label="val (sum of 2 BCE)")
    ax[0].axvline(best_ep - 1, ls="--", c="gray"); ax[0].legend(); ax[0].set_title("Loss")
    ax[1].plot(hist["auc_dm"], label="diabetes"); ax[1].plot(hist["auc_htn"], label="hypertension")
    ax[1].legend(); ax[1].set_title("Validation AUC")
    plt.tight_layout()
    plt.savefig(os.path.join(C.DIRS["plots"], "transformer_v2_training.png"), dpi=150)
    plt.close()

    card = {
        "model": "NutrientTransformer v2", "config": CFG, "parameters": n_params,
        "best_epoch": best_ep, "split_sizes": [len(tr), len(va), len(te)],
        "dataset_fingerprint": C.fingerprint(df),
        "targets": "diabetes (diabetes only, no pre-diabetes) and hypertension",
        "test_set": "real NHANES rows only; same split as all baselines",
        "calibration": "isotonic regression fitted on the validation set",
        "thresholds": {k: v["threshold"] for k, v in cal.items()},
        "test_metrics": results,
        "sequence_note": ("NHANES provides 1-2 recalled days per person. The 7-day sequence is "
                          "SIMULATED around each person's average intake (log-normal, mean-"
                          "preserving). Only the weekly mean carries real information."),
        "limitations": [
            "US NHANES population; no direct validation on a Myanmar cohort",
            "Dietary recall is self-reported and noisy",
            "Not a diagnostic tool",
        ],
    }
    C.write_json(os.path.join(mdir, "transformer_v2_card.json"), card)
    print("\nSaved:", mdir)
    print("Next: python compare_models.py")


if __name__ == "__main__":
    main()