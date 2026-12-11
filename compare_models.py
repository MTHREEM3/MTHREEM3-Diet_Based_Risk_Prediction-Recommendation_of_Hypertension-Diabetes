"""
compare_models.py — one fair comparison of every model on the SAME real-NHANES test rows
=========================================================================================
Reads outputs_v2/preds/*.csv (written by train_baselines.py and train_transformer.py) and, for
every model and task:
    * fits an isotonic calibrator on the VALIDATION rows
    * picks the F-beta threshold on the VALIDATION rows
    * reports on the TEST rows:  AUC (+95% bootstrap CI), PR-AUC, Brier, recall, precision, F1, F-beta
    * repeats the report on the subset with a COMPLETE diet record (no imputed nutrients)
    * answers "does diet help?" with a paired bootstrap of the AUC difference

Outputs: outputs_v2/tables/model_comparison.csv|md, diet_ablation.csv, plots/roc_*.png,
         plots/calibration_*.png

Run:  python compare_models.py
"""
import glob
import os
from datetime import datetime

import joblib

import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dr_core as C  # noqa: E402

TASKS = [("diabetes", "y_dm", "p_dm", C.DM_BETA), ("hypertension", "y_htn", "p_htn", C.HTN_BETA)]


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def operating_points(name, task, y_val, c_val, y_te, c_te):
    """Three ways to set the alert level, all chosen on VALIDATION, reported on TEST."""
    y_val, y_te = np.asarray(y_val).astype(int), np.asarray(y_te).astype(int)
    grid = np.linspace(0.01, 0.99, 197)

    def ss(y, c, t):
        pred = c >= t
        return pred[y == 1].mean(), (~pred[y == 0]).mean()

    vs = np.array([ss(y_val, c_val, t) for t in grid])               # (sens, spec) per threshold
    rules = {"youden": grid[np.argmax(vs[:, 0] + vs[:, 1])]}
    ok = np.where(vs[:, 0] >= 0.80)[0]
    rules["sensitivity>=80%"] = grid[ok[-1]] if len(ok) else grid[0]
    ok = np.where(vs[:, 1] >= 0.90)[0]
    rules["specificity>=90%"] = grid[ok[0]] if len(ok) else grid[-1]
    out = []
    for rule, t in rules.items():
        se, sp = ss(y_te, c_te, t)
        pred = c_te >= t
        out.append(dict(model=name, task=task, rule=rule, threshold=round(float(t), 3),
                        sensitivity=round(float(se), 3), specificity=round(float(sp), 3),
                        flagged=round(float(pred.mean()), 3),
                        PPV=round(float(y_te[pred].mean()), 3) if pred.any() else float("nan")))
    return out


def main():
    C.ensure_dirs()
    df = C.load_dataset(verbose=False)
    fp = C.fingerprint(df)

    models = {}
    for f in sorted(glob.glob(os.path.join(C.DIRS["preds"], "*.csv"))):
        name = os.path.splitext(os.path.basename(f))[0]
        d = pd.read_csv(f)
        if set(d["fingerprint"].astype(str)) != {fp}:
            print(f"!! skipping {name}: made from a different dataset/split. Re-run its script.")
            continue
        models[name] = d
    if not models:
        raise SystemExit("No prediction files found. Run train_baselines.py / train_transformer.py")

    # all models must be scored on exactly the same test rows
    ref = None
    for name, d in models.items():
        ids = d.loc[d.split == "test", "row_id"].values
        if ref is None:
            ref = ids
        elif not np.array_equal(ref, ids):
            raise SystemExit(f"{name} was scored on different test rows — re-run it.")

    rows, store = [], {}
    calstore, val_auc, op_rows = {}, {}, []
    for name, d in models.items():
        val = d[d.split == "val"]
        test = d[d.split == "test"].reset_index(drop=True)
        for task, ytag, ptag, beta in TASKS:
            iso = C.fit_calibrator(val[ytag].values, val[ptag].values)
            thr, _ = C.best_threshold(val[ytag].values, iso.predict(val[ptag].values), beta)
            calstore[(name, task)] = {"isotonic": iso, "threshold": float(thr)}
            val_auc[(name, task)] = float(roc_auc_score(val[ytag].values, val[ptag].values))
            ops_ = operating_points(name, task, val[ytag].values, iso.predict(val[ptag].values),
                                    test[ytag].values, iso.predict(test[ptag].values))
            op_rows.extend(ops_)
            # risk bands used by the API: Low < alert threshold <= Elevated < high threshold <= High
            calstore[(name, task)]["high_threshold"] = float(
                next(r["threshold"] for r in ops_ if r["rule"] == "specificity>=90%"))
            y, p_raw = test[ytag].values, test[ptag].values
            p_cal = iso.predict(p_raw)
            store[(name, task)] = dict(y=y, raw=p_raw, cal=p_cal,
                                       diet_missing=test["diet_missing"].values)
            subsets = {"all": np.ones(len(y), bool)}
            if (test["diet_missing"] == 1).sum() >= 30:
                subsets["complete_diet"] = (test["diet_missing"].values == 0)
            for sname, mask in subsets.items():
                m = C.point_metrics(y[mask], p_raw[mask], p_cal[mask], thr, beta)
                lo, hi = C.bootstrap_ci(y[mask], p_raw[mask])
                rows.append(dict(model=name, task=task, subset=sname, n=m["n"],
                                 prevalence=round(m["prevalence"], 3),
                                 AUC=round(m["AUC"], 4), AUC_lo=round(lo, 4), AUC_hi=round(hi, 4),
                                 PR_AUC=round(m["PR_AUC"], 4), Brier=round(m["Brier"], 4),
                                 threshold=round(thr, 3), Recall=round(m["Recall"], 3), Specificity=round(m["Specificity"], 3),
                                 Flagged=round(m["FlagRate"], 3),
                                 Precision=round(m["Precision"], 3), F1=round(m["F1"], 3),
                                 Fbeta=round(m["Fbeta"], 3)))
    res = pd.DataFrame(rows).sort_values(["task", "subset", "AUC"], ascending=[True, True, False])
    res.to_csv(os.path.join(C.DIRS["tables"], "model_comparison.csv"), index=False)
    with open(os.path.join(C.DIRS["tables"], "model_comparison.md"), "w", encoding="utf-8") as f:
        f.write(md_table(res))

    show = res[res.subset == "all"]
    print(f"\nTEST SET = {len(ref):,} real NHANES rows (same rows for every model)\n")
    for task, *_ in TASKS:
        print(f"── {task} " + "─" * 60)
        print(f"{'model':<18}{'AUC [95% CI]':<26}{'PR-AUC':>8}{'Brier':>8}{'Recall':>8}{'Prec.':>8}")
        for _, r in show[show.task == task].iterrows():
            print(f"{r.model:<18}{r.AUC:.4f} [{r.AUC_lo:.3f}, {r.AUC_hi:.3f}]   "
                  f"{r.PR_AUC:>8.4f}{r.Brier:>8.4f}{r.Recall:>8.3f}{r.Precision:>8.3f}")
        print()

    # ── does diet help?  (paired bootstrap of the AUC difference) ────────────
    pairs = [("xgb_static_diet", "xgb_static", "diet adds to static (XGBoost)"),
             ("lr_static_diet", "xgb_static", "diet adds to static (LR vs XGB static)"),
             ("transformer_v2", "xgb_static_diet", "transformer vs XGBoost (same inputs)"),
             ("transformer_v2", "lr_static_diet", "transformer vs logistic regression"),
             ("transformer_v2", "mlp_static_diet", "transformer vs plain MLP"),
             ("xgb_extended", "xgb_static_diet", "extra static columns (XGBoost)")]
    abl = []
    for a, b, desc in pairs:
        for task, *_ in TASKS:
            if (a, task) in store and (b, task) in store:
                s_a, s_b = store[(a, task)], store[(b, task)]
                diff, lo, hi = C.paired_auc_diff(s_a["y"], s_a["raw"], s_b["raw"])
                abl.append(dict(comparison=desc, model_a=a, model_b=b, task=task,
                                AUC_a=round(roc_auc_score(s_a["y"], s_a["raw"]), 4),
                                AUC_b=round(roc_auc_score(s_b["y"], s_b["raw"]), 4),
                                diff=round(diff, 4), diff_lo=round(lo, 4), diff_hi=round(hi, 4),
                                significant="yes" if (lo > 0 or hi < 0) else "no"))
    if abl:
        abl = pd.DataFrame(abl)
        abl.to_csv(os.path.join(C.DIRS["tables"], "diet_ablation.csv"), index=False)
        print("── paired AUC differences (a − b), 95% bootstrap CI " + "─" * 20)
        for _, r in abl.iterrows():
            print(f"{r.task:<13}{r.comparison:<44}{r['diff']:+.4f} [{r.diff_lo:+.4f}, "
                  f"{r.diff_hi:+.4f}]  significant: {r.significant}")

    ops = pd.DataFrame(op_rows)
    ops.to_csv(os.path.join(C.DIRS["tables"], "operating_points.csv"), index=False)
    print("── operating points on the test set (thresholds chosen on validation) " + "─" * 8)
    for task, *_ in TASKS:
        print(f"[{task}]  sens = share of true cases flagged | spec = share of healthy not flagged")
        sub = ops[(ops.task == task) & (ops.model.isin(["xgb_static_diet", "transformer_v2"]))]
        for _, r in sub.iterrows():
            print(f"  {r.model:<16}{r.rule:<18} thr {r.threshold:<6} sens {r.sensitivity:<6} "
                  f"spec {r.specificity:<6} flagged {r.flagged:<6} PPV {r.PPV}")
    print("   full table: operating_points.csv\n")

    # ── what the API serves: calibrators + thresholds + the best model per task ──
    servable = list(C.TABULAR_MODELS) + ["transformer_v2"]
    cal_all, final = {}, {"created": datetime.now().isoformat(timespec="seconds"),
                          "dataset_fingerprint": fp,
                          "selection_rule": "highest VALIDATION AUC among models that take diet inputs",
                          "thresholds": {}}
    for (name, task), v in calstore.items():
        if name in servable:
            cal_all.setdefault(name, {})[task] = v
            final["thresholds"].setdefault(name, {})[task] = round(v["threshold"], 4)
            final.setdefault("high_thresholds", {}).setdefault(name, {})[task] = round(v["high_threshold"], 4)
    for task, *_ in TASKS:
        cands = [n for n in servable if (n, task) in calstore]
        if not cands:
            continue
        best = max(cands, key=lambda n: val_auc[(n, task)])
        t_auc = res[(res.model == best) & (res.task == task) & (res.subset == "all")].AUC.iloc[0]
        final[task] = {"model": best, "val_auc": round(val_auc[(best, task)], 4),
                       "test_auc": float(t_auc)}
    joblib.dump(cal_all, os.path.join(C.DIRS["models"], "calibration_all.pkl"))
    C.write_json(os.path.join(C.DIRS["models"], "final_config.json"), final)
    print("\nAPI model choice (by validation AUC):",
          {t: final[t]["model"] for t, *_ in TASKS if t in final})

    # ── plots ────────────────────────────────────────────────────────────────
    for task, *_ in TASKS:
        fig, ax = plt.subplots(1, 3, figsize=(19, 5))
        for name in models:
            s = store[(name, task)]
            fpr, tpr, _ = roc_curve(s["y"], s["raw"])
            auc = res[(res.model == name) & (res.task == task) & (res.subset == "all")].AUC.iloc[0]
            ax[0].plot(fpr, tpr, label=f"{name} ({auc:.3f})")
            fr, mp = calibration_curve(s["y"], s["cal"], n_bins=10, strategy="quantile")
            ax[1].plot(mp, fr, marker="o", ms=3, label=name)
            pr, rc, _ = precision_recall_curve(s["y"], s["raw"])
            ax[2].plot(rc, pr, label=name)
        ax[0].plot([0, 1], [0, 1], "k--", alpha=.4)
        ax[0].set(title=f"{task} — ROC (test)", xlabel="FPR", ylabel="TPR"); ax[0].legend(fontsize=8)
        ax[1].plot([0, 1], [0, 1], "k--", alpha=.4)
        ax[1].set(title=f"{task} — calibration after isotonic (test)",
                  xlabel="predicted probability", ylabel="observed frequency")
        ax[1].legend(fontsize=8)
        ax[2].set(title=f"{task} — precision-recall (test)", xlabel="recall", ylabel="precision")
        ax[2].axhline(np.mean(s["y"]), ls="--", c="gray", alpha=.5); ax[2].legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(C.DIRS["plots"], f"compare_{task}.png"), dpi=150)
        plt.close()
    print("\nSaved tables ->", C.DIRS["tables"], "| plots ->", C.DIRS["plots"])


if __name__ == "__main__":
    main()