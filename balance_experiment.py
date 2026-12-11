"""
balance_experiment.py - which imbalance technique is BEST? (decided by data, not by habit)
===========================================================================================
For each task (diabetes, hypertension) and each model family (logistic regression, XGBoost) every
technique in balancing.py is scored with stratified K-fold cross-validation INSIDE THE TRAINING
SPLIT ONLY (validation and test rows are never touched).  Resampling happens inside each fold,
on that fold's training part, and the score is computed on the untouched held-out fold.

Selection metric  : PR-AUC (average precision) - the right primary metric for a rare class
Also reported     : ROC-AUC, sensitivity at 70% and 90% specificity
Selection rule    : pick the best mean PR-AUC, then choose the SIMPLEST technique whose mean is
                    within one standard error of the best ("1-SE rule").  If SMOTE does not clearly
                    beat plain class weights, you get class weights - and a defensible reason why.

Outputs (outputs_v3/): tables/balance_experiment.csv, plots/balance_experiment.png,
                       models/balance_choice.json   (read by train_baselines / train_transformer)

Run:  python balance_experiment.py       (DR_CV_FOLDS=3 for a faster run)
"""
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import balancing as B  # noqa: E402
import dr_core as C  # noqa: E402

warnings.filterwarnings("ignore")
try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_XGB = False

KIND = "static+diet"          # the main diet model's inputs


def make_model(family, tech, y, seed):
    cw = tech == "class_weight"
    if family == "lr":
        return LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced" if cw else None,
                                  random_state=seed)
    if HAVE_XGB:
        return xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_lambda=5.0, eval_metric="aucpr", tree_method="hist",
            scale_pos_weight=B.neg_pos_ratio(y) if cw else 1.0, random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                          class_weight="balanced" if cw else None, random_state=seed)


def sens_at_spec(y, p, spec):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= 1 - spec].max())


def main():
    C.ensure_dirs()
    df = C.load_dataset()
    tr, va, te = C.get_split(df)
    d_tr = df.iloc[tr].reset_index(drop=True)
    skf = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.SEED)
    rows, t_all = [], time.time()

    for task in ("y_dm", "y_htn"):
        y = d_tr[task].values
        print(f"\n=== {task}: {y.sum():,} positives of {len(y):,} ({y.mean():.1%}) in the training split ===")
        for family in ("lr", "xgb"):
            for tech in B.TECHNIQUES:
                t0, ap, auc, s70, s90 = time.time(), [], [], [], []
                for f_tr, f_ho in skf.split(d_tr, y):
                    a, b = d_tr.iloc[f_tr], d_tr.iloc[f_ho]
                    prep = C.Preprocessor().fit(a)                       # fitted on the fold's train part
                    Xc = prep.coded(a, KIND)
                    Xr, yr = B.resample(tech, Xc, a[task].values, prep.cat_index(Xc), C.SEED)
                    m = make_model(family, tech, a[task].values, C.SEED)
                    m.fit(prep.expand(Xr), yr)
                    p = m.predict_proba(prep.tabular(b, KIND)[0])[:, 1]  # untouched held-out fold
                    yb = b[task].values
                    ap.append(average_precision_score(yb, p)); auc.append(roc_auc_score(yb, p))
                    s70.append(sens_at_spec(yb, p, 0.70)); s90.append(sens_at_spec(yb, p, 0.90))
                k = len(ap)
                rows.append(dict(task=task, family=family, technique=tech,
                                 PR_AUC=np.mean(ap), PR_AUC_se=np.std(ap, ddof=1) / np.sqrt(k),
                                 ROC_AUC=np.mean(auc), sens_at_spec70=np.mean(s70),
                                 sens_at_spec90=np.mean(s90), seconds=time.time() - t0))
                print(f"  {family:<4}{tech:<15} PR-AUC {np.mean(ap):.4f} ±{rows[-1]['PR_AUC_se']:.4f} | "
                      f"ROC-AUC {np.mean(auc):.4f} | {time.time() - t0:5.1f}s")

    res = pd.DataFrame(rows)
    choice = {"y_dm": {}, "y_htn": {}}
    for (task, family), g in res.groupby(["task", "family"]):
        best = g.loc[g.PR_AUC.idxmax()]
        ok = g[g.PR_AUC >= best.PR_AUC - best.PR_AUC_se]               # within 1 SE of the best
        pick = ok.loc[ok.technique.map(B.SIMPLICITY).idxmin()]
        choice[task][family] = pick.technique
        res.loc[g.index, "best_mean"] = (g.technique == best.technique).values
        res.loc[g.index, "chosen"] = (g.technique == pick.technique).values
    res.round(4).to_csv(f"{C.DIRS['tables']}/balance_experiment.csv", index=False)
    C.write_json(B.CHOICE_PATH, choice)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, ((task, family), g) in zip(axes.ravel(), res.groupby(["task", "family"])):
        g = g.set_index("technique").loc[B.TECHNIQUES]
        cols = ["#e6b653" if t == choice[task][family] else "#43c595" for t in g.index]
        ax.bar(range(len(g)), g.PR_AUC, yerr=g.PR_AUC_se, color=cols, capsize=3)
        ax.set_ylim(max(0, g.PR_AUC.min() - 0.05), g.PR_AUC.max() + 0.04)
        ax.set_title(f"{task} - {family}   (gold = chosen)")
        ax.set_xticks(range(len(g))); ax.set_xticklabels(g.index, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("CV PR-AUC")
    plt.tight_layout()
    plt.savefig(f"{C.DIRS['plots']}/balance_experiment.png", dpi=150)

    print(f"\nChosen techniques (1-SE rule, simplest within one standard error of the best):")
    for task in choice:
        print(f"  {task:<6} logistic regression -> {choice[task]['lr']:<15} XGBoost -> {choice[task]['xgb']}")
    print(f"\nSaved {B.CHOICE_PATH}\nTotal time {(time.time() - t_all) / 60:.1f} min")
    print("Next: python train_baselines.py ; python train_transformer.py ; python compare_models.py")


if __name__ == "__main__":
    main()