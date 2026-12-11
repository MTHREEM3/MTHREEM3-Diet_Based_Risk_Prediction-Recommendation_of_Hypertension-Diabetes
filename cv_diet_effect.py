"""
cv_diet_effect.py - does diet really add predictive power?  (repeated cross-validation on ALL rows)
===================================================================================================
One train/test split is too small to see an effect of about 0.01 AUC.  This script uses ALL kept
rows with repeated stratified K-fold CV (default 5 repeats x 5 folds = 25 paired comparisons) and
asks, for each task and for logistic regression and XGBoost:

    diet effect        = AUC(static + diet)  -  AUC(static only)           same folds, paired
    negative control   = AUC(static + SHUFFLED diet) - AUC(static only)    must be ~0 or negative

The control shuffles the nutrient columns between people, so the model sees realistic-looking diet
numbers that carry no information.  If the control also "improves" AUC, the test is biased.

Inference: Nadeau-Bengio corrected resampled t-test (plain t-tests on CV folds are over-confident
because the training sets overlap), 95% CI for the mean difference.

Outputs: tables/cv_diet_effect_folds.csv, tables/cv_diet_effect_summary.csv, plots/cv_diet_effect.png
Run:  python cv_diet_effect.py        (DR_CV_REPEATS=2 and DR_CV_FOLDS=3 for a quick test)
"""
import os
import time
import warnings

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import dr_core as C  # noqa: E402

warnings.filterwarnings("ignore")
try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_XGB = False

REPEATS = int(os.environ.get("DR_CV_REPEATS", "5"))
FOLDS = C.CV_FOLDS
FAMILIES = ("lr", "xgb")


def make_model(family, seed):
    if family == "lr":
        return LogisticRegression(C=1.0, max_iter=2000)
    if HAVE_XGB:
        return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                                 colsample_bytree=0.8, min_child_weight=5, reg_lambda=5.0,
                                 eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=seed)


def nb_test(d, n_tr, n_te):
    """Nadeau-Bengio corrected resampled t-test on the paired differences d."""
    d = np.asarray(d, dtype=float)
    k, m, s2 = len(d), d.mean(), d.var(ddof=1)
    se = np.sqrt((1.0 / k + n_te / n_tr) * s2)
    t = m / se
    p = 2 * stats.t.sf(abs(t), k - 1)
    h = stats.t.ppf(0.975, k - 1) * se
    return m, se, m - h, m + h, p


def main():
    C.ensure_dirs()
    df = C.load_dataset()
    strat = (df["y_dm"] * 2 + df["y_htn"]).values
    rskf = RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=REPEATS, random_state=C.SEED)
    rng = np.random.default_rng(C.SEED)
    rows, t0 = [], time.time()
    n_nut = len(C.NUT_COLS)

    for i, (a, b) in enumerate(rskf.split(df, strat)):
        d_tr, d_te = df.iloc[a], df.iloc[b]
        prep = C.Preprocessor().fit(d_tr)
        Xs_tr, Xs_te = prep.tabular(d_tr, "static")[0], prep.tabular(d_te, "static")[0]
        Xd_tr, Xd_te = prep.tabular(d_tr, "static+diet")[0], prep.tabular(d_te, "static+diet")[0]
        # negative control: shuffle the nutrient block between people (train and test separately)
        c_tr, c_te = prep.coded(d_tr, "static+diet"), prep.coded(d_te, "static+diet")
        s0 = len(prep.sta.cols)
        c_tr[:, s0:s0 + n_nut] = c_tr[rng.permutation(len(c_tr)), s0:s0 + n_nut]
        c_te[:, s0:s0 + n_nut] = c_te[rng.permutation(len(c_te)), s0:s0 + n_nut]
        Xc_tr, Xc_te = prep.expand(c_tr), prep.expand(c_te)
        for task in ("y_dm", "y_htn"):
            ytr, yte = d_tr[task].values, d_te[task].values
            for fam in FAMILIES:
                res = {}
                for variant, (Xtr, Xte) in {"static": (Xs_tr, Xs_te), "diet": (Xd_tr, Xd_te),
                                            "shuffled": (Xc_tr, Xc_te)}.items():
                    m = make_model(fam, C.SEED + i)
                    m.fit(Xtr, ytr)
                    p = m.predict_proba(Xte)[:, 1]
                    res[variant] = (roc_auc_score(yte, p), average_precision_score(yte, p))
                rows.append(dict(fold=i, task=task, family=fam, n_tr=len(a), n_te=len(b),
                                 **{f"auc_{v}": r[0] for v, r in res.items()},
                                 **{f"ap_{v}": r[1] for v, r in res.items()}))
        if (i + 1) % FOLDS == 0:
            print(f"  repeat {(i + 1) // FOLDS}/{REPEATS} done ({(time.time() - t0) / 60:.1f} min)")

    folds = pd.DataFrame(rows)
    folds.round(5).to_csv(f"{C.DIRS['tables']}/cv_diet_effect_folds.csv", index=False)

    summ = []
    for (task, fam), g in folds.groupby(["task", "family"]):
        for comp, col in (("diet vs static", "diet"), ("SHUFFLED diet vs static (control)", "shuffled")):
            for metric, key in (("AUC", "auc"), ("PR-AUC", "ap")):
                d = g[f"{key}_{col}"].values - g[f"{key}_static"].values
                m, se, lo, hi, p = nb_test(d, g.n_tr.mean(), g.n_te.mean())
                summ.append(dict(task=task, family=fam, comparison=comp, metric=metric,
                                 static_mean=g[f"{key}_static"].mean(), mean_diff=m, ci_lo=lo, ci_hi=hi,
                                 p_value=p, verdict=("adds" if lo > 0 else "hurts" if hi < 0 else "no clear effect")))
    summ = pd.DataFrame(summ)
    summ.round(5).to_csv(f"{C.DIRS['tables']}/cv_diet_effect_summary.csv", index=False)

    print(f"\n{len(df):,} rows | {REPEATS} repeats x {FOLDS} folds = {REPEATS * FOLDS} paired comparisons "
          "| 95% CI, Nadeau-Bengio corrected\n")
    print(f"{'task':<7}{'model':<5}{'comparison':<36}{'metric':<7}{'static':>8}{'diff':>9}   {'95% CI':<19}{'p':>7}  verdict")
    for _, r in summ.iterrows():
        print(f"{r.task[2:]:<7}{r.family:<5}{r.comparison:<36}{r.metric:<7}{r.static_mean:>8.4f}"
              f"{r.mean_diff:>+9.4f}   [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  {r.p_value:>7.3f}  {r.verdict}")

    s = summ[summ.metric == "AUC"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(s) + 1.5))
    for j, r in s.iterrows():
        col = "#c9503f" if "SHUFFLED" in r.comparison else ("#2fae82" if r.verdict == "adds" else "#8a8a8a")
        ax.errorbar(r.mean_diff, j, xerr=[[r.mean_diff - r.ci_lo], [r.ci_hi - r.mean_diff]], fmt="o", color=col, capsize=3)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels([f"{r.task[2:]} / {r.family} / {r.comparison.split(' (')[0]}" for _, r in s.iterrows()], fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("change in AUC (95% CI)")
    ax.set_title("Does diet add predictive power?  (red = negative control)")
    plt.tight_layout(); plt.savefig(f"{C.DIRS['plots']}/cv_diet_effect.png", dpi=150)
    print(f"\nSaved tables and plot to {C.OUT_DIR}\nTotal time {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()