"""
train_baselines.py (v3) - baselines trained with the balancing technique chosen by balance_experiment.py
=======================================================================================================
Same models and names as v2 so the API keeps working:
    lr_static_diet, mlp_static_diet, xgb_static, xgb_static_diet, xgb_extended
Balancing is applied to the TRAINING rows only.  Validation / test rows keep the real class ratio.
Early stopping for XGBoost uses PR-AUC on the untouched validation rows.

Run:  python train_baselines.py
      (force one technique:  set DR_BALANCE=smotenc)
"""
import json
import os
import time
import warnings

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

import balancing as B
import dr_core as C

warnings.filterwarnings("ignore")
try:
    import xgboost as xgb
    HAVE_XGB = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_XGB = False

# name, model kind, feature set, which balancing family to follow
MODELS = [
    ("lr_static_diet", "lr", "static+diet", "lr"),
    ("mlp_static_diet", "mlp", "static+diet", "lr"),
    ("xgb_static", "gbm", "static", "xgb"),
    ("xgb_static_diet", "gbm", "static+diet", "xgb"),
    ("xgb_extended", "gbm", "extended", "xgb"),
]


def make_model(kind, tech, y, seed):
    cw = tech == "class_weight"
    if kind == "lr":
        return LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced" if cw else None,
                                  random_state=seed)
    if kind == "mlp":     # sklearn's MLP has no class weights (handled by oversampling instead)
        return MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                             n_iter_no_change=15, max_iter=400, random_state=seed)
    if HAVE_XGB:
        return xgb.XGBClassifier(
            n_estimators=3000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=5, reg_lambda=5.0, eval_metric="aucpr", early_stopping_rounds=60,
            tree_method="hist", scale_pos_weight=B.neg_pos_ratio(y) if cw else 1.0,
            random_state=seed, n_jobs=-1)
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=600,
                                          early_stopping=True, validation_fraction=0.15,
                                          class_weight="balanced" if cw else None, random_state=seed)


def main():
    C.ensure_dirs()
    df = C.load_dataset()
    tr, va, te = C.get_split(df)
    prep = C.Preprocessor().fit(df.iloc[tr])
    prep.save(os.path.join(C.DIRS["models"], "baseline_prep.pkl"))
    d_tr, d_va, d_te = df.iloc[tr], df.iloc[va], df.iloc[te]
    used = {}

    print(f"\n{'model':<17}{'task':<5}{'balancing':<15}{'val AUC':>8}{'val PR':>8}{'test AUC':>9}{'test PR':>8}{'sec':>6}")
    print("-" * 76)
    for name, kind, fset, family in MODELS:
        Xc_tr = prep.coded(d_tr, fset)
        cat_idx = prep.cat_index(Xc_tr)
        Xva, _ = prep.tabular(d_va, fset)
        Xte, _ = prep.tabular(d_te, fset)
        preds = {}
        for task in ("y_dm", "y_htn"):
            t0 = time.time()
            tech = B.technique_for(task, family)
            if kind == "mlp" and tech == "class_weight":
                tech_res = "random_over"
            else:
                tech_res = "none" if tech == "class_weight" else tech
            y = d_tr[task].values
            Xr, yr = B.resample(tech_res, Xc_tr, y, cat_idx, C.SEED)
            m = make_model(kind, tech, y, C.SEED)
            if kind == "gbm" and HAVE_XGB:
                m.fit(prep.expand(Xr), yr, eval_set=[(Xva, d_va[task].values)], verbose=False)
            else:
                m.fit(prep.expand(Xr), yr)
            pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            preds[task] = (pva, pte)
            used[f"{name}:{task}"] = tech_res if kind == "mlp" else tech
            joblib.dump(m, os.path.join(C.DIRS["models"], f"{name}_{task}.pkl"))
            print(f"{name:<17}{task[2:]:<5}{used[f'{name}:{task}']:<15}"
                  f"{roc_auc_score(d_va[task], pva):>8.4f}{average_precision_score(d_va[task], pva):>8.4f}"
                  f"{roc_auc_score(d_te[task], pte):>9.4f}{average_precision_score(d_te[task], pte):>8.4f}"
                  f"{time.time() - t0:>6.1f}")
        C.save_preds(name, df, va, te, preds["y_dm"][0], preds["y_htn"][0],
                     preds["y_dm"][1], preds["y_htn"][1])

    C.write_json(os.path.join(C.DIRS["models"], "balance_used_baselines.json"), used)
    print("\nPredictions written to", C.DIRS["preds"])
    print("Next: python train_transformer.py   then   python compare_models.py")


if __name__ == "__main__":
    main()