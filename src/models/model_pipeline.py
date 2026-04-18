"""
model_pipeline.py
=================
ML model training covering all accuracy / validation criteria:

  Models (5):
    LogisticRegression, RandomForest, GradientBoosting, XGBoost, LightGBM

  Evaluation metrics:
    ROC-AUC (primary — imbalance-robust)
    PR-AUC  (Average Precision)
    F1, Precision, Recall
    MCC     (Matthews Correlation Coefficient — gold standard for imbalance)
    Brier Score (probability calibration)
    Confusion Matrix
    Per-sample inference time

  Validation strategy:
    Stratified 5-fold cross-validation on training set
    Held-out 20% test set (never seen during training/CV)
    Feature importances (tree gain + permutation)

  Credit Scoring:
    Probability → 300-900 scale (mirrors CIBIL)
    6 bands with recommended action per loan officer
"""

import json, logging, time, joblib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model     import LogisticRegression
from sklearn.ensemble         import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection  import StratifiedKFold, cross_validate
from sklearn.pipeline         import Pipeline
from sklearn.inspection       import permutation_importance
from sklearn.metrics          import (
    roc_auc_score, average_precision_score,
    f1_score, precision_score, recall_score,
    matthews_corrcoef, brier_score_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
)
import warnings; warnings.filterwarnings("ignore")

try:
    from xgboost  import XGBClassifier;  HAS_XGB = True
except ImportError:
    HAS_XGB = False
try:
    from lightgbm import LGBMClassifier; HAS_LGB = True
except ImportError:
    HAS_LGB = False

log      = logging.getLogger("ModelPipeline")
BASE     = Path(__file__).resolve().parents[2]
MDL_DIR  = BASE / "models";  MDL_DIR.mkdir(parents=True, exist_ok=True)
RPT_DIR  = BASE / "reports"; RPT_DIR.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Model zoo
# ═══════════════════════════════════════════════════════════════════════════════

def get_models(fast=False):
    n = 100 if fast else 400
    zoo = {
        "LogisticRegression": LogisticRegression(
            C=0.5, max_iter=1000, class_weight="balanced",
            solver="lbfgs", random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=n, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=min(n,200), learning_rate=0.05, max_depth=5,
            random_state=42),
    }
    if HAS_XGB:
        zoo["XGBoost"] = XGBClassifier(
            n_estimators=n, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=3, eval_metric="auc",
            random_state=42, n_jobs=-1, verbosity=0)
    if HAS_LGB:
        zoo["LightGBM"] = LGBMClassifier(
            n_estimators=n, learning_rate=0.05, num_leaves=63,
            subsample=0.8, class_weight="balanced",
            random_state=42, n_jobs=-1, verbose=-1)
    return zoo


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Per-model evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate(name: str, pipe: Pipeline,
             X_te, y_te) -> dict:
    t0     = time.perf_counter()
    y_prob = pipe.predict_proba(X_te)[:, 1]
    y_pred = pipe.predict(X_te)
    inf_ms = round((time.perf_counter()-t0)/len(y_te)*1000, 5)

    fpr, tpr, _     = roc_curve(y_te, y_prob)
    prec_c, rec_c,_ = precision_recall_curve(y_te, y_prob)

    # Subsample curves for JSON (max 300 points)
    def _sub(arr, n=300):
        step = max(1, len(arr)//n)
        return [round(float(x),4) for x in arr[::step]]

    cm = confusion_matrix(y_te, y_pred).tolist()

    return {
        "model":              name,
        "roc_auc":            round(roc_auc_score(y_te, y_prob),          5),
        "pr_auc":             round(average_precision_score(y_te, y_prob), 5),
        "f1":                 round(f1_score(y_te, y_pred),                5),
        "precision":          round(precision_score(y_te, y_pred),         5),
        "recall":             round(recall_score(y_te, y_pred),            5),
        "mcc":                round(matthews_corrcoef(y_te, y_pred),       5),
        "brier":              round(brier_score_loss(y_te, y_prob),        5),
        "confusion_matrix":   cm,
        "inference_ms":       inf_ms,
        "roc_fpr":            _sub(fpr),
        "roc_tpr":            _sub(tpr),
        "pr_prec":            _sub(prec_c),
        "pr_rec":             _sub(rec_c),
        "y_prob":             y_prob,   # kept in-memory only
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Feature importances
# ═══════════════════════════════════════════════════════════════════════════════

def get_importances(pipe: Pipeline, X_te, y_te,
                    feat_names: list) -> pd.DataFrame:
    clf  = pipe.named_steps["clf"]
    rows = []

    if hasattr(clf, "feature_importances_"):
        for fn, imp in zip(feat_names, clf.feature_importances_):
            rows.append({"feature":fn,"importance":float(imp),"method":"tree_gain"})
    elif hasattr(clf, "coef_"):
        for fn, imp in zip(feat_names, np.abs(clf.coef_[0])):
            rows.append({"feature":fn,"importance":float(imp),"method":"coef_abs"})

    # Permutation importance (model-agnostic)
    try:
        X_proc = pipe.named_steps["preprocessor"].transform(X_te)
        perm   = permutation_importance(
            clf, X_proc, y_te,
            n_repeats=8, scoring="roc_auc",
            random_state=42, n_jobs=-1
        )
        for fn, m, s in zip(feat_names,
                             perm.importances_mean,
                             perm.importances_std):
            rows.append({"feature":fn,"importance":float(m),
                         "std":float(s),"method":"permutation_auc"})
    except Exception as e:
        log.warning(f"Permutation importance skipped: {e}")

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Credit score mapping
# ═══════════════════════════════════════════════════════════════════════════════

SCORE_BANDS = [
    (800, 900, "Excellent",  "#1b5e20", "Auto-approve · full limit · priority processing"),
    (700, 799, "Very Good",  "#2e7d32", "Approve · up to ₹5,00,000 · standard rate"),
    (600, 699, "Good",       "#558b2f", "Approve · up to ₹3,00,000 · 1 field check"),
    (500, 599, "Fair",       "#f57f17", "Conditional · up to ₹1,50,000 · co-borrower"),
    (400, 499, "Marginal",   "#e65100", "Review · max ₹75,000 · collateral required"),
    (300, 399, "Poor",       "#b71c1c", "Reject · recommend remediation plan"),
]

def prob_to_score(prob: float) -> dict:
    score = int(300 + np.clip(prob, 0, 1) * 600)
    for lo, hi, band, color, action in SCORE_BANDS:
        if lo <= score <= hi:
            return {"score":score,"band":band,"color":color,
                    "action":action,"prob":round(prob,4)}
    return {"score":score,"band":"Unknown","color":"#546e7a",
            "action":"Manual review","prob":round(prob,4)}


def score_components(row: pd.Series) -> dict:
    safe = lambda col,lo,hi: float(np.clip((row.get(col,(lo+hi)/2)-lo)/(hi-lo),0,1))
    return {
        "Crop health (NDVI)":      round(safe("ndvi_mean",0,1)*100),
        "Soil quality":            round(safe("soil_score",0,1)*100),
        "Water availability":      round((1-safe("water_stress",0,1))*100),
        "Land record clarity":     round(float(row.get("clear_title",0))*100),
        "Satellite crop match":    round(float(row.get("crop_match",0))*100),
        "Loan viability ratio":    round(safe("loan_viability",0,5)*100),
        "Productivity trend":      round(safe("productivity",0,1)*100),
        "Repayment history":       round((1-float(row.get("prev_default",0)))*100),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Main training run
# ═══════════════════════════════════════════════════════════════════════════════

def run_training(X_tr, X_te, y_tr, y_te,
                 ct,             # fitted ColumnTransformer
                 feat_names: list,
                 fast=False) -> dict:
    from src.data.preprocessor import build_column_transformer

    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models  = get_models(fast=fast)
    all_res = {}
    pipes   = {}

    for name, clf in models.items():
        log.info(f"Training {name}…")
        t0 = time.perf_counter()

        # Fresh preprocessor per model (avoids leakage across models)
        pre  = build_column_transformer(scale=isinstance(clf, LogisticRegression))
        pipe = Pipeline([("preprocessor", pre), ("clf", clf)])

        # 5-fold CV on training set
        cv_res = cross_validate(
            pipe, X_tr, y_tr, cv=cv,
            scoring={"roc_auc":"roc_auc","f1":"f1","ap":"average_precision"},
            n_jobs=-1, error_score="raise",
        )

        # Full fit on train → evaluate on held-out test
        pipe.fit(X_tr, y_tr)
        train_s = round(time.perf_counter()-t0, 2)
        metrics = evaluate(name, pipe, X_te, y_te)
        metrics.update({
            "cv_auc_mean": round(cv_res["test_roc_auc"].mean(), 5),
            "cv_auc_std":  round(cv_res["test_roc_auc"].std(),  5),
            "cv_f1_mean":  round(cv_res["test_f1"].mean(),      5),
            "cv_ap_mean":  round(cv_res["test_ap"].mean(),      5),
            "train_s":     train_s,
        })
        all_res[name] = metrics
        pipes[name]   = pipe

        log.info(
            f"  {name}: AUC={metrics['roc_auc']:.4f}  "
            f"F1={metrics['f1']:.4f}  MCC={metrics['mcc']:.4f}  "
            f"CV={metrics['cv_auc_mean']:.4f}±{metrics['cv_auc_std']:.4f}  "
            f"train={train_s}s"
        )

    # Best by test ROC-AUC
    best_name = max(all_res, key=lambda k: all_res[k]["roc_auc"])
    best_pipe = pipes[best_name]
    log.info(f"\nBest: {best_name}  AUC={all_res[best_name]['roc_auc']:.5f}")

    # Feature importances
    fi_df = get_importances(best_pipe, X_te, y_te, feat_names)
    fi_df.to_csv(MDL_DIR / "feature_importances.csv", index=False)

    # Persist
    joblib.dump(best_pipe, MDL_DIR / "best_model.pkl")
    joblib.dump(pipes,     MDL_DIR / "all_models.pkl")

    # Evaluation report (strip numpy arrays before serialising)
    safe = lambda m: {k:v for k,v in m.items()
                      if not isinstance(v, np.ndarray)}
    report = {
        "generated_at": pd.Timestamp.now().isoformat(),
        "best_model":   best_name,
        "test_n":       int(len(y_te)),
        "class_dist":   y_tr.value_counts().to_dict(),
        "models":       {k: safe(v) for k,v in all_res.items()},
        "top_features": (fi_df[fi_df["method"]=="tree_gain"]
                         .nlargest(15,"importance")
                         [["feature","importance"]]
                         .to_dict("records")),
    }
    with open(RPT_DIR / "model_evaluation.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    return {
        "results":   all_res,
        "pipes":     pipes,
        "best_name": best_name,
        "best_pipe": best_pipe,
        "fi_df":     fi_df,
        "report":    report,
    }


if __name__ == "__main__":
    import sys; sys.path.insert(0, str(Path(__file__).parents[2]))
    from src.data.data_puller   import DataOrchestrator
    from src.data.preprocessor  import run_preprocessing, get_feature_names, build_column_transformer

    orch   = DataOrchestrator("Kolar", 2000)
    raw    = orch.pull_all()
    master = orch.build_master()
    X_tr,X_te,y_tr,y_te,ct,qr = run_preprocessing(master, orch.timings)
    fn  = get_feature_names(ct)
    res = run_training(X_tr, X_te, y_tr, y_te, ct, fn, fast=True)
    print(f"\nBest: {res['best_name']}  AUC={res['results'][res['best_name']]['roc_auc']:.5f}")
