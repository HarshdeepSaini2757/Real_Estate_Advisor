import os, warnings, time, json, io
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import mlflow
import mlflow.xgboost
import mlflow.sklearn
from mlflow.models.signature import infer_signature

from sklearn.model_selection  import (train_test_split, StratifiedKFold,
                                       KFold, cross_val_score)
from sklearn.preprocessing    import StandardScaler
from sklearn.metrics          import (accuracy_score, f1_score,
                                       precision_score, recall_score,
                                       roc_auc_score, confusion_matrix,
                                       classification_report, roc_curve,
                                       mean_squared_error,
                                       mean_absolute_error, r2_score)
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
DATA_PATH    = "data/engineered_housing.csv"
MODEL_DIR    = "models"
MLFLOW_DIR   = "mlruns"          # local tracking store
ARTIFACT_TMP = "outputs/mlflow_artifacts"
SEED         = 42
BG           = "#F8F9FA"

os.makedirs(MODEL_DIR,    exist_ok=True)
os.makedirs(ARTIFACT_TMP, exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)

# ── shared feature list ───────────────────────────────────────────────────────
FEATURES = [
    "BHK", "Size_in_SqFt", "Floor_No", "Total_Floors",
    "Nearby_Schools", "Nearby_Hospitals",
    "Property_Type", "Furnished_Status",
    "Public_Transport_Accessibility", "Parking_Space",
    "Security", "Facing", "Owner_Type", "Availability_Status",
    "City", "State",
    "Price_per_SqFt", "Age_of_Property", "Floor_Ratio",
    "Amenities_Count", "School_Density_Score",
    "Hospital_Score", "Infrastructure_Score", "Size_per_BHK",
]

CLF_TARGET = "Good_Investment"
REG_TARGET = "Future_Price_5yr"

# ── best tuned params (from train_classification / train_regression) ──────────
# These are loaded from saved metadata if available, else use these defaults
CLF_BEST_PARAMS = {
    "n_estimators"     : 300,
    "max_depth"        : 8,
    "learning_rate"    : 0.15,
    "subsample"        : 1.0,
    "colsample_bytree" : 1.0,
    "min_child_weight" : 5,
    "gamma"            : 0.3,
    "reg_alpha"        : 0.5,
    "reg_lambda"       : 1.5,
}

REG_BEST_PARAMS = {
    "n_estimators"     : 300,
    "max_depth"        : 6,
    "learning_rate"    : 0.1,
    "subsample"        : 0.9,
    "colsample_bytree" : 0.9,
    "min_child_weight" : 1,
    "gamma"            : 0.1,
    "reg_alpha"        : 0.01,
    "reg_lambda"       : 1.0,
}

BASELINE_PARAMS = {
    "n_estimators"  : 100,
    "max_depth"     : 6,
    "learning_rate" : 0.1,
}


def divider(title=""):
    print(f"\n{'='*64}")
    if title:
        print(f"  {title}")
        print("=" * 64)


# DATA LOADING & SPLITTING  (shared by both experiments)
def load_and_split():
    divider("Loading & splitting data")
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES]

    # Classification split
    y_clf = df[CLF_TARGET]
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X, y_clf, test_size=0.20, random_state=SEED, stratify=y_clf)
    Xc_tr, Xc_val, yc_tr, yc_val = train_test_split(
        Xc_tr, yc_tr, test_size=0.25, random_state=SEED, stratify=yc_tr)

    # Regression split
    y_reg = df[REG_TARGET]
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        X, y_reg, test_size=0.20, random_state=SEED)
    Xr_tr, Xr_val, yr_tr, yr_val = train_test_split(
        Xr_tr, yr_tr, test_size=0.25, random_state=SEED)

    dataset_info = {
        "total_rows"        : len(df),
        "feature_count"     : len(FEATURES),
        "clf_train_rows"    : len(Xc_tr),
        "clf_val_rows"      : len(Xc_val),
        "clf_test_rows"     : len(Xc_te),
        "clf_positive_rate" : round(float(y_clf.mean()), 4),
        "reg_train_rows"    : len(Xr_tr),
        "reg_test_rows"     : len(Xr_te),
        "reg_target_mean"   : round(float(y_reg.mean()), 2),
        "reg_target_std"    : round(float(y_reg.std()),  2),
    }

    print(f"  Total rows      : {len(df):,}")
    print(f"  Features        : {len(FEATURES)}")
    print(f"  CLF train/val/test : "
          f"{len(Xc_tr):,} / {len(Xc_val):,} / {len(Xc_te):,}")
    print(f"  REG train/val/test : "
          f"{len(Xr_tr):,} / {len(Xr_val):,} / {len(Xr_te):,}")

    return (Xc_tr, Xc_val, Xc_te, yc_tr, yc_val, yc_te,
            Xr_tr, Xr_val, Xr_te, yr_tr, yr_val, yr_te,
            dataset_info)


# ARTIFACT HELPERS
def make_confusion_matrix_plot(y_true, y_pred, run_name):
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    tn, fp, fn, tp = cm.ravel()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), facecolor=BG)
    fig.suptitle(f"Confusion Matrix — {run_name}",
                 fontsize=12, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Good","Good"],
                yticklabels=["Not Good","Good"],
                linewidths=1, ax=ax, cbar=False,
                annot_kws={"size":13})
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Raw Counts")

    ax2 = axes[1]; ax2.set_facecolor(BG)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=["Not Good","Good"],
                yticklabels=["Not Good","Good"],
                linewidths=1, ax=ax2, cbar=False,
                annot_kws={"size":12})
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    ax2.set_title("Normalised (%)")

    fig.text(0.5, -0.04,
             f"TP={tp:,}  TN={tn:,}  FP={fp:,}  FN={fn:,}  "
             f"Sensitivity={tp/(tp+fn)*100:.1f}%  "
             f"Specificity={tn/(tn+fp)*100:.1f}%",
             ha="center", fontsize=9, color="#444")

    plt.tight_layout()
    path = os.path.join(ARTIFACT_TMP, f"confusion_matrix_{run_name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def make_roc_curve_plot(y_true, y_proba, auc_val, run_name):
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    opt_idx = np.argmax(tpr - fpr)
    opt_thr = thresholds[opt_idx]

    fig, ax = plt.subplots(figsize=(7, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(fpr, tpr, color="#4C72B0", lw=2.5,
            label=f"XGBoost  AUC = {auc_val:.4f}")
    ax.plot([0,1],[0,1], "--", color="#aaa", lw=1.5,
            label="Random Classifier")
    ax.scatter([fpr[opt_idx]], [tpr[opt_idx]],
               color="#E63946", s=80, zorder=5,
               label=f"Optimal threshold = {opt_thr:.3f}")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#4C72B0")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — {run_name}")
    ax.legend(fontsize=9)
    plt.tight_layout()
    path = os.path.join(ARTIFACT_TMP, f"roc_curve_{run_name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path, opt_thr


def make_actual_vs_predicted_plot(y_true, y_pred, r2_val, run_name):
    residuals = np.array(y_true) - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
    fig.suptitle(f"Actual vs Predicted — {run_name}",
                 fontsize=12, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    ax.scatter(y_true, y_pred, alpha=0.2, s=5,
               color="#4C72B0", rasterized=True)
    lims = [float(min(y_true.min(), y_pred.min())),
            float(max(y_true.max(), y_pred.max()))]
    ax.plot(lims, lims, "r--", lw=2, label="Perfect prediction")
    ax.set_xlabel("Actual Future Price (₹ Lakhs)")
    ax.set_ylabel("Predicted Future Price (₹ Lakhs)")
    ax.set_title(f"Actual vs Predicted  (R² = {r2_val:.6f})")
    ax.legend(fontsize=9)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    sns.histplot(residuals, bins=60, kde=True, color="#DD8452",
                 ax=ax2, alpha=0.75, edgecolor="white")
    ax2.axvline(0, color="#E63946", lw=2, linestyle="--", label="Zero error")
    ax2.axvline(residuals.mean(), color="#55A868", lw=2,
                label=f"Mean = {residuals.mean():.2f}L")
    ax2.set_xlabel("Residual (₹ Lakhs)")
    ax2.set_ylabel("Count")
    ax2.set_title("Residual Distribution")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(ARTIFACT_TMP,
                        f"actual_vs_predicted_{run_name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def make_feature_importance_plot(model, feature_names, run_name, kind):
    imp_gain = model.get_booster().get_score(importance_type="gain")
    s = pd.Series(imp_gain)
    if len(s) > 0 and s.index[0].startswith("f"):
        mapping = {f"f{i}": n for i, n in enumerate(feature_names)}
        s.index = [mapping.get(k, k) for k in s.index]
    s = s.reindex(feature_names).fillna(0).sort_values(ascending=True)
    top = s.nlargest(20).sort_values()

    fig, ax = plt.subplots(figsize=(9, 7), facecolor=BG)
    ax.set_facecolor(BG)
    color = "#4C72B0" if kind == "clf" else "#55A868"
    ax.barh(top.index, top.values, color=color,
            edgecolor="white", height=0.7, alpha=0.85)
    ax.set_title(f"Top 20 Features by Gain — {run_name}",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Gain Score")
    ax.xaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    plt.tight_layout()
    path = os.path.join(ARTIFACT_TMP,
                        f"feature_importance_{run_name}.png")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


def save_classification_report_txt(y_true, y_pred, run_name):
    report = classification_report(
        y_true, y_pred,
        target_names=["Not Good (0)", "Good (1)"])
    path = os.path.join(ARTIFACT_TMP,
                        f"classification_report_{run_name}.txt")
    with open(path, "w") as f:
        f.write(f"Classification Report — {run_name}\n")
        f.write("=" * 50 + "\n")
        f.write(report)
    return path


# EXPERIMENT 1 — CLASSIFICATION
def run_classification_experiment(
        Xc_tr, Xc_val, Xc_te,
        yc_tr, yc_val, yc_te, dataset_info):

    divider("EXPERIMENT 1 — real_estate_classifier")

    mlflow.set_experiment("real_estate_classifier")

    # Combine train+val for final model (same as train_classification.py)
    Xc_full = pd.concat([Xc_tr, Xc_val], ignore_index=True)
    yc_full = pd.concat([yc_tr, yc_val], ignore_index=True)

    best_run_id   = None
    best_f1       = -1

    for run_label, params, is_tuned in [
        ("baseline_xgboost", BASELINE_PARAMS, False),
        ("tuned_xgboost",    CLF_BEST_PARAMS,  True),
    ]:
        print(f"\n  Starting run: {run_label}")

        with mlflow.start_run(run_name=run_label) as run:
            run_id = run.info.run_id

            # ── tags ────────────────────────────────────────────────────
            mlflow.set_tags({
                "model_type"   : "XGBClassifier",
                "problem_type" : "binary_classification",
                "target"       : CLF_TARGET,
                "tuned"        : str(is_tuned),
                "phase"        : "Phase 5 — Modelling",
                "project"      : "Real Estate Investment Advisor",
                "dataset"      : "india_housing_prices",
                "author"       : "real_estate_advisor",
            })

            # ── log dataset info ─────────────────────────────────────────
            mlflow.log_params({
                "dataset_total_rows"    : dataset_info["total_rows"],
                "dataset_features"      : dataset_info["feature_count"],
                "train_rows"            : dataset_info["clf_train_rows"],
                "val_rows"              : dataset_info["clf_val_rows"],
                "test_rows"             : dataset_info["clf_test_rows"],
                "positive_class_rate"   : dataset_info["clf_positive_rate"],
                "split_strategy"        : "stratified_60_20_20",
                "random_seed"           : SEED,
            })

            # ── log hyperparameters ──────────────────────────────────────
            mlflow.log_params(params)

            # ── train ────────────────────────────────────────────────────
            model = XGBClassifier(
                **params,
                random_state = SEED,
                eval_metric  = "logloss",
                verbosity    = 0,
            )
            t0 = time.time()
            model.fit(Xc_full if is_tuned else Xc_tr, 
                      yc_full if is_tuned else yc_tr)
            train_time = time.time() - t0

            # ── cross-validation metrics ─────────────────────────────────
            skf = StratifiedKFold(n_splits=5, shuffle=True,
                                   random_state=SEED)
            X_cv = Xc_full if is_tuned else Xc_tr
            y_cv = yc_full if is_tuned else yc_tr

            for metric in ["accuracy", "f1", "roc_auc"]:
                cv_scores = cross_val_score(
                    XGBClassifier(**params, random_state=SEED,
                                  eval_metric="logloss", verbosity=0),
                    X_cv, y_cv, cv=skf, scoring=metric, n_jobs=-1)
                mlflow.log_metric(f"cv_{metric}_mean", float(cv_scores.mean()))
                mlflow.log_metric(f"cv_{metric}_std",  float(cv_scores.std()))
                for i, s in enumerate(cv_scores):
                    mlflow.log_metric(f"cv_{metric}_fold_{i+1}", float(s))

            # ── test set evaluation ──────────────────────────────────────
            y_pred  = model.predict(Xc_te)
            y_proba = model.predict_proba(Xc_te)[:, 1]

            acc  = accuracy_score(yc_te, y_pred)
            f1   = f1_score(yc_te, y_pred)
            prec = precision_score(yc_te, y_pred)
            rec  = recall_score(yc_te, y_pred)
            auc  = roc_auc_score(yc_te, y_proba)

            mlflow.log_metrics({
                "test_accuracy"  : acc,
                "test_f1"        : f1,
                "test_precision" : prec,
                "test_recall"    : rec,
                "test_roc_auc"   : auc,
                "train_time_sec" : train_time,
            })

            print(f"    Accuracy : {acc*100:.2f}%")
            print(f"    F1       : {f1:.4f}")
            print(f"    ROC-AUC  : {auc:.4f}")

            # ── artifacts: plots ─────────────────────────────────────────
            cm_path = make_confusion_matrix_plot(
                yc_te, y_pred, run_label)
            roc_path, opt_thr = make_roc_curve_plot(
                yc_te, y_proba, auc, run_label)
            fi_path = make_feature_importance_plot(
                model, FEATURES, run_label, "clf")
            cr_path = save_classification_report_txt(
                yc_te, y_pred, run_label)

            mlflow.log_artifact(cm_path,  artifact_path="plots")
            mlflow.log_artifact(roc_path, artifact_path="plots")
            mlflow.log_artifact(fi_path,  artifact_path="plots")
            mlflow.log_artifact(cr_path,  artifact_path="reports")
            mlflow.log_metric("optimal_threshold", opt_thr)

            # ── log model ────────────────────────────────────────────────
            signature = infer_signature(
                Xc_te, model.predict_proba(Xc_te))
            mlflow.xgboost.log_model(
                model,
                artifact_path = "model",
                signature     = signature,
                input_example = Xc_te.head(3),
            )

            # ── save locally too ─────────────────────────────────────────
            if is_tuned:
                joblib.dump(model,
                    os.path.join(MODEL_DIR, "classifier.pkl"))
                mlflow.log_artifact(
                    os.path.join(MODEL_DIR, "classifier.pkl"),
                    artifact_path="model_pkl")
                print(f"    classifier.pkl updated → models/")

            # ── track best run ───────────────────────────────────────────
            if f1 > best_f1:
                best_f1     = f1
                best_run_id = run_id

    # ── register best model ──────────────────────────────────────────────────
    print(f"\n  Best run ID : {best_run_id}  (F1 = {best_f1:.4f})")
    try:
        model_uri = f"runs:/{best_run_id}/model"
        result = mlflow.register_model(
            model_uri      = model_uri,
            name           = "RealEstate_GoodInvestment_Classifier",
        )
        print(f"  Registered  : {result.name}  v{result.version}")
    except Exception as e:
        print(f"  Model registry note: {e}")

    return best_run_id


# EXPERIMENT 2 — REGRESSION
def run_regression_experiment(
        Xr_tr, Xr_val, Xr_te,
        yr_tr, yr_val, yr_te, dataset_info):

    divider("EXPERIMENT 2 — real_estate_regressor")

    mlflow.set_experiment("real_estate_regressor")

    Xr_full = pd.concat([Xr_tr, Xr_val], ignore_index=True)
    yr_full = pd.concat([yr_tr, yr_val], ignore_index=True)

    best_run_id = None
    best_r2     = -999

    for run_label, params, is_tuned in [
        ("baseline_xgboost", BASELINE_PARAMS, False),
        ("tuned_xgboost",    REG_BEST_PARAMS,  True),
    ]:
        print(f"\n  Starting run: {run_label}")

        with mlflow.start_run(run_name=run_label) as run:
            run_id = run.info.run_id

            # ── tags ─────────────────────────────────────────────────────
            mlflow.set_tags({
                "model_type"   : "XGBRegressor",
                "problem_type" : "regression",
                "target"       : REG_TARGET,
                "tuned"        : str(is_tuned),
                "phase"        : "Phase 5 — Modelling",
                "project"      : "Real Estate Investment Advisor",
                "dataset"      : "india_housing_prices",
                "author"       : "real_estate_advisor",
            })

            # ── dataset info ──────────────────────────────────────────────
            mlflow.log_params({
                "dataset_total_rows" : dataset_info["total_rows"],
                "dataset_features"   : dataset_info["feature_count"],
                "train_rows"         : dataset_info["reg_train_rows"],
                "test_rows"          : dataset_info["reg_test_rows"],
                "target_mean_lakhs"  : dataset_info["reg_target_mean"],
                "target_std_lakhs"   : dataset_info["reg_target_std"],
                "split_strategy"     : "random_60_20_20",
                "random_seed"        : SEED,
            })

            # ── hyperparameters ───────────────────────────────────────────
            mlflow.log_params(params)

            # ── train ─────────────────────────────────────────────────────
            model = XGBRegressor(
                **params,
                random_state = SEED,
                verbosity    = 0,
            )
            t0 = time.time()
            model.fit(Xr_full if is_tuned else Xr_tr,
                      yr_full if is_tuned else yr_tr)
            train_time = time.time() - t0

            # ── cross-validation ──────────────────────────────────────────
            kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
            X_cv = Xr_full if is_tuned else Xr_tr
            y_cv = yr_full if is_tuned else yr_tr

            for metric, sk_name in [
                ("r2",   "r2"),
                ("rmse", "neg_root_mean_squared_error"),
                ("mae",  "neg_mean_absolute_error"),
            ]:
                cv_scores = cross_val_score(
                    XGBRegressor(**params, random_state=SEED, verbosity=0),
                    X_cv, y_cv, cv=kf,
                    scoring=sk_name, n_jobs=-1)
                if sk_name.startswith("neg_"):
                    cv_scores = -cv_scores
                mlflow.log_metric(f"cv_{metric}_mean",
                                  float(cv_scores.mean()))
                mlflow.log_metric(f"cv_{metric}_std",
                                  float(cv_scores.std()))
                for i, s in enumerate(cv_scores):
                    mlflow.log_metric(f"cv_{metric}_fold_{i+1}", float(s))

            # ── test set evaluation ───────────────────────────────────────
            y_pred = model.predict(Xr_te)
            y_true = np.array(yr_te)

            rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
            mae   = float(mean_absolute_error(y_true, y_pred))
            r2    = float(r2_score(y_true, y_pred))
            mape  = float(np.mean(np.abs((y_true-y_pred)/y_true)) * 100)
            medae = float(np.median(np.abs(y_true - y_pred)))
            evs   = float(1 - np.var(y_true-y_pred) / np.var(y_true))

            # within-tolerance accuracy
            pct_5  = float((np.abs(y_true-y_pred) <= 5).mean()  * 100)
            pct_10 = float((np.abs(y_true-y_pred) <= 10).mean() * 100)
            pct_20 = float((np.abs(y_true-y_pred) <= 20).mean() * 100)

            mlflow.log_metrics({
                "test_rmse"              : rmse,
                "test_mae"               : mae,
                "test_r2"                : r2,
                "test_mape_pct"          : mape,
                "test_median_abs_error"  : medae,
                "test_explained_variance": evs,
                "pct_within_5L"          : pct_5,
                "pct_within_10L"         : pct_10,
                "pct_within_20L"         : pct_20,
                "train_time_sec"         : train_time,
            })

            print(f"    RMSE  : ₹{rmse:.2f}L")
            print(f"    MAE   : ₹{mae:.2f}L")
            print(f"    R²    : {r2:.6f}")
            print(f"    MAPE  : {mape:.4f}%")
            print(f"    Within ±₹5L : {pct_5:.1f}%")

            # ── artifacts ─────────────────────────────────────────────────
            avp_path = make_actual_vs_predicted_plot(
                yr_te, y_pred, r2, run_label)
            fi_path  = make_feature_importance_plot(
                model, FEATURES, run_label, "reg")

            mlflow.log_artifact(avp_path, artifact_path="plots")
            mlflow.log_artifact(fi_path,  artifact_path="plots")

            # Per-band RMSE as separate metrics
            bands = [(0,150,"budget"),(150,300,"mid"),
                     (300,500,"premium"),(500,9999,"luxury")]
            for lo, hi, label in bands:
                mask = (y_true >= lo) & (y_true < hi)
                if mask.sum() > 10:
                    band_rmse = float(np.sqrt(
                        mean_squared_error(y_true[mask], y_pred[mask])))
                    mlflow.log_metric(f"test_rmse_{label}", band_rmse)

            # ── log model ─────────────────────────────────────────────────
            signature = infer_signature(
                Xr_te, model.predict(Xr_te))
            mlflow.xgboost.log_model(
                model,
                artifact_path = "model",
                signature     = signature,
                input_example = Xr_te.head(3),
            )

            if is_tuned:
                joblib.dump(model,
                    os.path.join(MODEL_DIR, "regressor.pkl"))
                mlflow.log_artifact(
                    os.path.join(MODEL_DIR, "regressor.pkl"),
                    artifact_path="model_pkl")
                print(f"    regressor.pkl updated → models/")

            if r2 > best_r2:
                best_r2     = r2
                best_run_id = run_id

    # ── register best model ──────────────────────────────────────────────────
    print(f"\n  Best run ID : {best_run_id}  (R² = {best_r2:.6f})")
    try:
        model_uri = f"runs:/{best_run_id}/model"
        result = mlflow.register_model(
            model_uri = model_uri,
            name      = "RealEstate_FuturePrice_Regressor",
        )
        print(f"  Registered  : {result.name}  v{result.version}")
    except Exception as e:
        print(f"  Model registry note: {e}")

    return best_run_id


# SUMMARY DASHBOARD  (printed after both experiments)
def print_summary():
    divider("MLflow Tracking Complete — Summary")

    clf_runs = mlflow.search_runs(
        experiment_names=["real_estate_classifier"],
        order_by=["metrics.test_f1 DESC"])
    reg_runs = mlflow.search_runs(
        experiment_names=["real_estate_regressor"],
        order_by=["metrics.test_r2 DESC"])

    print("\n  CLASSIFICATION RUNS:")
    print(f"  {'Run Name':<25} {'Accuracy':>10} {'F1':>10} "
          f"{'ROC-AUC':>10}")
    print(f"  {'-'*58}")
    for _, row in clf_runs.iterrows():
        name = row.get("tags.mlflow.runName", "?")
        acc  = row.get("metrics.test_accuracy", 0)
        f1   = row.get("metrics.test_f1", 0)
        auc  = row.get("metrics.test_roc_auc", 0)
        print(f"  {name:<25} {acc*100:>9.2f}% {f1:>10.4f} {auc:>10.4f}")

    print("\n  REGRESSION RUNS:")
    print(f"  {'Run Name':<25} {'RMSE (L)':>10} {'MAE (L)':>9} "
          f"{'R²':>10} {'MAPE%':>8}")
    print(f"  {'-'*65}")
    for _, row in reg_runs.iterrows():
        name  = row.get("tags.mlflow.runName", "?")
        rmse  = row.get("metrics.test_rmse", 0)
        mae   = row.get("metrics.test_mae", 0)
        r2    = row.get("metrics.test_r2", 0)
        mape  = row.get("metrics.test_mape_pct", 0)
        print(f"  {name:<25} {rmse:>10.2f} {mae:>9.2f} "
              f"{r2:>10.6f} {mape:>7.4f}%")

    print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │  View all experiments in the MLflow UI:                 │
  │                                                         │
  │    mlflow ui --port 5000                                │
  │    → open  http://localhost:5000                        │
  │                                                         │
  │  Registered models available at:                        │
  │    → http://localhost:5000/#/models                     │
  └─────────────────────────────────────────────────────────┘
""")


# MAIN
def main():
    total_start = time.time()
    print("\n" + "=" * 64)
    print("  MLflow Tracking — Real Estate Investment Advisor")
    print("  Tracking URI:", mlflow.get_tracking_uri())
    print("=" * 64)

    # Windows-safe URI: sqlite backend works on all platforms including Windows
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # Load and split data once
    (Xc_tr, Xc_val, Xc_te, yc_tr, yc_val, yc_te,
     Xr_tr, Xr_val, Xr_te, yr_tr, yr_val, yr_te,
     dataset_info) = load_and_split()

    # Run both experiments
    clf_best = run_classification_experiment(
        Xc_tr, Xc_val, Xc_te,
        yc_tr, yc_val, yc_te, dataset_info)

    reg_best = run_regression_experiment(
        Xr_tr, Xr_val, Xr_te,
        yr_tr, yr_val, yr_te, dataset_info)

    print_summary()

    total = time.time() - total_start
    print(f"  Total time : {total/60:.1f} min")
    print(f"  Next step  → python app/streamlit_app.py")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()