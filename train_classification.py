import os, warnings, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import joblib

from sklearn.model_selection  import (train_test_split, StratifiedKFold,
                                       RandomizedSearchCV, cross_val_score)
from sklearn.preprocessing    import StandardScaler
from sklearn.metrics          import (accuracy_score, f1_score,
                                       precision_score, recall_score,
                                       roc_auc_score, confusion_matrix,
                                       classification_report,
                                       ConfusionMatrixDisplay, roc_curve)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ── paths ───────────────────────────────────────────────────────────────────
DATA_PATH  = "data/engineered_housing.csv"
MODEL_DIR  = "models"
PLOT_DIR   = "outputs/plots"
SEED       = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
BG = "#F8F9FA"

# ── feature list ─────────────────────────────────────────────────────────────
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
TARGET = "Good_Investment"


def divider(title=""):
    print(f"\n{'='*62}")
    if title:
        print(f"  {title}")
        print(f"{'='*62}")


# STEP 1 — LOAD DATA
def load_data():
    divider("STEP 1 — Load Data")
    df = pd.read_csv(DATA_PATH)
    print(f"  Rows     : {len(df):,}")
    print(f"  Features : {len(FEATURES)}")
    print(f"  Target   : {TARGET}  "
          f"(pos={df[TARGET].mean()*100:.1f}%)")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


# STEP 2 — DATA SPLIT  (stratified to preserve class ratio)
def split_data(X, y):
    divider("STEP 2 — Train / Val / Test Split  (60 / 20 / 20)")

    # First: carve out 20% test set
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)

    # Then: split remaining into 75/25 → giving 60/20 overall
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp)

    print(f"  Train  : {len(X_train):>7,}  "
          f"(pos={y_train.mean()*100:.1f}%)")
    print(f"  Val    : {len(X_val):>7,}  "
          f"(pos={y_val.mean()*100:.1f}%)")
    print(f"  Test   : {len(X_test):>7,}  "
          f"(pos={y_test.mean()*100:.1f}%)")

    # Scale features  (XGBoost doesn't need scaling but helps other models
    # and makes coeff comparison fair — included for completeness)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler_clf.pkl"))
    print(f"  Scaler saved → models/scaler_clf.pkl")

    return (X_train, X_val, X_test,
            X_train_sc, X_val_sc, X_test_sc,
            y_train, y_val, y_test)


# STEP 3 — BASELINE MODEL
def baseline_model(X_train, y_train, X_val, y_val):
    divider("STEP 3 — Baseline XGBoost  (default params)")

    base = XGBClassifier(
        n_estimators   = 100,
        max_depth      = 6,
        learning_rate  = 0.1,
        random_state   = SEED,
        eval_metric    = "logloss",
        verbosity      = 0,
    )
    t0 = time.time()
    base.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred  = base.predict(X_val)
    y_proba = base.predict_proba(X_val)[:, 1]

    print(f"  Train time    : {elapsed:.1f}s")
    print(f"  Val Accuracy  : {accuracy_score(y_val, y_pred)*100:.2f}%")
    print(f"  Val F1        : {f1_score(y_val, y_pred):.4f}")
    print(f"  Val ROC-AUC   : {roc_auc_score(y_val, y_proba):.4f}")

    return base


# STEP 4 — 5-FOLD STRATIFIED CROSS-VALIDATION
def cross_validate(X_train, y_train):
    divider("STEP 4 — 5-Fold Stratified Cross-Validation")

    cv_model = XGBClassifier(
        n_estimators   = 100,
        max_depth      = 6,
        learning_rate  = 0.1,
        random_state   = SEED,
        eval_metric    = "logloss",
        verbosity      = 0,
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    results = {}
    for metric in ["accuracy", "f1", "roc_auc", "precision", "recall"]:
        scores = cross_val_score(cv_model, X_train, y_train,
                                 cv=skf, scoring=metric, n_jobs=-1)
        results[metric] = scores
        print(f"  {metric:<12}  "
              f"{scores.mean():.4f}  ±  {scores.std():.4f}  "
              f"|  folds: {[round(s,3) for s in scores]}")

    return results


# STEP 5 — HYPERPARAMETER TUNING  (RandomizedSearchCV)
def tune_hyperparams(X_train, y_train):
    divider("STEP 5 — Hyperparameter Tuning  (RandomizedSearchCV, 20 iters)")

    param_dist = {
        "n_estimators"       : [100, 200, 300, 400, 500],
        "max_depth"          : [3, 4, 5, 6, 7, 8],
        "learning_rate"      : [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
        "subsample"          : [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree"   : [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight"   : [1, 3, 5, 7],
        "gamma"              : [0, 0.1, 0.2, 0.3, 0.5],
        "reg_alpha"          : [0, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda"         : [0.5, 1.0, 1.5, 2.0],
    }

    base_xgb = XGBClassifier(
        random_state = SEED,
        eval_metric  = "logloss",
        verbosity    = 0,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    search = RandomizedSearchCV(
        estimator          = base_xgb,
        param_distributions = param_dist,
        n_iter             = 20,
        scoring            = "f1",
        cv                 = skf,
        random_state       = SEED,
        n_jobs             = -1,
        verbose            = 1,
        refit              = True,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"\n  Search time      : {elapsed:.1f}s")
    print(f"  Best CV F1       : {search.best_score_:.4f}")
    print(f"  Best params:")
    for k, v in search.best_params_.items():
        print(f"    {k:<25} : {v}")

    return search.best_estimator_, search.best_params_


# STEP 6 — FINAL MODEL TRAINING
def train_final(best_params, X_train, y_train, X_val, y_val):
    divider("STEP 6 — Final Model  (train + val combined)")

    # Combine train + val for final fit  (test set untouched)
    X_full = pd.concat([X_train, X_val], ignore_index=True)
    y_full = pd.concat([y_train, y_val], ignore_index=True)

    final = XGBClassifier(
        **best_params,
        random_state = SEED,
        eval_metric  = "logloss",
        verbosity    = 0,
    )

    t0 = time.time()
    final.fit(X_full, y_full)
    elapsed = time.time() - t0

    print(f"  Train time  : {elapsed:.1f}s")
    print(f"  Rows used   : {len(X_full):,}")

    return final


# STEP 7 — EVALUATION ON HOLD-OUT TEST SET
def evaluate(model, X_test, y_test, label="Final Model"):
    divider(f"STEP 7 — Evaluation on Test Set  [{label}]")

    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)

    print(f"\n  {'Metric':<18}  {'Score':>8}")
    print(f"  {'-'*28}")
    print(f"  {'Accuracy':<18}  {acc*100:>7.2f}%")
    print(f"  {'Precision':<18}  {prec*100:>7.2f}%")
    print(f"  {'Recall':<18}  {rec*100:>7.2f}%")
    print(f"  {'F1 Score':<18}  {f1:>8.4f}")
    print(f"  {'ROC-AUC':<18}  {auc:>8.4f}")

    print(f"\n  Classification Report:\n")
    print(classification_report(y_test, y_pred,
          target_names=["Not Good (0)", "Good (1)"]))

    metrics = dict(accuracy=acc, precision=prec,
                   recall=rec, f1=f1, roc_auc=auc)
    return metrics, y_pred, y_proba


# STEP 8 — PLOTS
def plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Confusion Matrix Analysis", fontsize=13, fontweight="bold")

    # Left: standard heatmap
    ax = axes[0]; ax.set_facecolor(BG)
    disp = ConfusionMatrixDisplay(cm,
               display_labels=["Not Good (0)", "Good (1)"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix — Raw Counts")
    ax.grid(False)

    # Right: normalised (shows %)
    ax2 = axes[1]; ax2.set_facecolor(BG)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=["Not Good", "Good"],
                yticklabels=["Not Good", "Good"],
                linewidths=1, ax=ax2, cbar=False,
                annot_kws={"size": 13})
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    ax2.set_title("Confusion Matrix — Normalised (%)")

    # Stats annotation
    fig.text(0.5, -0.06,
             f"TP={tp:,}  |  TN={tn:,}  |  FP={fp:,}  |  FN={fn:,}  "
             f"|  Specificity={tn/(tn+fp)*100:.1f}%  "
             f"|  Sensitivity={tp/(tp+fn)*100:.1f}%",
             ha="center", fontsize=10, color="#444")

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "clf_confusion_matrix.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_roc_curve(y_test, y_proba, auc_score):
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    # Optimal threshold = point closest to top-left corner
    optimal_idx = np.argmax(tpr - fpr)
    opt_threshold = thresholds[optimal_idx]
    opt_fpr = fpr[optimal_idx]
    opt_tpr = tpr[optimal_idx]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("ROC Curve & Probability Distribution",
                 fontsize=13, fontweight="bold")

    # Left: ROC
    ax = axes[0]; ax.set_facecolor(BG)
    ax.plot(fpr, tpr, color="#4C72B0", lw=2.5,
            label=f"XGBoost  (AUC = {auc_score:.4f})")
    ax.plot([0,1],[0,1], color="#aaa", lw=1.5, linestyle="--",
            label="Random Classifier")
    ax.scatter([opt_fpr], [opt_tpr], color="#E63946", s=80, zorder=5,
               label=f"Optimal threshold = {opt_threshold:.3f}")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#4C72B0")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title("ROC Curve")
    ax.legend(fontsize=10)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])

    # Right: predicted probability distribution by class
    ax2 = axes[1]; ax2.set_facecolor(BG)
    proba_df = pd.DataFrame({"proba": y_proba, "true": y_test.values})
    sns.histplot(data=proba_df[proba_df["true"]==0], x="proba",
                 bins=40, color="#C44E52", alpha=0.65,
                 label="Not Good (0)", ax=ax2, kde=True)
    sns.histplot(data=proba_df[proba_df["true"]==1], x="proba",
                 bins=40, color="#55A868", alpha=0.65,
                 label="Good (1)", ax=ax2, kde=True)
    ax2.axvline(opt_threshold, color="#333", lw=2, linestyle="--",
                label=f"Optimal cut = {opt_threshold:.3f}")
    ax2.axvline(0.5, color="#aaa", lw=1.5, linestyle=":",
                label="Default cut = 0.5")
    ax2.set_xlabel("Predicted Probability of Good_Investment = 1")
    ax2.set_ylabel("Count")
    ax2.set_title("Predicted Probability Distribution by Class")
    ax2.legend(fontsize=9)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "clf_roc_curve.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")
    return opt_threshold


def plot_feature_importance(model, feature_names):
    # XGBoost gives 3 types of importance
    imp_weight = model.get_booster().get_score(importance_type="weight")
    imp_gain   = model.get_booster().get_score(importance_type="gain")
    imp_cover  = model.get_booster().get_score(importance_type="cover")

    def to_series(imp_dict, names):
        s = pd.Series(imp_dict)
        # Map f0,f1... back to feature names if needed
        if s.index[0].startswith("f"):
            mapping = {f"f{i}": n for i, n in enumerate(names)}
            s.index = [mapping.get(k, k) for k in s.index]
        return s.reindex(names).fillna(0).sort_values(ascending=True)

    s_weight = to_series(imp_weight, feature_names)
    s_gain   = to_series(imp_gain,   feature_names)
    s_cover  = to_series(imp_cover,  feature_names)

    fig, axes = plt.subplots(1, 3, figsize=(20, 8), facecolor=BG)
    fig.suptitle("XGBoost Feature Importance — Three Views",
                 fontsize=14, fontweight="bold")

    specs = [
        (s_weight, "Weight\n(# times feature used in splits)", "#4C72B0"),
        (s_gain,   "Gain\n(avg improvement in loss per split)", "#55A868"),
        (s_cover,  "Cover\n(avg # samples affected per split)", "#DD8452"),
    ]
    for ax, (s, title, color) in zip(axes, specs):
        ax.set_facecolor(BG)
        top = s.nlargest(20).sort_values()
        bars = ax.barh(top.index, top.values, color=color,
                       edgecolor="white", height=0.7, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Importance Score")
        ax.xaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "clf_feature_importance.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_cv_scores(cv_results):
    metrics = list(cv_results.keys())
    means   = [cv_results[m].mean() for m in metrics]
    stds    = [cv_results[m].std()  for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("5-Fold Cross-Validation Results",
                 fontsize=13, fontweight="bold")

    colors = ["#4C72B0","#55A868","#DD8452","#C44E52","#8172B2"]

    # Left: bar chart of mean ± std
    ax = axes[0]; ax.set_facecolor(BG)
    bars = ax.bar(metrics, means, color=colors, edgecolor="white",
                  width=0.5, yerr=stds, capsize=6,
                  error_kw={"elinewidth": 1.8, "ecolor": "#333"})
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + s + 0.005,
                f"{m:.4f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Mean Score ± Std (5 folds)")
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    # Right: fold-by-fold line plot for each metric
    ax2 = axes[1]; ax2.set_facecolor(BG)
    folds = range(1, 6)
    for metric, color in zip(metrics, colors):
        ax2.plot(folds, cv_results[metric], marker="o",
                 lw=2, color=color, label=metric, ms=6)
    ax2.set_xlabel("Fold")
    ax2.set_ylabel("Score")
    ax2.set_title("Score per Fold (stability check)")
    ax2.set_xticks(folds)
    ax2.legend(fontsize=9)
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "clf_cv_scores.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_learning_curve(model_params, X_train, y_train):
    """Show how accuracy improves as training data grows."""
    divider("Generating Learning Curve")
    from sklearn.model_selection import learning_curve

    model = XGBClassifier(**model_params, random_state=SEED,
                          eval_metric="logloss", verbosity=0)

    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        train_sizes=np.linspace(0.1, 1.0, 8),
        cv=3, scoring="f1", n_jobs=-1, verbose=0
    )

    train_mean = train_scores.mean(axis=1)
    train_std  = train_scores.std(axis=1)
    val_mean   = val_scores.mean(axis=1)
    val_std    = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(train_sizes, train_mean, "o-", color="#4C72B0",
            lw=2, label="Training F1", ms=5)
    ax.fill_between(train_sizes,
                    train_mean - train_std,
                    train_mean + train_std, alpha=0.12, color="#4C72B0")
    ax.plot(train_sizes, val_mean, "s-", color="#DD8452",
            lw=2, label="Validation F1", ms=5)
    ax.fill_between(train_sizes,
                    val_mean - val_std,
                    val_mean + val_std, alpha=0.12, color="#DD8452")
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("F1 Score")
    ax.set_title("Learning Curve — Does the model need more data?",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "clf_learning_curve.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


# STEP 9 — SAVE MODEL + METADATA
def save_model(model, best_params, metrics, opt_threshold):
    divider("STEP 9 — Saving Model & Metadata")

    joblib.dump(model, os.path.join(MODEL_DIR, "classifier.pkl"))

    metadata = {
        "model_type"       : "XGBClassifier",
        "features"         : FEATURES,
        "target"           : TARGET,
        "n_features"       : len(FEATURES),
        "best_params"      : best_params,
        "test_metrics"     : metrics,
        "optimal_threshold": opt_threshold,
        "class_labels"     : {0: "Not a Good Investment",
                               1: "Good Investment"},
    }
    joblib.dump(metadata, os.path.join(MODEL_DIR, "clf_metadata.pkl"))

    print(f"  ✓  classifier.pkl   → models/")
    print(f"  ✓  clf_metadata.pkl → models/")
    print(f"\n  Test Accuracy  : {metrics['accuracy']*100:.2f}%")
    print(f"  Test F1        : {metrics['f1']:.4f}")
    print(f"  Test ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"  Opt Threshold  : {opt_threshold:.4f}")


# MAIN
def main():
    total_start = time.time()

    # ── data ────────────────────────────────────────────────────────────
    X, y = load_data()

    (X_train, X_val, X_test,
     X_train_sc, X_val_sc, X_test_sc,
     y_train, y_val, y_test) = split_data(X, y)

    # ── baseline ────────────────────────────────────────────────────────
    baseline_model(X_train, y_train, X_val, y_val)

    # ── cross-validation ────────────────────────────────────────────────
    cv_results = cross_validate(X_train, y_train)

    # ── tuning ──────────────────────────────────────────────────────────
    best_model, best_params = tune_hyperparams(X_train, y_train)

    # ── final training ──────────────────────────────────────────────────
    final_model = train_final(best_params, X_train, y_train, X_val, y_val)

    # ── evaluation ──────────────────────────────────────────────────────
    metrics, y_pred, y_proba = evaluate(final_model, X_test, y_test)

    # ── plots ────────────────────────────────────────────────────────────
    divider("STEP 8 — Generating Plots")
    plot_confusion_matrix(y_test, y_pred)
    opt_threshold = plot_roc_curve(y_test, y_proba, metrics["roc_auc"])
    plot_feature_importance(final_model, FEATURES)
    plot_cv_scores(cv_results)
    plot_learning_curve(best_params, X_train, y_train)

    # ── save ─────────────────────────────────────────────────────────────
    save_model(final_model, best_params, metrics, opt_threshold)

    total = time.time() - total_start
    divider("TRAINING COMPLETE")
    print(f"  Total time : {total/60:.1f} min")
    print(f"  Model      : models/classifier.pkl")
    print(f"  Plots      : outputs/plots/clf_*.png  (5 plots)")
    print(f"\n  Next step  → python src/train_regression.py")
    print("=" * 62)


if __name__ == "__main__":
    main()