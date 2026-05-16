import os, warnings, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection  import (train_test_split, KFold,
                                       RandomizedSearchCV, cross_val_score,
                                       learning_curve)
from sklearn.preprocessing    import StandardScaler
from sklearn.metrics          import (mean_squared_error,
                                       mean_absolute_error, r2_score)
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ── paths ────────────────────────────────────────────────────────────────────
DATA_PATH = "data/engineered_housing.csv"
MODEL_DIR = "models"
PLOT_DIR  = "outputs/plots"
SEED      = 42

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
BG  = "#F8F9FA"
C   = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]

# ── feature list (same 24 as classifier) ────────────────────────────────────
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
TARGET = "Future_Price_5yr"


def divider(title=""):
    print(f"\n{'='*62}")
    if title:
        print(f"  {title}")
        print(f"{'='*62}")


def regression_metrics(y_true, y_pred, label=""):
    """Compute and return all regression metrics as a dict."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    medae = np.median(np.abs(y_true - y_pred))          # median abs error
    evs   = 1 - np.var(y_true - y_pred) / np.var(y_true) # explained var

    if label:
        print(f"\n  {'Metric':<26}  {'Score':>12}")
        print(f"  {'-'*40}")
        print(f"  {'RMSE (Lakhs)':<26}  ₹{rmse:>10.2f}L")
        print(f"  {'MAE  (Lakhs)':<26}  ₹{mae:>10.2f}L")
        print(f"  {'Median Abs Error':<26}  ₹{medae:>10.2f}L")
        print(f"  {'MAPE':<26}  {mape:>10.4f}%")
        print(f"  {'R² Score':<26}  {r2:>12.6f}")
        print(f"  {'Explained Variance':<26}  {evs:>12.6f}")

    return dict(rmse=rmse, mae=mae, mape=mape,
                r2=r2, medae=medae, evs=evs)


# STEP 1 — LOAD DATA
def load_data():
    divider("STEP 1 — Load Data")
    df = pd.read_csv(DATA_PATH)
    print(f"  Rows         : {len(df):,}")
    print(f"  Features     : {len(FEATURES)}")
    print(f"  Target range : ₹{df[TARGET].min():.1f}L"
          f" – ₹{df[TARGET].max():.1f}L")
    print(f"  Target mean  : ₹{df[TARGET].mean():.1f}L")
    print(f"  Target std   : ₹{df[TARGET].std():.1f}L")
    print(f"  Skewness     : {df[TARGET].skew():.4f}")

    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    return X, y


# STEP 2 — DATA SPLIT
def split_data(X, y):
    divider("STEP 2 — Train / Val / Test Split  (60 / 20 / 20)")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=SEED)

    print(f"  Train : {len(X_train):>7,} rows  "
          f"| mean ₹{y_train.mean():.1f}L")
    print(f"  Val   : {len(X_val):>7,} rows  "
          f"| mean ₹{y_val.mean():.1f}L")
    print(f"  Test  : {len(X_test):>7,} rows  "
          f"| mean ₹{y_test.mean():.1f}L")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc   = scaler.transform(X_val)
    X_test_sc  = scaler.transform(X_test)

    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler_reg.pkl"))
    print(f"\n  Scaler saved → models/scaler_reg.pkl")

    return (X_train, X_val, X_test,
            X_train_sc, X_val_sc, X_test_sc,
            y_train, y_val, y_test)


# STEP 3 — BASELINE MODEL
def baseline_model(X_train, y_train, X_val, y_val):
    divider("STEP 3 — Baseline XGBoost  (default params)")

    base = XGBRegressor(
        n_estimators  = 100,
        max_depth     = 6,
        learning_rate = 0.1,
        random_state  = SEED,
        verbosity     = 0,
    )
    t0 = time.time()
    base.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = base.predict(X_val)
    m = regression_metrics(y_val, y_pred, label="Baseline Val")
    print(f"\n  Train time   : {elapsed:.1f}s")
    return base


# STEP 4 — 5-FOLD CROSS-VALIDATION
def cross_validate(X_train, y_train):
    divider("STEP 4 — 5-Fold Cross-Validation")

    cv_model = XGBRegressor(
        n_estimators  = 100,
        max_depth     = 6,
        learning_rate = 0.1,
        random_state  = SEED,
        verbosity     = 0,
    )
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    results = {}
    for metric, sk_metric in [
        ("R²",   "r2"),
        ("RMSE", "neg_root_mean_squared_error"),
        ("MAE",  "neg_mean_absolute_error"),
    ]:
        scores = cross_val_score(
            cv_model, X_train, y_train,
            cv=kf, scoring=sk_metric, n_jobs=-1)

        # neg_ metrics → make positive
        if sk_metric.startswith("neg_"):
            scores = -scores

        results[metric] = scores
        fold_str = [round(s, 3) for s in scores]
        sign = "₹" if metric != "R²" else ""
        unit = "L" if metric != "R²" else ""
        print(f"  {metric:<6}  mean={sign}{scores.mean():.3f}{unit}  "
              f"±{scores.std():.3f}  |  folds: {fold_str}")

    return results


# STEP 5 — HYPERPARAMETER TUNING
def tune_hyperparams(X_train, y_train):
    divider("STEP 5 — Hyperparameter Tuning  (RandomizedSearchCV, 20 iters)")

    param_dist = {
        "n_estimators"      : [100, 200, 300, 400, 500],
        "max_depth"         : [3, 4, 5, 6, 7, 8],
        "learning_rate"     : [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2],
        "subsample"         : [0.6, 0.7, 0.8, 0.9, 1.0],
        "colsample_bytree"  : [0.6, 0.7, 0.8, 0.9, 1.0],
        "min_child_weight"  : [1, 3, 5, 7],
        "gamma"             : [0, 0.1, 0.2, 0.3, 0.5],
        "reg_alpha"         : [0, 0.01, 0.1, 0.5, 1.0],
        "reg_lambda"        : [0.5, 1.0, 1.5, 2.0],
    }

    base_xgb = XGBRegressor(random_state=SEED, verbosity=0)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    search = RandomizedSearchCV(
        estimator           = base_xgb,
        param_distributions = param_dist,
        n_iter              = 20,
        scoring             = "neg_root_mean_squared_error",
        cv                  = kf,
        random_state        = SEED,
        n_jobs              = -1,
        verbose             = 1,
        refit               = True,
    )

    t0 = time.time()
    search.fit(X_train, y_train)
    elapsed = time.time() - t0

    print(f"\n  Search time      : {elapsed:.1f}s")
    print(f"  Best CV RMSE     : ₹{-search.best_score_:.4f}L")
    print(f"  Best params:")
    for k, v in search.best_params_.items():
        print(f"    {k:<25} : {v}")

    return search.best_estimator_, search.best_params_


# STEP 6 — FINAL MODEL TRAINING
def train_final(best_params, X_train, y_train, X_val, y_val):
    divider("STEP 6 — Final Model  (train + val combined)")

    X_full = pd.concat([X_train, X_val], ignore_index=True)
    y_full = pd.concat([y_train, y_val], ignore_index=True)

    final = XGBRegressor(
        **best_params,
        random_state = SEED,
        verbosity    = 0,
    )
    t0 = time.time()
    final.fit(X_full, y_full)
    elapsed = time.time() - t0

    print(f"  Train time  : {elapsed:.1f}s")
    print(f"  Rows used   : {len(X_full):,}")
    return final


# STEP 7 — FULL EVALUATION ON TEST SET
def evaluate(model, X_test, y_test):
    divider("STEP 7 — Evaluation on Test Set")

    y_pred = model.predict(X_test)
    metrics = regression_metrics(y_test, y_pred, label="Test Set")

    # Per-price-band breakdown — how accurate is the model at different ranges?
    print(f"\n  {'Price Band':<22}  {'Count':>7}  "
          f"{'RMSE (L)':>10}  {'MAE (L)':>9}  {'R²':>8}")
    print(f"  {'-'*60}")
    bands = [(0,150,"Budget (<₹150L)"),
             (150,300,"Mid (₹150–300L)"),
             (300,500,"Premium (₹300–500L)"),
             (500,9999,"Luxury (>₹500L)")]
    y_test_arr = np.array(y_test)
    for lo, hi, label in bands:
        mask = (y_test_arr >= lo) & (y_test_arr < hi)
        if mask.sum() == 0:
            continue
        yt_b, yp_b = y_test_arr[mask], y_pred[mask]
        rmse_b = np.sqrt(mean_squared_error(yt_b, yp_b))
        mae_b  = mean_absolute_error(yt_b, yp_b)
        r2_b   = r2_score(yt_b, yp_b)
        print(f"  {label:<22}  {mask.sum():>7,}  "
              f"{rmse_b:>10.2f}  {mae_b:>9.2f}  {r2_b:>8.4f}")

    return metrics, y_pred


# STEP 8 — PLOTS
def plot_actual_vs_predicted(y_test, y_pred):
    """The single most important regression plot."""
    residuals = np.array(y_test) - y_pred
    r2 = r2_score(y_test, y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor=BG)
    fig.suptitle("Actual vs Predicted — Future Price (5yr)",
                 fontsize=13, fontweight="bold")

    # Left: scatter + identity line
    ax = axes[0]; ax.set_facecolor(BG)
    ax.scatter(y_test, y_pred, alpha=0.25, s=6,
               color=C[0], rasterized=True)
    lims = [min(y_test.min(), y_pred.min()),
            max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", lw=2, label="Perfect prediction")
    ax.set_xlabel("Actual Future Price (₹ Lakhs)")
    ax.set_ylabel("Predicted Future Price (₹ Lakhs)")
    ax.set_title(f"Actual vs Predicted  (R² = {r2:.6f})")
    ax.legend(fontsize=10)

    # Right: scatter coloured by absolute error magnitude
    ax2 = axes[1]; ax2.set_facecolor(BG)
    abs_err = np.abs(residuals)
    sc = ax2.scatter(y_test, y_pred, c=abs_err, cmap="RdYlGn_r",
                     alpha=0.35, s=6, rasterized=True,
                     vmin=0, vmax=np.percentile(abs_err, 95))
    ax2.plot(lims, lims, "k--", lw=1.5, alpha=0.6, label="Perfect")
    cb = plt.colorbar(sc, ax=ax2)
    cb.set_label("Absolute Error (₹ Lakhs)", fontsize=9)
    ax2.set_xlabel("Actual Future Price (₹ Lakhs)")
    ax2.set_ylabel("Predicted Future Price (₹ Lakhs)")
    ax2.set_title("Prediction Error Magnitude (Green=Low, Red=High)")
    ax2.legend(fontsize=10)

    fig.text(0.5, -0.03,
             f"R²={r2:.6f} | Perfect=1.0 | "
             f"Points near the red line = accurate predictions",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "reg_actual_vs_predicted.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_residuals(y_test, y_pred):
    """4-panel residual deep dive."""
    residuals   = np.array(y_test) - y_pred
    pct_errors  = (residuals / np.array(y_test)) * 100

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor=BG)
    fig.suptitle("Residual Analysis", fontsize=13, fontweight="bold")

    # Top-left: residuals vs predicted (check for patterns)
    ax = axes[0][0]; ax.set_facecolor(BG)
    ax.scatter(y_pred, residuals, alpha=0.2, s=5,
               color=C[0], rasterized=True)
    ax.axhline(0, color="#E63946", lw=2, linestyle="--")
    ax.axhline( residuals.std(), color="#aaa", lw=1, linestyle=":")
    ax.axhline(-residuals.std(), color="#aaa", lw=1, linestyle=":")
    ax.set_xlabel("Predicted Future Price (₹ Lakhs)")
    ax.set_ylabel("Residual (Actual − Predicted)")
    ax.set_title("Residuals vs Predicted\n(should be random around 0)")

    # Top-right: residual histogram + KDE
    ax2 = axes[0][1]; ax2.set_facecolor(BG)
    sns.histplot(residuals, bins=60, kde=True, color=C[1],
                 ax=ax2, alpha=0.75, edgecolor="white")
    ax2.axvline(0, color="#E63946", lw=2, linestyle="--", label="Zero")
    ax2.axvline(residuals.mean(), color=C[2], lw=2, linestyle="-",
                label=f"Mean = {residuals.mean():.2f}L")
    ax2.set_xlabel("Residual (₹ Lakhs)")
    ax2.set_ylabel("Count")
    ax2.set_title("Residual Distribution\n(should be approx. Normal)")
    ax2.legend(fontsize=9)

    # Bottom-left: percentage error distribution
    ax3 = axes[1][0]; ax3.set_facecolor(BG)
    pct_clipped = np.clip(pct_errors, -30, 30)
    sns.histplot(pct_clipped, bins=60, kde=True, color=C[3],
                 ax=ax3, alpha=0.75, edgecolor="white")
    ax3.axvline(0, color="#333", lw=1.5, linestyle="--")
    ax3.axvline( 5, color=C[2], lw=1.5, linestyle=":", label="+5% band")
    ax3.axvline(-5, color=C[2], lw=1.5, linestyle=":")
    pct_within_5  = (np.abs(pct_errors) <= 5).mean()  * 100
    pct_within_10 = (np.abs(pct_errors) <= 10).mean() * 100
    ax3.set_xlabel("Percentage Error  % (clipped ±30)")
    ax3.set_ylabel("Count")
    ax3.set_title(f"Percentage Error Distribution\n"
                  f"Within ±5%: {pct_within_5:.1f}%  |  "
                  f"Within ±10%: {pct_within_10:.1f}%")
    ax3.legend(fontsize=9)

    # Bottom-right: error by price band (box)
    ax4 = axes[1][1]; ax4.set_facecolor(BG)
    err_df = pd.DataFrame({
        "actual":    np.array(y_test),
        "residual":  residuals,
        "pct_error": pct_errors
    })
    err_df["band"] = pd.cut(
        err_df["actual"],
        bins=[0, 150, 300, 500, 9999],
        labels=["<₹150L", "₹150–300L", "₹300–500L", ">₹500L"]
    )
    band_order = ["<₹150L","₹150–300L","₹300–500L",">₹500L"]
    sns.boxplot(data=err_df, x="band", y="residual",
                order=band_order,
                palette=[C[2],C[0],C[1],C[3]], ax=ax4,
                flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax4.axhline(0, color="#E63946", lw=1.5, linestyle="--")
    ax4.set_xlabel("Price Band")
    ax4.set_ylabel("Residual (₹ Lakhs)")
    ax4.set_title("Residuals by Price Band\n(is the model biased in any segment?)")

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "reg_residuals.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_feature_importance(model, feature_names):
    imp_weight = model.get_booster().get_score(importance_type="weight")
    imp_gain   = model.get_booster().get_score(importance_type="gain")
    imp_cover  = model.get_booster().get_score(importance_type="cover")

    def to_series(d, names):
        s = pd.Series(d)
        if s.index[0].startswith("f"):
            mapping = {f"f{i}": n for i, n in enumerate(names)}
            s.index = [mapping.get(k, k) for k in s.index]
        return s.reindex(names).fillna(0).sort_values(ascending=True)

    fig, axes = plt.subplots(1, 3, figsize=(20, 8), facecolor=BG)
    fig.suptitle("XGBoost Feature Importance — Regression Model",
                 fontsize=14, fontweight="bold")

    specs = [
        (to_series(imp_weight, feature_names),
         "Weight  (splits used)", C[0]),
        (to_series(imp_gain,   feature_names),
         "Gain  (avg loss improvement)", C[2]),
        (to_series(imp_cover,  feature_names),
         "Cover  (samples per split)", C[1]),
    ]
    for ax, (s, title, color) in zip(axes, specs):
        ax.set_facecolor(BG)
        top = s.nlargest(20).sort_values()
        ax.barh(top.index, top.values, color=color,
                edgecolor="white", height=0.7, alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Importance Score")
        ax.xaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "reg_feature_importance.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_error_distribution(y_test, y_pred):
    """Shows the spread of prediction errors in ₹ Lakhs."""
    abs_err = np.abs(np.array(y_test) - y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Prediction Error Distribution",
                 fontsize=13, fontweight="bold")

    # Left: cumulative error curve
    ax = axes[0]; ax.set_facecolor(BG)
    sorted_err = np.sort(abs_err)
    cumulative  = np.arange(1, len(sorted_err)+1) / len(sorted_err) * 100
    ax.plot(sorted_err, cumulative, color=C[0], lw=2.5)
    for pct, color, ls in [(50,"#2A9D8F","--"),(80,C[1],"-."),(95,C[3],":")]:
        val = np.percentile(abs_err, pct)
        ax.axvline(val, color=color, lw=1.8, linestyle=ls,
                   label=f"P{pct} = ₹{val:.1f}L")
        ax.axhline(pct, color=color, lw=1, linestyle=ls, alpha=0.5)
    ax.set_xlabel("Absolute Error (₹ Lakhs)")
    ax.set_ylabel("Cumulative % of Predictions")
    ax.set_title("Cumulative Error Curve\n(steeper = more accurate)")
    ax.legend(fontsize=9)
    ax.xaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    # Right: error bracket bar chart
    ax2 = axes[1]; ax2.set_facecolor(BG)
    brackets = [5, 10, 20, 30, 50, 100]
    within   = [(abs_err <= b).mean() * 100 for b in brackets]
    labels   = [f"±₹{b}L" for b in brackets]
    bars = ax2.bar(labels, within,
                   color=sns.color_palette("RdYlGn", len(brackets)),
                   edgecolor="white", width=0.55)
    ax2.axhline(95, color="#333", lw=1.5, linestyle="--",
                label="95% target line")
    for bar, val in zip(bars, within):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"{val:.1f}%", ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 110)
    ax2.set_xlabel("Error Tolerance")
    ax2.set_ylabel("% of Predictions within Tolerance")
    ax2.set_title("Prediction Accuracy by Error Bracket")
    ax2.legend(fontsize=9)
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "reg_error_distribution.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_cv_scores(cv_results):
    metrics = list(cv_results.keys())
    means   = [cv_results[m].mean() for m in metrics]
    stds    = [cv_results[m].std()  for m in metrics]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor=BG)
    fig.suptitle("5-Fold Cross-Validation Results — Regressor",
                 fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    bars = ax.bar(metrics, means, color=C[:len(metrics)],
                  edgecolor="white", width=0.45,
                  yerr=stds, capsize=6,
                  error_kw={"elinewidth":1.8,"ecolor":"#333"})
    for bar, m_val, s_val in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + s_val + max(means)*0.01,
                f"{m_val:.3f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_title("Mean ± Std (5 folds)")
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    folds = range(1, 6)
    for metric, color in zip(metrics, C):
        ax2.plot(folds, cv_results[metric], marker="o",
                 lw=2, color=color, label=metric, ms=6)
    ax2.set_xlabel("Fold")
    ax2.set_ylabel("Score")
    ax2.set_title("Score per Fold  (stability check)")
    ax2.set_xticks(folds)
    ax2.legend(fontsize=9)
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "reg_cv_scores.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


def plot_learning_curve(best_params, X_train, y_train):
    divider("Generating Learning Curve")

    model = XGBRegressor(**best_params, random_state=SEED, verbosity=0)
    kf    = KFold(n_splits=3, shuffle=True, random_state=SEED)

    train_sizes, train_scores, val_scores = learning_curve(
        model, X_train, y_train,
        train_sizes = np.linspace(0.1, 1.0, 8),
        cv          = kf,
        scoring     = "r2",
        n_jobs      = -1,
    )
    tr_mean  = train_scores.mean(axis=1)
    tr_std   = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std  = val_scores.std(axis=1)

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG)
    ax.set_facecolor(BG)
    ax.plot(train_sizes, tr_mean, "o-", color=C[0],
            lw=2, label="Training R²", ms=5)
    ax.fill_between(train_sizes, tr_mean-tr_std, tr_mean+tr_std,
                    alpha=0.12, color=C[0])
    ax.plot(train_sizes, val_mean, "s-", color=C[1],
            lw=2, label="Validation R²", ms=5)
    ax.fill_between(train_sizes, val_mean-val_std, val_mean+val_std,
                    alpha=0.12, color=C[1])
    ax.set_xlabel("Training Set Size")
    ax.set_ylabel("R² Score")
    ax.set_title("Learning Curve — Does the model benefit from more data?",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    plt.tight_layout()
    p = os.path.join(PLOT_DIR, "reg_learning_curve.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")


# STEP 9 — SAVE MODEL + METADATA
def save_model(model, best_params, metrics):
    divider("STEP 9 — Saving Model & Metadata")

    joblib.dump(model, os.path.join(MODEL_DIR, "regressor.pkl"))

    metadata = {
        "model_type"    : "XGBRegressor",
        "features"      : FEATURES,
        "target"        : TARGET,
        "n_features"    : len(FEATURES),
        "best_params"   : best_params,
        "test_metrics"  : metrics,
        "target_info"   : {
            "unit"         : "Lakhs (₹)",
            "horizon"      : "5 years",
            "description"  : "Projected future property price",
        },
    }
    joblib.dump(metadata, os.path.join(MODEL_DIR, "reg_metadata.pkl"))

    print(f"  ✓  regressor.pkl    → models/")
    print(f"  ✓  reg_metadata.pkl → models/")
    print(f"\n  Test RMSE  : ₹{metrics['rmse']:.2f}L")
    print(f"  Test MAE   : ₹{metrics['mae']:.2f}L")
    print(f"  Test MAPE  : {metrics['mape']:.4f}%")
    print(f"  Test R²    : {metrics['r2']:.6f}")


# MAIN
def main():
    total_start = time.time()

    X, y = load_data()

    (X_train, X_val, X_test,
     X_train_sc, X_val_sc, X_test_sc,
     y_train, y_val, y_test) = split_data(X, y)

    baseline_model(X_train, y_train, X_val, y_val)

    cv_results = cross_validate(X_train, y_train)

    best_model, best_params = tune_hyperparams(X_train, y_train)

    final_model = train_final(best_params, X_train, y_train, X_val, y_val)

    metrics, y_pred = evaluate(final_model, X_test, y_test)

    divider("STEP 8 — Generating Plots")
    plot_actual_vs_predicted(y_test, y_pred)
    plot_residuals(y_test, y_pred)
    plot_feature_importance(final_model, FEATURES)
    plot_error_distribution(y_test, y_pred)
    plot_cv_scores(cv_results)
    plot_learning_curve(best_params, X_train, y_train)

    save_model(final_model, best_params, metrics)

    total = time.time() - total_start
    divider("TRAINING COMPLETE")
    print(f"  Total time  : {total/60:.1f} min")
    print(f"  Model       : models/regressor.pkl")
    print(f"  Plots       : outputs/plots/reg_*.png  (6 plots)")
    print(f"\n  Next step   → python src/train_classification.py")
    print(f"                then → python app/streamlit_app.py")
    print("=" * 62)


if __name__ == "__main__":
    main()