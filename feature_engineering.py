import os
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# ── paths ───────────────────────────────────────────────────────────────────
CLEAN_CSV    = "data/cleaned_housing.csv"     # output of preprocessing.py
RAW_CSV      = "data/india_housing_prices.csv" # fallback if cleaned not found
OUTPUT_CSV   = "data/engineered_housing.csv"
FEATURE_PATH = "models/feature_list.pkl"
PLOT_DIR     = "outputs/eda_plots"

os.makedirs("models",       exist_ok=True)
os.makedirs(PLOT_DIR,       exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
BG = "#F8F9FA"


# STEP 1 — LOAD DATA
def load_data() -> pd.DataFrame:
    path = CLEAN_CSV if os.path.exists(CLEAN_CSV) else RAW_CSV
    print(f"\n{'='*60}")
    print(f"  Loading  :  {path}")
    df = pd.read_csv(path)
    print(f"  Shape    :  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
    print(f"{'='*60}")
    return df


# STEP 2 — ENGINEER NEW INPUT FEATURES
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── STEP 2: Engineering new input features ────────────")

    # ── F1: Price_per_SqFt ──────────────────────────────────────────────
    # Recalculate cleanly in case it was encoded/altered in preprocessing
    if "Price_per_SqFt" not in df.columns or df["Price_per_SqFt"].max() < 1:
        df["Price_per_SqFt"] = df["Price_in_Lakhs"] / df["Size_in_SqFt"].replace(0, np.nan)
        df["Price_per_SqFt"] = df["Price_per_SqFt"].fillna(df["Price_per_SqFt"].median())
    print("  ✓  F1  Price_per_SqFt        — price density per sqft")

    # ── F2: Age_of_Property ─────────────────────────────────────────────
    if "Age_of_Property" not in df.columns:
        df["Age_of_Property"] = 2025 - df["Year_Built"]
    df["Age_of_Property"] = df["Age_of_Property"].clip(lower=0)
    print("  ✓  F2  Age_of_Property       — 2025 minus Year_Built")

    # ── F3: Floor_Ratio ─────────────────────────────────────────────────
    # How high the unit is relative to total building height (0=ground, 1=top)
    df["Floor_Ratio"] = (
        df["Floor_No"] / df["Total_Floors"].replace(0, 1)
    ).clip(0, 1)
    print("  ✓  F3  Floor_Ratio           — Floor_No / Total_Floors")

    # ── F4: Amenities_Count ─────────────────────────────────────────────
    # Only create if raw Amenities column still exists (raw CSV path)
    if "Amenities" in df.columns:
        df["Amenities_Count"] = (
            df["Amenities"].fillna("")
              .apply(lambda x: len([a.strip() for a in x.split(",") if a.strip()]))
        )
    elif "Amenities_Count" not in df.columns:
        df["Amenities_Count"] = 0
    print("  ✓  F4  Amenities_Count       — number of listed amenities")

    # ── F5: School_Density_Score ─────────────────────────────────────────
    # Nearby schools weighted by how new the property is
    df["School_Density_Score"] = (
        df["Nearby_Schools"] / (df["Age_of_Property"] + 1)
    ).round(4)
    print("  ✓  F5  School_Density_Score  — Schools / (Age + 1)")

    # ── F6: Hospital_Score ───────────────────────────────────────────────
    # Hospitals per 1,000 sqft — accessibility relative to size
    df["Hospital_Score"] = (
        df["Nearby_Hospitals"] / (df["Size_in_SqFt"] / 1000)
    ).round(4)
    print("  ✓  F6  Hospital_Score        — Hospitals per 1000 sqft")

    # ── F7: Infrastructure_Score ─────────────────────────────────────────
    # Combined liveability score (schools + hospitals + amenities)
    df["Infrastructure_Score"] = (
        df["Nearby_Schools"]   * 0.4 +
        df["Nearby_Hospitals"] * 0.4 +
        df["Amenities_Count"]  * 0.2
    ).round(4)
    print("  ✓  F7  Infrastructure_Score  — weighted schools+hospitals+amenities")

    # ── F8: Size_per_BHK ─────────────────────────────────────────────────
    # Average room size — higher = more spacious per bedroom
    df["Size_per_BHK"] = (
        df["Size_in_SqFt"] / df["BHK"].replace(0, 1)
    ).round(2)
    print("  ✓  F8  Size_per_BHK          — Size_in_SqFt / BHK")

    return df


# STEP 3 — TARGET VARIABLE 1: Good_Investment (Classification)
def create_classification_target(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── STEP 3: Creating Target 1 — Good_Investment ───────")
    print("   Rule: property scores ≥ 3 out of 5 conditions")

    # Condition 1 — Price below city median (affordable relative to location)
    city_median_price = df.groupby("City")["Price_per_SqFt"].transform("median")
    c1 = (df["Price_per_SqFt"] <= city_median_price).astype(int)

    # Condition 2 — Decent size (3+ BHK preferred)
    c2 = (df["BHK"] >= 3).astype(int)

    # Condition 3 — Good school accessibility (3+ nearby)
    c3 = (df["Nearby_Schools"] >= 3).astype(int)

    # Condition 4 — Healthcare nearby (2+ hospitals)
    c4 = (df["Nearby_Hospitals"] >= 2).astype(int)

    # Condition 5 — Relatively new property (≤ 10 years old)
    c5 = (df["Age_of_Property"] <= 10).astype(int)

    # Score = sum of conditions met
    df["Investment_Score"] = c1 + c2 + c3 + c4 + c5

    # Label: Good Investment if 3 or more conditions met
    df["Good_Investment"] = (df["Investment_Score"] >= 3).astype(int)

    # ── report ──────────────────────────────────────────────────────────
    counts = df["Good_Investment"].value_counts()
    ratio  = df["Good_Investment"].mean()
    print(f"\n   Good  (1) : {counts.get(1,0):>8,}  ({ratio*100:.1f}%)")
    print(f"   Poor  (0) : {counts.get(0,0):>8,}  ({(1-ratio)*100:.1f}%)")

    if ratio > 0.7:
        print("   ⚠  Slightly imbalanced — use class_weight='balanced' in classifier")
    elif ratio < 0.3:
        print("   ⚠  Heavily imbalanced — consider SMOTE or class_weight='balanced'")
    else:
        print("   ✓  Class balance is good — no special handling needed")

    # Score distribution
    print("\n   Investment_Score distribution:")
    print(df["Investment_Score"].value_counts().sort_index().to_string())

    return df


# STEP 4 — TARGET VARIABLE 2: Future_Price_5yr (Regression)
def create_regression_target(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── STEP 4: Creating Target 2 — Future_Price_5yr ──────")
    print("   Formula: Price × (1 + city_growth_rate)^5")

    # City-specific annual growth rates (based on real Indian market trends)
    growth_map = {
        # Tier-1 metros — highest growth
        "Mumbai":        0.11,
        "Bangalore":     0.12,
        "Hyderabad":     0.11,
        "New Delhi":     0.10,
        "Pune":          0.10,
        "Chennai":       0.09,
        # Tier-1 extended
        "Gurgaon":       0.10,
        "Noida":         0.09,
        "Ahmedabad":     0.09,
        "Kolkata":       0.08,
        # Tier-2 cities — moderate growth
        "Kochi":         0.09,
        "Surat":         0.09,
        "Indore":        0.08,
        "Jaipur":        0.08,
        "Lucknow":       0.08,
        "Bhopal":        0.08,
        "Nagpur":        0.07,
        "Coimbatore":    0.08,
        "Vishakhapatnam":0.08,
        "Vijayawada":    0.08,
        "Faridabad":     0.08,
        "Mysore":        0.08,
        "Mangalore":     0.07,
        "Amritsar":      0.07,
        "Ludhiana":      0.07,
        "Dehradun":      0.08,
        "Haridwar":      0.07,
        "Jodhpur":       0.07,
        "Bhubaneswar":   0.08,
        "Cuttack":       0.07,
        "Warangal":      0.07,
        "Guwahati":      0.08,
        "Silchar":       0.06,
        "Patna":         0.07,
        "Gaya":          0.06,
        "Ranchi":        0.07,
        "Jamshedpur":    0.07,
        "Raipur":        0.07,
        "Bilaspur":      0.06,
        "Durgapur":      0.07,
        "Dwarka":        0.09,
    }

    df["Annual_Growth_Rate"] = df["City"].map(growth_map).fillna(0.075)
    df["Future_Price_5yr"]   = (
        df["Price_in_Lakhs"] * (1 + df["Annual_Growth_Rate"]) ** 5
    ).round(2)
    df["Expected_Gain_Lakhs"] = (
        df["Future_Price_5yr"] - df["Price_in_Lakhs"]
    ).round(2)
    df["Expected_Gain_Pct"]   = (
        df["Expected_Gain_Lakhs"] / df["Price_in_Lakhs"] * 100
    ).round(2)

    print(f"\n   Future Price stats (5 yr projection):")
    print(f"   Min  : ₹{df['Future_Price_5yr'].min():.1f}L")
    print(f"   Mean : ₹{df['Future_Price_5yr'].mean():.1f}L")
    print(f"   Max  : ₹{df['Future_Price_5yr'].max():.1f}L")
    print(f"   Avg gain : ₹{df['Expected_Gain_Lakhs'].mean():.1f}L  "
          f"(+{df['Expected_Gain_Pct'].mean():.1f}%)")

    return df


# STEP 5 — FINAL FEATURE SELECTION & VALIDATION
CLASSIFICATION_FEATURES = [
    # Original
    "BHK", "Size_in_SqFt", "Floor_No", "Total_Floors",
    "Nearby_Schools", "Nearby_Hospitals",
    # Encoded (if from cleaned CSV) or raw strings (if from raw CSV)
    "Property_Type", "Furnished_Status",
    "Public_Transport_Accessibility", "Parking_Space",
    "Security", "Facing", "Owner_Type", "Availability_Status",
    "City", "State",
    # Engineered
    "Price_per_SqFt", "Age_of_Property", "Floor_Ratio",
    "Amenities_Count", "School_Density_Score",
    "Hospital_Score", "Infrastructure_Score", "Size_per_BHK",
]

REGRESSION_FEATURES = CLASSIFICATION_FEATURES  # same inputs, different target

TARGETS = {
    "classification": "Good_Investment",
    "regression":     "Future_Price_5yr",
}


def validate_and_select(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── STEP 5: Feature validation ────────────────────────")

    # Keep only columns that actually exist in the dataframe
    available_clf = [f for f in CLASSIFICATION_FEATURES if f in df.columns]
    missing       = [f for f in CLASSIFICATION_FEATURES if f not in df.columns]

    if missing:
        print(f"  ⚠  Missing features (will be skipped): {missing}")
    print(f"  ✓  {len(available_clf)} features confirmed present")

    # Check for any remaining nulls in key columns
    null_counts = df[available_clf + list(TARGETS.values())].isnull().sum()
    if null_counts.any():
        print("  ⚠  Nulls found — filling with median/mode:")
        for col in null_counts[null_counts > 0].index:
            if df[col].dtype in [np.float64, np.int64]:
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])
            print(f"       {col} — filled")
    else:
        print("  ✓  No nulls in feature set")

    # Clip infinite values from engineered features
    for col in ["School_Density_Score", "Hospital_Score",
                "Infrastructure_Score", "Floor_Ratio"]:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], 0)

    return df, available_clf


# STEP 6 — SAVE OUTPUTS + VISUALISE TARGETS
def save_and_visualise(df: pd.DataFrame, feature_list: list) -> None:
    print("\n── STEP 6: Saving outputs ────────────────────────────")

    # Save engineered CSV
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"  ✓  Engineered CSV  →  {OUTPUT_CSV}")
    print(f"     Shape: {df.shape[0]:,} rows  ×  {df.shape[1]} columns")

    # Save feature list for use in Streamlit
    feature_meta = {
        "classification_features": feature_list,
        "regression_features":     feature_list,
        "classification_target":   "Good_Investment",
        "regression_target":       "Future_Price_5yr",
        "engineered_features": [
            "Price_per_SqFt", "Age_of_Property", "Floor_Ratio",
            "Amenities_Count", "School_Density_Score",
            "Hospital_Score", "Infrastructure_Score", "Size_per_BHK",
        ],
    }
    joblib.dump(feature_meta, FEATURE_PATH)
    print(f"  ✓  Feature metadata →  {FEATURE_PATH}")

    # ── Plot 1: Target class balance ─────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=BG)
    fig.suptitle("Feature Engineering — Target Variable Summary",
                 fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    counts = df["Good_Investment"].value_counts()
    colors = ["#C44E52", "#55A868"]
    wedges, texts, autotexts = ax.pie(
        counts.values, labels=["Not Good (0)", "Good (1)"],
        autopct="%1.1f%%", colors=colors, startangle=90,
        pctdistance=0.75,
        wedgeprops={"edgecolor": "white", "linewidth": 2, "width": 0.55})
    for t in autotexts: t.set_fontsize(12)
    ax.set_title("Target 1 — Good_Investment\nClass Balance")

    # ── Plot 2: Investment score distribution ─────────────────────────────
    ax2 = axes[1]; ax2.set_facecolor(BG)
    score_counts = df["Investment_Score"].value_counts().sort_index()
    bar_colors = ["#C44E52" if i < 3 else "#55A868" for i in score_counts.index]
    bars = ax2.bar(score_counts.index.astype(str), score_counts.values,
                   color=bar_colors, edgecolor="white", width=0.6)
    for bar, val in zip(bars, score_counts.values):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 300,
                 f"{val:,}", ha="center", fontsize=9)
    ax2.axvline(x=1.5, color="#333", lw=1.5, linestyle="--",
                label="Decision boundary (≥3)")
    ax2.set_xlabel("Investment Score (0–5)")
    ax2.set_ylabel("Number of Properties")
    ax2.set_title("Target 1 — Score Distribution\n(Red=Bad, Green=Good)")
    ax2.legend(fontsize=9)
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    # ── Plot 3: Future price distribution ────────────────────────────────
    ax3 = axes[2]; ax3.set_facecolor(BG)
    sns.histplot(df["Future_Price_5yr"], bins=50, kde=True,
                 color="#4C72B0", ax=ax3, alpha=0.75, edgecolor="white")
    ax3.axvline(df["Future_Price_5yr"].mean(), color="#E63946", lw=2,
                linestyle="--",
                label=f"Mean ₹{df['Future_Price_5yr'].mean():.0f}L")
    ax3.set_xlabel("Future Price in 5 Years (₹ Lakhs)")
    ax3.set_ylabel("Count")
    ax3.set_title("Target 2 — Future_Price_5yr\nDistribution")
    ax3.legend(fontsize=9)

    plt.tight_layout()
    plot_path = os.path.join(PLOT_DIR, "feature_engineering_targets.png")
    fig.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  ✓  Target plot     →  {plot_path}")

    # ── Plot 4: Engineered features correlation with targets ──────────────
    eng_feats = ["Price_per_SqFt", "Age_of_Property", "Floor_Ratio",
                 "Amenities_Count", "School_Density_Score",
                 "Hospital_Score", "Infrastructure_Score", "Size_per_BHK"]
    available_eng = [f for f in eng_feats if f in df.columns]

    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 6), facecolor=BG)
    fig2.suptitle("Engineered Features — Correlation with Targets",
                  fontsize=13, fontweight="bold")

    for ax_i, (target, title) in enumerate(
            [("Good_Investment", "vs Good_Investment (Classification)"),
             ("Future_Price_5yr", "vs Future_Price_5yr (Regression)")]):
        axi = axes2[ax_i]; axi.set_facecolor(BG)
        corrs = df[available_eng + [target]].corr()[target].drop(target).sort_values()
        colors = ["#C44E52" if v < 0 else "#4C72B0" for v in corrs.values]
        bars = axi.barh(corrs.index, corrs.values, color=colors,
                        edgecolor="white", height=0.6)
        axi.axvline(0, color="#333", lw=1)
        for bar, val in zip(bars, corrs.values):
            axi.text(val + (0.005 if val >= 0 else -0.005),
                     bar.get_y() + bar.get_height()/2,
                     f"{val:.3f}", va="center",
                     ha="left" if val >= 0 else "right", fontsize=9)
        axi.set_xlabel("Pearson Correlation")
        axi.set_title(f"Engineered Features\n{title}")
        axi.xaxis.grid(True, alpha=0.4); axi.set_axisbelow(True)

    plt.tight_layout()
    plot_path2 = os.path.join(PLOT_DIR, "engineered_features_correlation.png")
    fig2.savefig(plot_path2, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig2)
    print(f"  ✓  Correlation plot →  {plot_path2}")


# MAIN PIPELINE
def run_pipeline():
    df = load_data()
    df = engineer_features(df)
    df = create_classification_target(df)
    df = create_regression_target(df)
    df, feature_list = validate_and_select(df)
    save_and_visualise(df, feature_list)

    print(f"\n{'='*60}")
    print("  Phase 4 Complete!")
    print(f"{'='*60}")
    print(f"\n  Input features  : {len(feature_list)}")
    print(f"  Engineered new  : 8")
    print(f"  Target 1        : Good_Investment  "
          f"({df['Good_Investment'].mean()*100:.1f}% positive)")
    print(f"  Target 2        : Future_Price_5yr  "
          f"(₹{df['Future_Price_5yr'].mean():.0f}L avg)")
    print(f"\n  Next step → python src/train_classification.py")
    print(f"{'='*60}\n")

    print("\n── All features in engineered_housing.csv ────────────")
    for i, col in enumerate(df.columns, 1):
        tag = ""
        if col in ["Good_Investment", "Future_Price_5yr"]:
            tag = "  ← TARGET"
        elif col in ["Price_per_SqFt", "Age_of_Property", "Floor_Ratio",
                     "Amenities_Count", "School_Density_Score",
                     "Hospital_Score", "Infrastructure_Score", "Size_per_BHK"]:
            tag = "  ← ENGINEERED"
        print(f"  {i:>2}.  {col}{tag}")

    return df


if __name__ == "__main__":
    df = run_pipeline()