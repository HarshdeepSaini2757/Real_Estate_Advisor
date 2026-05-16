import os
import pandas as pd
import numpy as np
import joblib

DATA_PATH    = "data/india_housing_prices.csv"
OUTPUT_CSV   = "data/cleaned_housing.csv"
ENCODER_PATH = "models/label_encoders.pkl"

os.makedirs("data",   exist_ok=True)
os.makedirs("models", exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════
# 1.  LOAD & INSPECT
# ══════════════════════════════════════════════════════════════════════════
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"\n{'='*55}")
    print(f"  Loaded  :  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
    print(f"{'='*55}")
    return df


def inspect(df: pd.DataFrame) -> None:
    print("\n── Null counts ──────────────────────────────")
    nulls = df.isnull().sum()
    print(nulls[nulls > 0].to_string() if nulls.any() else "  No nulls found ✓")

    print("\n── Duplicate rows ───────────────────────────")
    print(f"  {df.duplicated().sum():,} duplicates found")

    print("\n── Numeric summary ──────────────────────────")
    print(df.describe(include=[np.number]).T[
        ["count","mean","min","50%","max"]
    ].to_string())


# 2.  REMOVE DUPLICATES
def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    print(f"\n── Duplicates removed: {removed:,}  (rows left: {len(df):,})")
    return df.reset_index(drop=True)


# 3.  HANDLE MISSING VALUES  (defensive — covers future dirty data)
NUMERIC_COLS = [
    "BHK", "Size_in_SqFt", "Price_in_Lakhs", "Price_per_SqFt",
    "Year_Built", "Floor_No", "Total_Floors", "Age_of_Property",
    "Nearby_Schools", "Nearby_Hospitals"
]

CATEGORICAL_COLS = [
    "State", "City", "Locality", "Property_Type", "Furnished_Status",
    "Public_Transport_Accessibility", "Parking_Space", "Security",
    "Amenities", "Facing", "Owner_Type", "Availability_Status"
]


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Handling missing values ───────────────────")

    # Numeric: fill with city-group median, fallback to overall median
    for col in NUMERIC_COLS:
        if df[col].isnull().any():
            city_median = df.groupby("City")[col].transform("median")
            df[col] = df[col].fillna(city_median)
            # Any remaining nulls (city had no data) → overall median
            df[col] = df[col].fillna(df[col].median())
            print(f"  [numeric]  {col} — filled with city-group median")

    # Categorical: fill with column mode
    for col in CATEGORICAL_COLS:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"  [category] {col} — filled with mode ('{mode_val}')")

    remaining = df.isnull().sum().sum()
    print(f"  Remaining nulls after imputation: {remaining} ✓")
    return df


# 4.  VALIDATE & FIX DATA TYPES
def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Fixing data types ─────────────────────────")

    int_cols = ["BHK", "Size_in_SqFt", "Year_Built",
                "Floor_No", "Total_Floors", "Age_of_Property",
                "Nearby_Schools", "Nearby_Hospitals"]

    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["Price_in_Lakhs"]  = pd.to_numeric(df["Price_in_Lakhs"],  errors="coerce")
    df["Price_per_SqFt"]  = pd.to_numeric(df["Price_per_SqFt"],  errors="coerce")

    # Sanity checks
    df = df[df["Price_in_Lakhs"]  > 0]
    df = df[df["Size_in_SqFt"]    > 0]
    df = df[df["BHK"]             > 0]
    df = df[df["Year_Built"]      > 1900]
    df = df[df["Total_Floors"]    > 0]
    df = df[(df["Floor_No"] >= 0) & (df["Floor_No"] <= df["Total_Floors"])]

    print(f"  Rows after sanity filter: {len(df):,}")
    return df.reset_index(drop=True)


# 5.  ENGINEER AMENITIES COUNT COLUMN
def engineer_amenities(df: pd.DataFrame) -> pd.DataFrame:
    """
    The Amenities column contains comma-separated strings like:
    "Playground, Gym, Garden, Pool, Clubhouse"
    We count how many amenities each property has.
    """
    print("\n── Engineering Amenities_Count ───────────────")
    df["Amenities_Count"] = (
        df["Amenities"]
        .fillna("")
        .apply(lambda x: len([a.strip() for a in x.split(",") if a.strip()]))
    )
    print(f"  Amenities_Count range: {df['Amenities_Count'].min()} – {df['Amenities_Count'].max()}")
    return df


# 6.  OUTLIER TREATMENT  (IQR capping — preserve rows, clip extremes)
OUTLIER_COLS = ["Price_in_Lakhs", "Size_in_SqFt", "Price_per_SqFt"]


def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Capping outliers (IQR method) ─────────────")
    for col in OUTLIER_COLS:
        q1  = df[col].quantile(0.25)
        q3  = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        before_min, before_max = df[col].min(), df[col].max()
        df[col] = df[col].clip(lower=lower, upper=upper)
        print(f"  {col:<22}  {before_min:.1f} → {lower:.1f}  |  {before_max:.1f} → {upper:.1f}")
    return df


# 7.  ENCODE CATEGORICAL COLUMNS

#  Binary columns  →  0 / 1  map
BINARY_MAP = {
    "Security":          {"No": 0, "Yes": 1},
    "Parking_Space":     {"No": 0, "Yes": 1},
    "Availability_Status": {"Under_Construction": 0, "Ready_to_Move": 1},
}

# Ordinal column  →  ordered numeric
ORDINAL_MAP = {
    "Furnished_Status": {"Unfurnished": 0, "Semi-furnished": 1, "Furnished": 2},
    "Public_Transport_Accessibility": {"Low": 0, "Medium": 1, "High": 2},
}

# Nominal columns  →  LabelEncoder  (works best with tree models like XGBoost)
NOMINAL_COLS = [
    "State", "City", "Locality",
    "Property_Type", "Facing", "Owner_Type"
]


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    from sklearn.preprocessing import LabelEncoder
    print("\n── Encoding categorical columns ──────────────")

    # Binary maps
    for col, mapping in BINARY_MAP.items():
        df[col] = df[col].map(mapping)
        print(f"  [binary]   {col}")

    # Ordinal maps
    for col, mapping in ORDINAL_MAP.items():
        df[col] = df[col].map(mapping)
        print(f"  [ordinal]  {col}")

    # Nominal — LabelEncoder, saved for use in Streamlit
    encoders = {}
    for col in NOMINAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"  [label]    {col}  ({len(le.classes_)} classes)")

    # Drop raw Amenities string — we now have Amenities_Count
    df.drop(columns=["Amenities"], inplace=True)

    # Drop ID — not a model feature
    df.drop(columns=["ID"], errors="ignore", inplace=True)

    return df, encoders


# 8.  SAVE OUTPUTS
def save_outputs(df: pd.DataFrame, encoders: dict) -> None:
    df.to_csv(OUTPUT_CSV, index=False)
    joblib.dump(encoders, ENCODER_PATH)
    print(f"\n{'='*55}")
    print(f"  Cleaned CSV  →  {OUTPUT_CSV}")
    print(f"  Encoders     →  {ENCODER_PATH}")
    print(f"  Final shape  :  {df.shape[0]:,} rows  ×  {df.shape[1]} columns")
    print(f"{'='*55}\n")


# MAIN PIPELINE
def run_pipeline() -> pd.DataFrame:
    df = load_data(DATA_PATH)
    inspect(df)
    df = remove_duplicates(df)
    df = handle_missing(df)
    df = fix_dtypes(df)
    df = engineer_amenities(df)
    df = cap_outliers(df)
    df, encoders = encode_categoricals(df)
    save_outputs(df, encoders)

    print("── Final column list ─────────────────────────")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i:>2}.  {col}")

    return df


if __name__ == "__main__":
    df_clean = run_pipeline()