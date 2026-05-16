"""
eda_q1_q5_price_size.py
========================
EDA — Questions 1 to 5: Price & Size Analysis
Saves all 5 plots as PNG files inside  outputs/eda_plots/

Q1 — Distribution of property prices
Q2 — Distribution of property sizes
Q3 — Price per sq ft by property type
Q4 — Relationship between property size and price
Q5 — Outlier detection in price per sq ft and property size

Run:
    python notebooks/eda_q1_q5_price_size.py
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

# ── config ─────────────────────────────────────────────────────────────────
DATA_PATH  = "data/india_housing_prices.csv"
OUTPUT_DIR = "outputs/eda_plots"
SAMPLE_N   = 50_000          # use a sample for scatter — faster rendering
SEED       = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── global style ────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
PALETTE   = ["#4C72B0", "#DD8452", "#55A868"]   # blue, orange, green
BG_COLOR  = "#F8F9FA"
SAVE_DPI  = 150


def save(fig: plt.Figure, name: str) -> None:
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  Saved  →  {path}")


# ── load ────────────────────────────────────────────────────────────────────
print("\nLoading data …")
df = pd.read_csv(DATA_PATH)
print(f"  {len(df):,} rows loaded\n")


# ══════════════════════════════════════════════════════════════════════════
# Q1 — Distribution of Property Prices
# ══════════════════════════════════════════════════════════════════════════
def plot_q1(df: pd.DataFrame) -> None:
    print("Q1 — Distribution of Property Prices")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_COLOR)
    fig.suptitle("Q1 — Distribution of Property Prices (₹ Lakhs)",
                 fontsize=14, fontweight="bold", y=1.01)

    # Left: histogram + KDE
    ax = axes[0]
    ax.set_facecolor(BG_COLOR)
    sns.histplot(df["Price_in_Lakhs"], bins=50, kde=True,
                 color=PALETTE[0], ax=ax, alpha=0.75, edgecolor="white")
    ax.axvline(df["Price_in_Lakhs"].mean(),   color="#E63946", lw=1.8,
               linestyle="--", label=f"Mean  ₹{df['Price_in_Lakhs'].mean():.0f}L")
    ax.axvline(df["Price_in_Lakhs"].median(), color="#2A9D8F", lw=1.8,
               linestyle="-",  label=f"Median ₹{df['Price_in_Lakhs'].median():.0f}L")
    ax.set_xlabel("Price (₹ Lakhs)")
    ax.set_ylabel("Count")
    ax.set_title("Histogram with KDE")
    ax.legend(fontsize=10)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x)}L"))

    # Right: ECDF — shows what % of properties are below a given price
    ax2 = axes[1]
    ax2.set_facecolor(BG_COLOR)
    sns.ecdfplot(df["Price_in_Lakhs"], color=PALETTE[0], lw=2, ax=ax2)
    ax2.axhline(0.5, color="#2A9D8F", lw=1.4, linestyle="--", alpha=0.8,
                label="50th percentile")
    ax2.axhline(0.75, color="#E63946", lw=1.4, linestyle="--", alpha=0.8,
                label="75th percentile")
    ax2.set_xlabel("Price (₹ Lakhs)")
    ax2.set_ylabel("Cumulative proportion")
    ax2.set_title("Cumulative Distribution (ECDF)")
    ax2.legend(fontsize=10)
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"₹{int(x)}L"))

    # Insight annotation
    skew = df["Price_in_Lakhs"].skew()
    fig.text(0.5, -0.04,
             f"Insight: Price distribution is {'right-skewed' if skew > 0 else 'left-skewed'} "
             f"(skewness = {skew:.2f}). Most properties are priced between "
             f"₹{df['Price_in_Lakhs'].quantile(0.25):.0f}L – "
             f"₹{df['Price_in_Lakhs'].quantile(0.75):.0f}L.",
             ha="center", fontsize=10, color="#555555", style="italic")

    plt.tight_layout()
    save(fig, "Q1_price_distribution.png")


# ══════════════════════════════════════════════════════════════════════════
# Q2 — Distribution of Property Sizes
# ══════════════════════════════════════════════════════════════════════════
def plot_q2(df: pd.DataFrame) -> None:
    print("Q2 — Distribution of Property Sizes")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_COLOR)
    fig.suptitle("Q2 — Distribution of Property Sizes (sq ft)",
                 fontsize=14, fontweight="bold", y=1.01)

    # Left: histogram + KDE
    ax = axes[0]
    ax.set_facecolor(BG_COLOR)
    sns.histplot(df["Size_in_SqFt"], bins=50, kde=True,
                 color=PALETTE[1], ax=ax, alpha=0.75, edgecolor="white")
    ax.axvline(df["Size_in_SqFt"].mean(),   color="#E63946", lw=1.8,
               linestyle="--", label=f"Mean  {df['Size_in_SqFt'].mean():.0f} sqft")
    ax.axvline(df["Size_in_SqFt"].median(), color="#2A9D8F", lw=1.8,
               linestyle="-",  label=f"Median {df['Size_in_SqFt'].median():.0f} sqft")
    ax.set_xlabel("Size (sq ft)")
    ax.set_ylabel("Count")
    ax.set_title("Histogram with KDE")
    ax.legend(fontsize=10)

    # Right: BHK-wise size distribution
    ax2 = axes[1]
    ax2.set_facecolor(BG_COLOR)
    bhk_palette = sns.color_palette("Blues_d", n_colors=df["BHK"].nunique())
    sns.boxplot(data=df, x="BHK", y="Size_in_SqFt",
                palette=bhk_palette, ax=ax2,
                order=sorted(df["BHK"].unique()),
                flierprops={"marker": "o", "markersize": 2, "alpha": 0.3})
    ax2.set_xlabel("BHK (bedrooms)")
    ax2.set_ylabel("Size (sq ft)")
    ax2.set_title("Size Distribution by BHK")

    fig.text(0.5, -0.04,
             f"Insight: Properties range from {df['Size_in_SqFt'].min():,} to "
             f"{df['Size_in_SqFt'].max():,} sq ft. "
             f"As expected, higher BHK → larger size.",
             ha="center", fontsize=10, color="#555555", style="italic")

    plt.tight_layout()
    save(fig, "Q2_size_distribution.png")


# ══════════════════════════════════════════════════════════════════════════
# Q3 — Price per Sq Ft by Property Type
# ══════════════════════════════════════════════════════════════════════════
def plot_q3(df: pd.DataFrame) -> None:
    print("Q3 — Price per SqFt by Property Type")

    prop_types = df["Property_Type"].unique()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_COLOR)
    fig.suptitle("Q3 — Price per Sq Ft by Property Type",
                 fontsize=14, fontweight="bold", y=1.01)

    # Left: violin plot — full distribution shape
    ax = axes[0]
    ax.set_facecolor(BG_COLOR)
    sns.violinplot(data=df, x="Property_Type", y="Price_per_SqFt",
                   palette=PALETTE, ax=ax, inner="quartile",
                   order=sorted(prop_types))
    ax.set_xlabel("Property Type")
    ax.set_ylabel("Price per Sq Ft (₹ Lakhs/sqft)")
    ax.set_title("Violin — Full Distribution Shape")

    # Right: bar chart — median + 95 % CI
    ax2 = axes[1]
    ax2.set_facecolor(BG_COLOR)
    summary = (df.groupby("Property_Type")["Price_per_SqFt"]
                 .agg(["median", "mean", "std", "count"])
                 .reset_index()
                 .sort_values("median", ascending=False))
    bars = ax2.bar(summary["Property_Type"], summary["median"],
                   color=PALETTE[:len(summary)], edgecolor="white",
                   width=0.5, zorder=3)
    ax2.set_xlabel("Property Type")
    ax2.set_ylabel("Median Price per Sq Ft")
    ax2.set_title("Median Price per Sq Ft")
    ax2.yaxis.grid(True, zorder=0)
    for bar, val in zip(bars, summary["median"]):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.002,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=10)

    fig.text(0.5, -0.04,
             f"Insight: Compare median price/sqft across Apartment, "
             f"Independent House, and Villa to identify which type offers best value.",
             ha="center", fontsize=10, color="#555555", style="italic")

    plt.tight_layout()
    save(fig, "Q3_price_per_sqft_by_type.png")


# ══════════════════════════════════════════════════════════════════════════
# Q4 — Relationship between Property Size and Price
# ══════════════════════════════════════════════════════════════════════════
def plot_q4(df: pd.DataFrame) -> None:
    print("Q4 — Size vs Price relationship")

    sample = df.sample(n=min(SAMPLE_N, len(df)), random_state=SEED)
    corr   = df["Size_in_SqFt"].corr(df["Price_in_Lakhs"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG_COLOR)
    fig.suptitle("Q4 — Property Size vs Price",
                 fontsize=14, fontweight="bold", y=1.01)

    # Left: scatter coloured by Property_Type
    ax = axes[0]
    ax.set_facecolor(BG_COLOR)
    for i, ptype in enumerate(sorted(sample["Property_Type"].unique())):
        sub = sample[sample["Property_Type"] == ptype]
        ax.scatter(sub["Size_in_SqFt"], sub["Price_in_Lakhs"],
                   alpha=0.25, s=8, color=PALETTE[i], label=ptype)
    ax.set_xlabel("Size (sq ft)")
    ax.set_ylabel("Price (₹ Lakhs)")
    ax.set_title(f"Scatter by Property Type  (r = {corr:.3f})")
    ax.legend(fontsize=9, markerscale=3)

    # Right: BHK-wise regression lines — does size→price slope change with BHK?
    ax2 = axes[1]
    ax2.set_facecolor(BG_COLOR)
    bhk_colors = sns.color_palette("tab10", n_colors=sample["BHK"].nunique())
    for i, bhk in enumerate(sorted(sample["BHK"].unique())):
        sub = sample[sample["BHK"] == bhk]
        ax2.scatter(sub["Size_in_SqFt"], sub["Price_in_Lakhs"],
                    alpha=0.15, s=6, color=bhk_colors[i])
        # regression line
        m, b = np.polyfit(sub["Size_in_SqFt"], sub["Price_in_Lakhs"], 1)
        xs = np.linspace(sub["Size_in_SqFt"].min(), sub["Size_in_SqFt"].max(), 100)
        ax2.plot(xs, m * xs + b, lw=2, color=bhk_colors[i], label=f"{bhk} BHK")

    ax2.set_xlabel("Size (sq ft)")
    ax2.set_ylabel("Price (₹ Lakhs)")
    ax2.set_title("Regression Lines by BHK")
    ax2.legend(fontsize=9, title="BHK")

    fig.text(0.5, -0.04,
             f"Insight: Overall correlation between size and price is {corr:.3f}. "
             f"Regression lines by BHK show whether larger units command a size premium.",
             ha="center", fontsize=10, color="#555555", style="italic")

    plt.tight_layout()
    save(fig, "Q4_size_vs_price.png")


# ══════════════════════════════════════════════════════════════════════════
# Q5 — Outlier Detection in Price per SqFt and Size
# ══════════════════════════════════════════════════════════════════════════
def plot_q5(df: pd.DataFrame) -> None:
    print("Q5 — Outlier Detection")

    def iqr_bounds(series):
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        return q1 - 1.5 * iqr, q3 + 1.5 * iqr

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG_COLOR)
    fig.suptitle("Q5 — Outlier Detection: Price per SqFt & Property Size",
                 fontsize=14, fontweight="bold", y=1.01)

    cols = ["Price_per_SqFt", "Size_in_SqFt"]
    colors = [PALETTE[0], PALETTE[1]]
    labels = ["Price per SqFt (₹ Lakhs/sqft)", "Size (sq ft)"]

    for i, (col, color, label) in enumerate(zip(cols, colors, labels)):
        lo, hi = iqr_bounds(df[col])
        n_out = ((df[col] < lo) | (df[col] > hi)).sum()

        # Top row: boxplot
        ax_box = axes[0][i]
        ax_box.set_facecolor(BG_COLOR)
        bp = ax_box.boxplot(df[col].dropna(), vert=False, patch_artist=True,
                            flierprops={"marker": "o", "markersize": 2,
                                        "alpha": 0.3, "color": "#E63946"},
                            medianprops={"color": "#2A9D8F", "linewidth": 2},
                            boxprops={"facecolor": color, "alpha": 0.6})
        ax_box.axvline(lo, color="#E63946", lw=1.5, linestyle="--",
                       label=f"IQR lower: {lo:.3f}")
        ax_box.axvline(hi, color="#E63946", lw=1.5, linestyle="--",
                       label=f"IQR upper: {hi:.3f}")
        ax_box.set_xlabel(label)
        ax_box.set_title(f"Boxplot — {col}  ({n_out:,} outliers = "
                         f"{n_out/len(df)*100:.1f}%)")
        ax_box.legend(fontsize=9)
        ax_box.set_yticks([])

        # Bottom row: histogram showing inliers vs outliers
        ax_hist = axes[1][i]
        ax_hist.set_facecolor(BG_COLOR)
        inliers  = df[col][(df[col] >= lo) & (df[col] <= hi)]
        outliers = df[col][(df[col] < lo)  | (df[col] > hi)]
        ax_hist.hist(inliers,  bins=50, color=color,    alpha=0.7,
                     label=f"Inliers  ({len(inliers):,})", edgecolor="white")
        ax_hist.hist(outliers, bins=50, color="#E63946", alpha=0.8,
                     label=f"Outliers ({len(outliers):,})", edgecolor="white")
        ax_hist.set_xlabel(label)
        ax_hist.set_ylabel("Count")
        ax_hist.set_title(f"Inliers vs Outliers — {col}")
        ax_hist.legend(fontsize=9)

    fig.text(0.5, -0.02,
             "Insight: Red bars are outliers flagged by the IQR rule. "
             "These will be capped (not dropped) during preprocessing to preserve data volume.",
             ha="center", fontsize=10, color="#555555", style="italic")

    plt.tight_layout()
    save(fig, "Q5_outlier_detection.png")


# ── run all ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  EDA — Q1 to Q5: Price & Size Analysis")
    print("=" * 55)
    plot_q1(df)
    plot_q2(df)
    plot_q3(df)
    plot_q4(df)
    plot_q5(df)
    print(f"\n  All 5 plots saved to  →  {OUTPUT_DIR}/\n")
