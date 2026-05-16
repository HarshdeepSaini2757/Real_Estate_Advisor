"""
eda_q6_q20.py
=============
EDA — Questions 6 to 20  (Location · Correlation · Investment)

  Q6  — Avg Price/SqFt by State
  Q7  — Avg Price by City (top 15)
  Q8  — Median Property Age by Locality (top 20)
  Q9  — BHK Distribution per City
  Q10 — Price Trend over Year Built
  Q11 — Correlation Heatmap
  Q12 — Nearby Schools vs Price/SqFt
  Q13 — Nearby Hospitals vs Price/SqFt
  Q14 — Price by Furnished Status
  Q15 — Price/SqFt by Facing Direction
  Q16 — Owner Type Distribution
  Q17 — Availability Status Breakdown
  Q18 — Parking Space vs Price
  Q19 — Amenities Count vs Price/SqFt
  Q20 — Public Transport vs Investment

Run:
    python notebooks/eda_q6_q20.py
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

warnings.filterwarnings("ignore")

DATA_PATH  = "data/india_housing_prices.csv"
OUTPUT_DIR = "outputs/eda_plots"
SAMPLE_N   = 50_000
SEED       = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
BG   = "#F8F9FA"
C    = ["#4C72B0","#DD8452","#55A868","#C44E52","#8172B2",
        "#937860","#DA8BC3","#8C8C8C","#CCB974","#64B5CD"]
SDPI = 150

def savefig(fig, name):
    p = os.path.join(OUTPUT_DIR, name)
    fig.savefig(p, dpi=SDPI, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    print(f"  saved → {p}")

print("\nLoading data ...")
df = pd.read_csv(DATA_PATH)
df["Amenities_Count"] = (
    df["Amenities"].fillna("")
      .apply(lambda x: len([a.strip() for a in x.split(",") if a.strip()]))
)
if "Age_of_Property" not in df.columns:
    df["Age_of_Property"] = 2025 - df["Year_Built"]
print(f"  {len(df):,} rows loaded\n")
print("=" * 58)
print("  EDA  Q6 to Q20")
print("=" * 58)


# ── Q6 ──────────────────────────────────────────────────────────────────────
def plot_q6(df):
    print("\nQ6 — Avg Price/SqFt by State")
    state_avg = df.groupby("State")["Price_per_SqFt"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=BG)
    ax.set_facecolor(BG)
    bars = ax.barh(state_avg.index, state_avg.values,
                   color=sns.color_palette("Blues_d", len(state_avg)),
                   edgecolor="white", height=0.7)
    for bar, val in zip(bars, state_avg.values):
        ax.text(val + 0.0002, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=8)
    ax.set_xlabel("Avg Price per SqFt (Lakhs/sqft)")
    ax.set_title("Q6 — Avg Price per SqFt by State",
                 fontsize=13, fontweight="bold", pad=12)
    ax.xaxis.grid(True, alpha=0.5); ax.set_axisbelow(True)
    fig.text(0.5, -0.02,
             "Insight: States at top offer highest value density — key for investment targeting.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q6_price_per_sqft_by_state.png")


# ── Q7 ──────────────────────────────────────────────────────────────────────
def plot_q7(df):
    print("Q7 — Avg Price by City (Top 15)")
    city_avg = df.groupby("City")["Price_in_Lakhs"].mean().sort_values(ascending=False).head(15)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
    fig.suptitle("Q7 — Average Property Price by City (Top 15)", fontsize=13, fontweight="bold")
    pal = sns.color_palette("RdYlGn_r", 15)

    ax = axes[0]; ax.set_facecolor(BG)
    bars = ax.bar(range(len(city_avg)), city_avg.values, color=pal, edgecolor="white", width=0.7)
    ax.set_xticks(range(len(city_avg)))
    ax.set_xticklabels(city_avg.index, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Avg Price (Lakhs)")
    ax.set_title("Top 15 Cities — Avg Price")
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)
    for bar, val in zip(bars, city_avg.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                f"Rs{val:.0f}L", ha="center", fontsize=7)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    stats = (df[df["City"].isin(city_avg.index)]
               .groupby("City")["Price_in_Lakhs"]
               .agg(med=("median"), q1=lambda x: x.quantile(0.25),
                    q3=lambda x: x.quantile(0.75))
               .loc[city_avg.index])
    yerr = np.array([stats["med"]-stats["q1"], stats["q3"]-stats["med"]])
    ax2.bar(range(len(stats)), stats["med"], yerr=yerr, capsize=4,
            color=pal, edgecolor="white", width=0.7,
            error_kw={"elinewidth":1.2,"ecolor":"#333"})
    ax2.set_xticks(range(len(stats)))
    ax2.set_xticklabels(stats.index, rotation=45, ha="right", fontsize=9)
    ax2.set_ylabel("Median Price (Lakhs)")
    ax2.set_title("Median +/- IQR Range")
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)
    plt.tight_layout()
    savefig(fig, "Q7_avg_price_by_city.png")


# ── Q8 ──────────────────────────────────────────────────────────────────────
def plot_q8(df):
    print("Q8 — Median Property Age by Locality")
    loc_age = df.groupby("Locality")["Age_of_Property"].median().sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(11, 7), facecolor=BG)
    ax.set_facecolor(BG)
    pal = sns.color_palette("YlOrRd", len(loc_age))
    bars = ax.barh(loc_age.index, loc_age.values, color=pal, edgecolor="white", height=0.7)
    for bar, val in zip(bars, loc_age.values):
        ax.text(val+0.1, bar.get_y()+bar.get_height()/2,
                f"{val:.0f} yrs", va="center", fontsize=9)
    ax.set_xlabel("Median Property Age (years)")
    ax.set_title("Q8 — Top 20 Localities by Median Property Age",
                 fontsize=13, fontweight="bold", pad=12)
    ax.xaxis.grid(True, alpha=0.5); ax.set_axisbelow(True)
    fig.text(0.5, -0.02,
             "Insight: Older localities indicate established infrastructure or renovation opportunities.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q8_property_age_by_locality.png")


# ── Q9 ──────────────────────────────────────────────────────────────────────
def plot_q9(df):
    print("Q9 — BHK Distribution per City")
    top_cities = df["City"].value_counts().head(10).index
    sub = df[df["City"].isin(top_cities)]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=BG)
    fig.suptitle("Q9 — BHK Distribution per City (Top 10)", fontsize=13, fontweight="bold")
    pivot = sub.groupby(["City","BHK"]).size().unstack(fill_value=0).loc[top_cities]
    bhk_colors = sns.color_palette("Blues", len(pivot.columns))

    ax = axes[0]; ax.set_facecolor(BG)
    pivot.plot(kind="bar", stacked=True, ax=ax, color=bhk_colors, edgecolor="white", width=0.7)
    ax.set_xlabel("City"); ax.set_ylabel("Count")
    ax.set_title("Stacked Count by BHK")
    ax.set_xticklabels(pivot.index, rotation=45, ha="right")
    ax.legend(title="BHK", bbox_to_anchor=(1,1))
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    pct.plot(kind="bar", stacked=True, ax=ax2, color=bhk_colors, edgecolor="white", width=0.7)
    ax2.set_xlabel("City"); ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Proportional BHK Mix (100% Stacked)")
    ax2.set_xticklabels(pct.index, rotation=45, ha="right")
    ax2.legend(title="BHK", bbox_to_anchor=(1,1))
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)
    plt.tight_layout()
    savefig(fig, "Q9_bhk_distribution_by_city.png")


# ── Q10 ─────────────────────────────────────────────────────────────────────
def plot_q10(df):
    print("Q10 — Price Trend over Year Built")
    trend = df.groupby("Year_Built")["Price_in_Lakhs"].agg(["mean","median","count"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor=BG)
    fig.suptitle("Q10 — Property Price Trend over Year Built", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    ax.plot(trend["Year_Built"], trend["mean"], color=C[0], lw=2.2,
            label="Mean", marker="o", ms=4)
    ax.plot(trend["Year_Built"], trend["median"], color=C[1], lw=2.2,
            label="Median", linestyle="--", marker="s", ms=4)
    ax.fill_between(trend["Year_Built"], trend["mean"], trend["median"],
                    alpha=0.12, color=C[0])
    ax.set_xlabel("Year Built"); ax.set_ylabel("Price (Lakhs)")
    ax.set_title("Mean vs Median Price by Year")
    ax.legend(); ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    ax2.bar(trend["Year_Built"], trend["count"], color=C[2], alpha=0.8,
            edgecolor="white", width=0.7)
    ax2.set_xlabel("Year Built"); ax2.set_ylabel("Number of Properties")
    ax2.set_title("Market Activity — Listings by Year Built")
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    fig.text(0.5, -0.03,
             "Insight: Newer properties dominate listings. Price stability across years.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q10_price_trend_year_built.png")


# ── Q11 ─────────────────────────────────────────────────────────────────────
def plot_q11(df):
    print("Q11 — Correlation Heatmap")
    num_cols = ["BHK","Size_in_SqFt","Price_in_Lakhs","Price_per_SqFt",
                "Year_Built","Floor_No","Total_Floors","Age_of_Property",
                "Nearby_Schools","Nearby_Hospitals","Amenities_Count"]
    corr = df[num_cols].corr()
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), facecolor=BG)
    fig.suptitle("Q11 — Feature Correlation Analysis", fontsize=13, fontweight="bold")

    ax = axes[0]
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask)] = True
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, annot_kws={"size":8}, ax=ax,
                cbar_kws={"shrink":0.8})
    ax.set_title("Lower Triangle Correlation Matrix")
    ax.tick_params(axis="x", rotation=45)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    price_corr = corr["Price_in_Lakhs"].drop("Price_in_Lakhs").sort_values()
    colors = ["#C44E52" if v < 0 else "#4C72B0" for v in price_corr.values]
    bars = ax2.barh(price_corr.index, price_corr.values, color=colors,
                    edgecolor="white", height=0.6)
    ax2.axvline(0, color="#333", lw=1)
    for bar, val in zip(bars, price_corr.values):
        ax2.text(val+(0.003 if val>=0 else -0.003),
                 bar.get_y()+bar.get_height()/2,
                 f"{val:.3f}", va="center",
                 ha="left" if val>=0 else "right", fontsize=9)
    ax2.set_xlabel("Pearson Correlation with Price_in_Lakhs")
    ax2.set_title("Feature Correlation with Price")
    ax2.xaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)
    plt.tight_layout()
    savefig(fig, "Q11_correlation_heatmap.png")


# ── Q12 ─────────────────────────────────────────────────────────────────────
def plot_q12(df):
    print("Q12 — Schools vs Price/SqFt")
    sample = df.sample(n=min(SAMPLE_N,len(df)), random_state=SEED)
    school_avg = df.groupby("Nearby_Schools")["Price_per_SqFt"].agg(["mean","median","count"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor=BG)
    fig.suptitle("Q12 — Nearby Schools vs Price per SqFt", fontsize=13, fontweight="bold")
    corr_val = df["Nearby_Schools"].corr(df["Price_per_SqFt"])

    ax = axes[0]; ax.set_facecolor(BG)
    sns.regplot(data=sample, x="Nearby_Schools", y="Price_per_SqFt",
                scatter_kws={"alpha":0.15,"s":8,"color":C[0]},
                line_kws={"color":"#E63946","lw":2}, ax=ax)
    ax.set_title(f"Scatter + Regression  (r = {corr_val:.3f})")
    ax.set_xlabel("Nearby Schools"); ax.set_ylabel("Price per SqFt")

    ax2 = axes[1]; ax2.set_facecolor(BG)
    pal = sns.color_palette("Blues_d", len(school_avg))
    bars = ax2.bar(school_avg["Nearby_Schools"].astype(str), school_avg["mean"],
                   color=pal, edgecolor="white", width=0.6)
    for bar, val in zip(bars, school_avg["mean"]):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0002,
                 f"{val:.4f}", ha="center", fontsize=8)
    ax2.set_xlabel("Nearby Schools"); ax2.set_ylabel("Mean Price/SqFt")
    ax2.set_title("Mean Price/SqFt by School Count")
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    fig.text(0.5, -0.03,
             f"Insight: r = {corr_val:.3f}. Check if school proximity drives a price premium.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q12_schools_vs_price.png")


# ── Q13 ─────────────────────────────────────────────────────────────────────
def plot_q13(df):
    print("Q13 — Hospitals vs Price/SqFt")
    sample = df.sample(n=min(SAMPLE_N,len(df)), random_state=SEED)
    hosp_avg = df.groupby("Nearby_Hospitals")["Price_per_SqFt"].agg(["mean","median"]).reset_index()
    corr_val = df["Nearby_Hospitals"].corr(df["Price_per_SqFt"])
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), facecolor=BG)
    fig.suptitle("Q13 — Nearby Hospitals vs Price per SqFt", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    sns.regplot(data=sample, x="Nearby_Hospitals", y="Price_per_SqFt",
                scatter_kws={"alpha":0.15,"s":8,"color":C[2]},
                line_kws={"color":"#E63946","lw":2}, ax=ax)
    ax.set_title(f"Scatter + Regression  (r = {corr_val:.3f})")
    ax.set_xlabel("Nearby Hospitals"); ax.set_ylabel("Price per SqFt")

    ax2 = axes[1]; ax2.set_facecolor(BG)
    x = np.arange(len(hosp_avg)); w = 0.35
    ax2.bar(x-w/2, hosp_avg["mean"],   width=w, color=C[2], edgecolor="white", label="Mean")
    ax2.bar(x+w/2, hosp_avg["median"], width=w, color=C[1], edgecolor="white", label="Median")
    ax2.set_xticks(x); ax2.set_xticklabels(hosp_avg["Nearby_Hospitals"].astype(str))
    ax2.set_xlabel("Nearby Hospitals"); ax2.set_ylabel("Price per SqFt")
    ax2.set_title("Mean vs Median by Hospital Count")
    ax2.legend(); ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    fig.text(0.5, -0.03,
             f"Insight: r = {corr_val:.3f}. Hospital proximity — health amenity price effect.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q13_hospitals_vs_price.png")


# ── Q14 ─────────────────────────────────────────────────────────────────────
def plot_q14(df):
    print("Q14 — Price by Furnished Status")
    order = ["Unfurnished","Semi-furnished","Furnished"]
    pal = [C[3],C[1],C[2]]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=BG)
    fig.suptitle("Q14 — Property Price by Furnished Status", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    sns.boxplot(data=df, x="Furnished_Status", y="Price_in_Lakhs", order=order,
                palette=pal, ax=ax, flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax.set_title("Boxplot"); ax.set_xlabel(""); ax.set_ylabel("Price (Lakhs)")
    ax.set_xticklabels(order, rotation=10)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    sns.violinplot(data=df, x="Furnished_Status", y="Price_in_Lakhs", order=order,
                   palette=pal, ax=ax2, inner="quartile")
    ax2.set_title("Violin"); ax2.set_xlabel(""); ax2.set_ylabel("Price (Lakhs)")
    ax2.set_xticklabels(order, rotation=10)

    ax3 = axes[2]; ax3.set_facecolor(BG)
    stats = df.groupby("Furnished_Status")["Price_in_Lakhs"].agg(["mean","std"]).loc[order]
    bars = ax3.bar(order, stats["mean"], color=pal, edgecolor="white", width=0.5,
                   yerr=stats["std"]/np.sqrt(len(df)//3), capsize=5,
                   error_kw={"elinewidth":1.5})
    for bar, val in zip(bars, stats["mean"]):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                 f"Rs{val:.0f}L", ha="center", fontsize=10, fontweight="bold")
    ax3.set_title("Mean Price +/- SE"); ax3.set_xlabel(""); ax3.set_ylabel("Mean Price (Lakhs)")
    ax3.yaxis.grid(True, alpha=0.4); ax3.set_axisbelow(True)
    ax3.set_xticklabels(order, rotation=10)
    plt.tight_layout()
    savefig(fig, "Q14_price_by_furnished_status.png")


# ── Q15 ─────────────────────────────────────────────────────────────────────
def plot_q15(df):
    print("Q15 — Price/SqFt by Facing Direction")
    facing_stats = df.groupby("Facing")["Price_per_SqFt"].agg(["mean","median"]).sort_values("mean",ascending=False)
    compass = {"North":C[0],"East":C[1],"South":C[2],"West":C[3]}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Q15 — Price per SqFt by Facing Direction", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    pal = [compass.get(f,C[0]) for f in facing_stats.index]
    bars = ax.bar(facing_stats.index, facing_stats["mean"], color=pal, edgecolor="white", width=0.5)
    for bar, val in zip(bars, facing_stats["mean"]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0005,
                f"{val:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax.set_ylabel("Mean Price per SqFt"); ax.set_xlabel("Facing")
    ax.set_title("Mean Price/SqFt by Direction")
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    sns.boxplot(data=df, x="Facing", y="Price_per_SqFt",
                order=facing_stats.index.tolist(),
                palette=[compass.get(f,C[0]) for f in facing_stats.index],
                ax=ax2, flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax2.set_title("Distribution by Direction")
    ax2.set_xlabel("Facing"); ax2.set_ylabel("Price per SqFt")

    fig.text(0.5, -0.03,
             "Insight: North/East-facing properties may command Vastu premium in Indian real estate.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q15_price_by_facing.png")


# ── Q16 ─────────────────────────────────────────────────────────────────────
def plot_q16(df):
    print("Q16 — Owner Type Distribution")
    owner_counts = df["Owner_Type"].value_counts()
    owner_price  = df.groupby("Owner_Type")["Price_in_Lakhs"].mean()
    pal = [C[0],C[1],C[2]]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=BG)
    fig.suptitle("Q16 — Owner Type Analysis", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    wedges, texts, autotexts = ax.pie(
        owner_counts.values, labels=owner_counts.index,
        autopct="%1.1f%%", colors=pal, startangle=140,
        pctdistance=0.75, wedgeprops={"edgecolor":"white","linewidth":2})
    for t in autotexts: t.set_fontsize(11)
    ax.set_title("Share by Owner Type")

    ax2 = axes[1]; ax2.set_facecolor(BG)
    bars = ax2.bar(owner_counts.index, owner_counts.values, color=pal, edgecolor="white", width=0.5)
    for bar, val in zip(bars, owner_counts.values):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200, f"{val:,}", ha="center", fontsize=10)
    ax2.set_ylabel("Number of Properties"); ax2.set_title("Count by Owner Type")
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    ax3 = axes[2]; ax3.set_facecolor(BG)
    op = owner_price.sort_values(ascending=False)
    bars3 = ax3.bar(op.index, op.values, color=pal, edgecolor="white", width=0.5)
    for bar, val in zip(bars3, op.values):
        ax3.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"Rs{val:.0f}L", ha="center", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Avg Price (Lakhs)"); ax3.set_title("Avg Price by Owner Type")
    ax3.yaxis.grid(True, alpha=0.4); ax3.set_axisbelow(True)

    fig.text(0.5, -0.03,
             "Insight: Builder listings may carry pricing premium. Owner-direct deals offer better value.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q16_owner_type_distribution.png")


# ── Q17 ─────────────────────────────────────────────────────────────────────
def plot_q17(df):
    print("Q17 — Availability Status Breakdown")
    av_counts = df["Availability_Status"].value_counts()
    pal2 = [C[0],C[3]]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=BG)
    fig.suptitle("Q17 — Availability Status Analysis", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    ax.pie(av_counts.values, labels=av_counts.index, autopct="%1.1f%%",
           colors=pal2, startangle=90, pctdistance=0.75,
           wedgeprops={"edgecolor":"white","linewidth":2,"width":0.55})
    ax.set_title("Ready vs Under-Construction")

    ax2 = axes[1]; ax2.set_facecolor(BG)
    sns.boxplot(data=df, x="Availability_Status", y="Price_in_Lakhs",
                palette=pal2, ax=ax2, flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax2.set_title("Price Range by Availability")
    ax2.set_xlabel("Status"); ax2.set_ylabel("Price (Lakhs)")

    ax3 = axes[2]; ax3.set_facecolor(BG)
    pivot = df.groupby(["Availability_Status","BHK"]).size().unstack(fill_value=0)
    pct = pivot.div(pivot.sum(axis=1), axis=0) * 100
    pct.plot(kind="bar", stacked=True, ax=ax3,
             color=sns.color_palette("Blues", len(pct.columns)),
             edgecolor="white", width=0.5)
    ax3.set_title("BHK Mix by Availability"); ax3.set_ylabel("Percentage (%)")
    ax3.set_xticklabels(pct.index, rotation=10)
    ax3.legend(title="BHK", bbox_to_anchor=(1,1))
    ax3.yaxis.grid(True, alpha=0.4); ax3.set_axisbelow(True)
    plt.tight_layout()
    savefig(fig, "Q17_availability_status.png")


# ── Q18 ─────────────────────────────────────────────────────────────────────
def plot_q18(df):
    print("Q18 — Parking Space vs Price")
    pal3 = [C[3],C[2]]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=BG)
    fig.suptitle("Q18 — Parking Space vs Property Price", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    sns.boxplot(data=df, x="Parking_Space", y="Price_in_Lakhs", palette=pal3, ax=ax,
                flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax.set_title("Price Distribution"); ax.set_xlabel("Parking"); ax.set_ylabel("Price (Lakhs)")

    ax2 = axes[1]; ax2.set_facecolor(BG)
    mean_price = df.groupby("Parking_Space")["Price_in_Lakhs"].mean()
    bars = ax2.bar(mean_price.index, mean_price.values, color=pal3, edgecolor="white", width=0.4)
    for bar, val in zip(bars, mean_price.values):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f"Rs{val:.1f}L", ha="center", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Mean Price (Lakhs)"); ax2.set_title("Mean Price by Parking")
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    ax3 = axes[2]; ax3.set_facecolor(BG)
    sns.violinplot(data=df, x="Parking_Space", y="Price_per_SqFt",
                   palette=pal3, ax=ax3, inner="quartile")
    ax3.set_title("Price/SqFt Distribution"); ax3.set_xlabel("Parking"); ax3.set_ylabel("Price per SqFt")

    fig.text(0.5, -0.03,
             "Insight: Parking typically adds a price premium — useful feature for the classifier.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q18_parking_vs_price.png")


# ── Q19 ─────────────────────────────────────────────────────────────────────
def plot_q19(df):
    print("Q19 — Amenities Count vs Price/SqFt")
    am_stats = df.groupby("Amenities_Count")["Price_per_SqFt"].agg(["mean","median","count"]).reset_index()
    corr_val = df["Amenities_Count"].corr(df["Price_per_SqFt"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=BG)
    fig.suptitle("Q19 — Number of Amenities vs Price per SqFt", fontsize=13, fontweight="bold")

    ax = axes[0]; ax.set_facecolor(BG)
    pal_am = sns.color_palette("YlGn", len(am_stats))
    bars = ax.bar(am_stats["Amenities_Count"].astype(str), am_stats["mean"],
                  color=pal_am, edgecolor="white", width=0.6)
    for bar, val in zip(bars, am_stats["mean"]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0003,
                f"{val:.4f}", ha="center", fontsize=9)
    ax.set_xlabel("Amenities Count"); ax.set_ylabel("Mean Price/SqFt")
    ax.set_title("Mean Price/SqFt by Amenities Count")
    ax.yaxis.grid(True, alpha=0.4); ax.set_axisbelow(True)

    ax2 = axes[1]; ax2.set_facecolor(BG)
    sns.boxplot(data=df, x="Amenities_Count", y="Price_per_SqFt",
                palette="YlGn", ax=ax2, flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax2.set_xlabel("Amenities Count"); ax2.set_ylabel("Price per SqFt")
    ax2.set_title("Distribution by Amenities Count")

    fig.text(0.5, -0.03,
             f"Insight: r = {corr_val:.3f}. More amenities — higher price premium?",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q19_amenities_vs_price.png")


# ── Q20 ─────────────────────────────────────────────────────────────────────
def plot_q20(df):
    print("Q20 — Public Transport vs Investment")
    order = ["Low","Medium","High"]; pal4 = [C[3],C[1],C[2]]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), facecolor=BG)
    fig.suptitle("Q20 — Public Transport Accessibility vs Investment Potential",
                 fontsize=13, fontweight="bold")

    ax = axes[0][0]; ax.set_facecolor(BG)
    sns.boxplot(data=df, x="Public_Transport_Accessibility", y="Price_in_Lakhs",
                order=order, palette=pal4, ax=ax,
                flierprops={"marker":"o","ms":2,"alpha":0.3})
    ax.set_title("Price Distribution by Transport Level")
    ax.set_xlabel("Transport Accessibility"); ax.set_ylabel("Price (Lakhs)")

    ax2 = axes[0][1]; ax2.set_facecolor(BG)
    transport_price = df.groupby("Public_Transport_Accessibility")["Price_per_SqFt"].mean().loc[order]
    bars = ax2.bar(order, transport_price.values, color=pal4, edgecolor="white", width=0.4)
    for bar, val in zip(bars, transport_price.values):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0003,
                 f"{val:.4f}", ha="center", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Mean Price/SqFt"); ax2.set_title("Mean Price/SqFt by Transport Level")
    ax2.yaxis.grid(True, alpha=0.4); ax2.set_axisbelow(True)

    ax3 = axes[1][0]; ax3.set_facecolor(BG)
    pivot_t = df.groupby(["Public_Transport_Accessibility","BHK"]).size().unstack(fill_value=0).loc[order]
    pct_t = pivot_t.div(pivot_t.sum(axis=1), axis=0) * 100
    pct_t.plot(kind="bar", stacked=True, ax=ax3,
               color=sns.color_palette("Blues", len(pct_t.columns)),
               edgecolor="white", width=0.5)
    ax3.set_title("BHK Mix by Transport Level")
    ax3.set_xlabel("Transport Level"); ax3.set_ylabel("Percentage (%)")
    ax3.set_xticklabels(order, rotation=0)
    ax3.legend(title="BHK", bbox_to_anchor=(1,1))
    ax3.yaxis.grid(True, alpha=0.4); ax3.set_axisbelow(True)

    ax4 = axes[1][1]; ax4.set_facecolor(BG)
    t_count = df["Public_Transport_Accessibility"].value_counts().loc[order]
    t_price = df.groupby("Public_Transport_Accessibility")["Price_in_Lakhs"].mean().loc[order]
    x = np.arange(len(order))
    ax4.bar(x, t_count.values, color=pal4, edgecolor="white", width=0.5, label="Count")
    ax4.set_ylabel("Number of Properties")
    ax4.set_xticks(x); ax4.set_xticklabels(order)
    ax4b = ax4.twinx()
    ax4b.plot(x, t_price.values, color="#222", lw=2.2, marker="D", ms=7, label="Avg Price")
    ax4b.set_ylabel("Avg Price (Lakhs)")
    ax4.set_title("Listing Count + Avg Price by Transport Level")
    lines1, lab1 = ax4.get_legend_handles_labels()
    lines2, lab2 = ax4b.get_legend_handles_labels()
    ax4.legend(lines1+lines2, lab1+lab2, loc="upper left")
    ax4.yaxis.grid(True, alpha=0.4); ax4.set_axisbelow(True)

    fig.text(0.5, -0.01,
             "Insight: High transport accessibility may command price premium and attract buyers.",
             ha="center", fontsize=9, color="#555", style="italic")
    plt.tight_layout()
    savefig(fig, "Q20_transport_vs_investment.png")


# ── run all ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    plot_q6(df);  plot_q7(df);  plot_q8(df);  plot_q9(df);  plot_q10(df)
    plot_q11(df); plot_q12(df); plot_q13(df); plot_q14(df); plot_q15(df)
    plot_q16(df); plot_q17(df); plot_q18(df); plot_q19(df); plot_q20(df)
    print(f"\n{'='*58}")
    print(f"  All 15 plots saved  to  {OUTPUT_DIR}/")
    print(f"{'='*58}\n")
