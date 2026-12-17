"""
Water quality case study - step-by-step analysis script
Data: waterquality.csv (900 samples: 5 river sections x 4 seasons x 45 samples)
Variables: river_section, saison (season), nitrate_mgL, oxygen_mgL

Run in Anaconda / Jupyter:  python water_quality_analysis.py
Needs: pandas, numpy, scipy, statsmodels, matplotlib, seaborn
Figures are saved into a folder called "figures".
"""
import os
from itertools import combinations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

os.makedirs("figures", exist_ok=True)
VARS = ["nitrate_mgL", "oxygen_mgL"]

# ---------------------------------------------------------------------------
# STEP 1 - Read and clean the data
# The file is unusual: every line is wrapped in quotes and fields are split by ";"
# with doubled quotes inside. We strip that and rebuild a clean table.
# ---------------------------------------------------------------------------
lines = open("waterquality.csv", encoding="utf-8").read().splitlines()
rows = [l.strip('"').replace('""', '"').split(";") for l in lines if l.strip()]
header = [c.strip('"') for c in rows[0]]
df = pd.DataFrame(rows[1:], columns=header)
for c in ["river_section", "saison"]:
    df[c] = df[c].str.strip('"')
for c in VARS:
    df[c] = df[c].astype(float)

# Put the factors in a meaningful order (upstream -> downstream, seasonal cycle)
df["river_section"] = pd.Categorical(
    df["river_section"],
    ["A1_headwaters", "A2_upper_course", "A3_middle_course", "A4_lower_course", "A5_mouth"],
    ordered=True)
df["saison"] = pd.Categorical(df["saison"], ["spring", "summer", "autumn", "winter"], ordered=True)

print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print("Samples per cell (balanced design?):\n", pd.crosstab(df.river_section, df.saison))

# ---------------------------------------------------------------------------
# STEP 2 - Descriptive statistics (the "Statistical analysis" section starts here)
# Report: n, mean, sd, median, quartiles, min, max - overall and per group.
# ---------------------------------------------------------------------------
def describe(g):
    return g.agg(["count", "mean", "std", "min",
                  lambda x: x.quantile(.25), "median",
                  lambda x: x.quantile(.75), "max"]).round(2)

for v in VARS:
    print(f"\n=== {v} ===")
    print("Overall:\n", df[v].describe().round(2))
    print("By river section:\n", df.groupby("river_section", observed=True)[v].pipe(describe))
    print("By season:\n", df.groupby("saison", observed=True)[v].pipe(describe))
    print("Cell means (section x season):\n",
          df.pivot_table(v, "river_section", "saison", observed=True).round(2))

print("\nPearson correlation nitrate vs oxygen:",
      round(df[VARS].corr().iloc[0, 1], 3))

# ---------------------------------------------------------------------------
# STEP 3 - Graphics
# Boxplots by section and season, interaction plot, scatterplot.
# ---------------------------------------------------------------------------
labels = {"nitrate_mgL": "Nitrate (mg/L)", "oxygen_mgL": "Dissolved oxygen (mg/L)"}
for v in VARS:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="river_section", y=v, hue="saison", ax=ax)
    ax.set_xlabel("River section"); ax.set_ylabel(labels[v])
    ax.set_xticklabels([t.get_text().split("_")[0] for t in ax.get_xticklabels()])
    fig.tight_layout(); fig.savefig(f"figures/box_{v}.png", dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    means = df.pivot_table(v, "river_section", "saison", observed=True)
    for s in means.columns:
        ax.plot(range(5), means[s], marker="o", label=s)
    ax.set_xticks(range(5), ["A1", "A2", "A3", "A4", "A5"])
    ax.set_xlabel("River section"); ax.set_ylabel(f"Mean {labels[v]}"); ax.legend(title="Season")
    fig.tight_layout(); fig.savefig(f"figures/interaction_{v}.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 4))
sns.scatterplot(data=df, x="nitrate_mgL", y="oxygen_mgL", hue="saison", s=12, ax=ax)
ax.set_xlabel(labels["nitrate_mgL"]); ax.set_ylabel(labels["oxygen_mgL"])
fig.tight_layout(); fig.savefig("figures/scatter.png", dpi=200); plt.close(fig)

# ---------------------------------------------------------------------------
# STEP 4 - Global test: two-way ANOVA with interaction
# Model: y = mu + section + season + section:season + error
# H0 for each term: that factor (or the interaction) has no effect on the mean.
# ---------------------------------------------------------------------------
alpha = 0.05
models = {}
for v in VARS:
    m = smf.ols(f"{v} ~ C(river_section) * C(saison)", data=df).fit()
    models[v] = m
    print(f"\n=== Two-way ANOVA: {v} ===")
    print(sm.stats.anova_lm(m, typ=2).round(4))

# ---------------------------------------------------------------------------
# STEP 5 - Check the assumptions of the ANOVA
# (a) normal residuals: QQ-plot + Shapiro-Wilk
# (b) equal variances across groups: Levene test
# (c) independence: comes from the study design (argue it in words)
# ---------------------------------------------------------------------------
for v, m in models.items():
    fig = sm.qqplot(m.resid, line="45", fit=True)
    plt.title(f"QQ-plot of residuals: {labels[v]}")
    fig.tight_layout(); fig.savefig(f"figures/qq_{v}.png", dpi=200); plt.close(fig)
    print(f"\n{v}: Shapiro-Wilk on residuals:", stats.shapiro(m.resid))
    cells = [g[v].values for _, g in df.groupby(["river_section", "saison"], observed=True)]
    print(f"{v}: Levene across the 20 cells:", stats.levene(*cells))

# ---------------------------------------------------------------------------
# STEP 6 - Which sections differ? Pairwise Welch t-tests + Holm correction
# 5 sections -> 10 comparisons. Without correction the chance of at least one
# false positive is up to 1-(0.95^10) ~ 40%. Holm keeps the FWER at 5%.
# ---------------------------------------------------------------------------
sections = list(df.river_section.cat.categories)
for v in VARS:
    out = []
    for a, b in combinations(sections, 2):
        x = df.loc[df.river_section == a, v]; y = df.loc[df.river_section == b, v]
        t = stats.ttest_ind(x, y, equal_var=False)
        out.append([a.split("_")[0], b.split("_")[0], x.mean() - y.mean(), t.statistic, t.pvalue])
    tab = pd.DataFrame(out, columns=["group1", "group2", "mean_diff", "t", "p_raw"])
    tab["p_holm"] = multipletests(tab.p_raw, method="holm")[1]
    tab["significant"] = tab.p_holm < alpha
    print(f"\n=== Pairwise comparisons: {v} ===")
    print(tab.round(4).to_string(index=False))

# Non-parametric check for robustness (optional)
for v in VARS:
    print(f"\nKruskal-Wallis {v} by section:",
          stats.kruskal(*[g[v] for _, g in df.groupby("river_section", observed=True)]))
