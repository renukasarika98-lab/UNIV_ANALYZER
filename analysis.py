import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 120

# ============================================================
# 0. PATH SETUP
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "StudentsPerformance.csv")
VISUALS_DIR = os.path.join(BASE_DIR, "visuals")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(VISUALS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

PASS_MARK = 50

print("=" * 60)
print("STUDENT PERFORMANCE EDA")
print("=" * 60)

print("\nProject folder:")
print(BASE_DIR)

print("\nDataset path:")
print(DATA_PATH)

if not os.path.isfile(DATA_PATH):
    print("\nERROR: Dataset not found.")
    print("\nFiles available in the project folder:")

    for item in os.listdir(BASE_DIR):
        print(" -", item)

    raise FileNotFoundError(
        "\n\nStudentsPerformance.csv was not found.\n"
        "Make sure the CSV file is in the same folder as analysis.py "
        "and is named exactly StudentsPerformance.csv"
    )

print("\nDataset found successfully!")


# ============================================================
# 1. DATA LOADING
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nRaw dataset shape:", df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset information:")
print(df.info())

print("\nDataset columns:")
print(df.columns.tolist())


# ============================================================
# 2. DATA CLEANING
# ============================================================

missing_before = int(df.isnull().sum().sum())
duplicates_before = int(df.duplicated().sum())
rows_before = len(df)

print("\nMissing values before cleaning:", missing_before)
print("Duplicate rows before cleaning:", duplicates_before)

df = df.drop_duplicates()
df = df.dropna()

df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
    .str.replace("/", "_", regex=False)
)

df = df.rename(columns={
    "parental_level_of_education": "parental_education",
    "test_preparation_course": "test_prep"
})

score_cols = [
    "math_score",
    "reading_score",
    "writing_score"
]

for col in score_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=score_cols)

for col in score_cols:
    df = df[
        (df[col] >= 0) &
        (df[col] <= 100)
    ]

missing_after = int(df.isnull().sum().sum())
duplicates_after = int(df.duplicated().sum())

cleaning_log = pd.DataFrame({
    "Metric": [
        "Rows before cleaning",
        "Missing values before",
        "Duplicate rows before",
        "Rows after cleaning",
        "Missing values after",
        "Duplicate rows after"
    ],
    "Value": [
        rows_before,
        missing_before,
        duplicates_before,
        len(df),
        missing_after,
        duplicates_after
    ]
})

cleaning_log.to_csv(
    os.path.join(RESULTS_DIR, "cleaning_log.csv"),
    index=False
)

print("\nCleaning summary:")
print(cleaning_log)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

df["total_score"] = df[score_cols].sum(axis=1)

df["average_score"] = (
    df[score_cols]
    .mean(axis=1)
    .round(2)
)

df["pass_status"] = np.where(
    (df[score_cols] >= PASS_MARK).all(axis=1),
    "Pass",
    "Fail"
)

cleaned_file = os.path.join(
    RESULTS_DIR,
    "cleaned_dataset.csv"
)

df.to_csv(
    cleaned_file,
    index=False
)

print("\nFeature engineering completed.")

print("\nNew columns:")
print([
    "total_score",
    "average_score",
    "pass_status"
])


# ============================================================
# 4. DESCRIPTIVE STATISTICS
# ============================================================

desc_cols = [
    "math_score",
    "reading_score",
    "writing_score",
    "total_score",
    "average_score"
]

descriptive_stats = df[desc_cols].describe().T

descriptive_stats["skewness"] = (
    df[desc_cols].skew()
)

descriptive_stats.to_csv(
    os.path.join(
        RESULTS_DIR,
        "descriptive_statistics.csv"
    )
)

print("\n" + "=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)

print(descriptive_stats)


# ============================================================
# 5. HISTOGRAMS
# ============================================================

titles = {
    "math_score": "Distribution of Mathematics Scores",
    "reading_score": "Distribution of Reading Scores",
    "writing_score": "Distribution of Writing Scores",
    "average_score": "Distribution of Overall Average Scores"
}

for i, col in enumerate(titles, start=1):

    plt.figure(figsize=(6, 4))

    sns.histplot(
        df[col],
        kde=True,
        bins=20
    )

    plt.title(titles[col])
    plt.xlabel(col.replace("_", " ").title())
    plt.ylabel("Number of Students")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            VISUALS_DIR,
            f"fig{i}_{col}_hist.png"
        )
    )

    plt.show()
    plt.close()


# ============================================================
# 6. SCORE DISTRIBUTION COMPARISON
# ============================================================

plt.figure(figsize=(7, 4.5))

for col, label in zip(
    score_cols,
    ["Math", "Reading", "Writing"]
):

    sns.kdeplot(
        df[col],
        label=label,
        fill=True,
        alpha=0.25
    )

plt.title(
    "Comparison of Mathematics, Reading and Writing Score Distributions"
)

plt.xlabel("Score")
plt.ylabel("Density")

plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig5_score_comparison_kde.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 7. BOXPLOT
# ============================================================

boxplot_data = df[score_cols].rename(
    columns={
        "math_score": "Math",
        "reading_score": "Reading",
        "writing_score": "Writing"
    }
)

plt.figure(figsize=(6, 4.5))

sns.boxplot(
    data=boxplot_data
)

plt.title("Boxplot Comparison of Exam Scores")
plt.ylabel("Score")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig6_boxplot.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 8. VARIANCE ANALYSIS
# ============================================================

variance_table = pd.DataFrame({
    "Subject": [
        "Math",
        "Reading",
        "Writing"
    ],
    "Variance": [
        df["math_score"].var(),
        df["reading_score"].var(),
        df["writing_score"].var()
    ],
    "Std_Dev": [
        df["math_score"].std(),
        df["reading_score"].std(),
        df["writing_score"].std()
    ]
})

variance_table.to_csv(
    os.path.join(
        RESULTS_DIR,
        "variance_table.csv"
    ),
    index=False
)

print("\n" + "=" * 60)
print("VARIANCE ANALYSIS")
print("=" * 60)

print(variance_table)


# ============================================================
# 9. VARIANCE BAR CHART
# ============================================================

plt.figure(figsize=(6, 4.5))

sns.barplot(
    data=variance_table,
    x="Subject",
    y="Variance",
    hue="Subject",
    legend=False
)

plt.title(
    "Variance of Student Exam Scores by Subject"
)

plt.ylabel("Variance")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig7_variance_barplot.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 10. BASIC PROBABILITY ANALYSIS
# ============================================================

pass_counts = df["pass_status"].value_counts()

p_pass = (
    df["pass_status"] == "Pass"
).mean()

p_fail = (
    df["pass_status"] == "Fail"
).mean()

prob_table = pd.DataFrame({
    "Outcome": [
        "Pass",
        "Fail"
    ],
    "Count": [
        pass_counts.get("Pass", 0),
        pass_counts.get("Fail", 0)
    ],
    "Probability": [
        p_pass,
        p_fail
    ]
})

prob_table.to_csv(
    os.path.join(
        RESULTS_DIR,
        "basic_probability.csv"
    ),
    index=False
)

print("\n" + "=" * 60)
print("BASIC PROBABILITY")
print("=" * 60)

print(prob_table)


# ============================================================
# 11. PASS / FAIL COUNT PLOT
# ============================================================

plt.figure(figsize=(5, 4.5))

sns.countplot(
    data=df,
    x="pass_status",
    hue="pass_status",
    legend=False
)

plt.title(
    "Student Pass and Fail Distribution"
)

plt.xlabel("Status")
plt.ylabel("Number of Students")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig8_pass_fail_countplot.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 12. CONDITIONAL PROBABILITY
# ============================================================

prep_group = (
    df.groupby("test_prep")["pass_status"]
    .apply(lambda s: (s == "Pass").mean())
    .rename("P(Pass)")
    .reset_index()
)

prep_group.to_csv(
    os.path.join(
        RESULTS_DIR,
        "conditional_probability.csv"
    ),
    index=False
)

print("\n" + "=" * 60)
print("CONDITIONAL PROBABILITY")
print("=" * 60)

print(prep_group)


# ============================================================
# 13. CONDITIONAL PROBABILITY CHART
# ============================================================

plt.figure(figsize=(5.5, 4.5))

sns.barplot(
    data=prep_group,
    x="test_prep",
    y="P(Pass)",
    hue="test_prep",
    legend=False
)

plt.title(
    "Pass Probability by Test Preparation Status"
)

plt.ylabel("P(Pass)")
plt.xlabel("Test Preparation Course")

plt.ylim(0, 1)

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig9_conditional_probability.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 14. CORRELATION ANALYSIS
# ============================================================

corr_matrix = df[score_cols].corr()

corr_matrix.to_csv(
    os.path.join(
        RESULTS_DIR,
        "correlation_matrix.csv"
    )
)

print("\n" + "=" * 60)
print("CORRELATION MATRIX")
print("=" * 60)

print(corr_matrix)


# ============================================================
# 15. CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(5.5, 4.5))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    vmin=0,
    vmax=1,
    fmt=".3f"
)

plt.title(
    "Correlation Heatmap Between Examination Scores"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig10_correlation_heatmap.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 16. AVERAGE SCORES BY TEST PREPARATION
# ============================================================

avg_by_prep = (
    df.groupby("test_prep")[score_cols]
    .mean()
    .round(2)
)

avg_by_prep.to_csv(
    os.path.join(
        RESULTS_DIR,
        "avg_scores_by_prep.csv"
    )
)

print("\n" + "=" * 60)
print("AVERAGE SCORES BY TEST PREPARATION")
print("=" * 60)

print(avg_by_prep)


# ============================================================
# 17. AVERAGE SCORE CHART
# ============================================================

avg_by_prep_plot = (
    avg_by_prep
    .reset_index()
    .melt(
        id_vars="test_prep",
        var_name="Subject",
        value_name="Average Score"
    )
)

plt.figure(figsize=(7, 4.5))

sns.barplot(
    data=avg_by_prep_plot,
    x="Subject",
    y="Average Score",
    hue="test_prep"
)

plt.title(
    "Average Score by Test Preparation Status"
)

plt.xlabel("Subject")
plt.ylabel("Average Score")

plt.tight_layout()

plt.savefig(
    os.path.join(
        VISUALS_DIR,
        "fig11_avg_score_by_prep.png"
    )
)

plt.show()
plt.close()


# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(
    f"Raw dataset rows: {rows_before}"
)

print(
    f"Final cleaned rows: {df.shape[0]}"
)

print(
    f"Number of columns: {df.shape[1]}"
)

print(
    f"Overall Pass Probability: "
    f"{p_pass:.4f} ({p_pass * 100:.2f}%)"
)

print(
    f"Overall Fail Probability: "
    f"{p_fail:.4f} ({p_fail * 100:.2f}%)"
)

print("\nConditional Pass Probability:")

for _, row in prep_group.iterrows():

    print(
        f"P(Pass | test_prep={row['test_prep']}): "
        f"{row['P(Pass)']:.4f} "
        f"({row['P(Pass)'] * 100:.2f}%)"
    )

print("\nVariance:")
print(variance_table)

print(
    "\nReading-Writing Correlation:",
    round(
        corr_matrix.loc[
            "reading_score",
            "writing_score"
        ],
        4
    )
)

print(
    "Math-Reading Correlation:",
    round(
        corr_matrix.loc[
            "math_score",
            "reading_score"
        ],
        4
    )
)

print(
    "Math-Writing Correlation:",
    round(
        corr_matrix.loc[
            "math_score",
            "writing_score"
        ],
        4
    )
)

print("\nResults saved in:")
print(RESULTS_DIR)

print("\nVisualizations saved in:")
print(VISUALS_DIR)

print("\n" + "=" * 60)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)