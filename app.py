"""
StudentsPerformance Interactive Dashboard (Streamlit)
------------------------------------------------------
This file is NOT run with Thonny's F5 button. Streamlit apps must be
launched from a terminal with:

    streamlit run dashboard.py

See the setup notes at the bottom of the chat message for exact steps
inside Thonny (Tools > Open system shell).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

sns.set_style("whitegrid")

# ---------------------------------------------------------------------
# PATHS - same convention as analysis.py: put the CSV in ./data/
# ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Relative path: works both locally AND on Streamlit Community Cloud.
# Your repo has StudentsPerformance.csv sitting directly next to this
# file (no "data" subfolder), so we point straight at it:
#
#   your-repo/
#     DASHBOARD.py   (this file)
#     StudentsPerformance.csv
#
DATA_PATH = os.path.join(BASE_DIR, "StudentsPerformance.csv")
PASS_MARK = 50

st.set_page_config(page_title="Student Performance Dashboard", layout="wide")


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates().dropna()
    df.columns = (
        df.columns.str.strip().str.lower()
        .str.replace(" ", "_").str.replace("/", "_")
    )
    df = df.rename(columns={
        "parental_level_of_education": "parental_education",
        "test_preparation_course": "test_prep",
    })
    score_cols = ["math_score", "reading_score", "writing_score"]
    for c in score_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=score_cols)
    df = df[(df[score_cols] >= 0).all(axis=1) & (df[score_cols] <= 100).all(axis=1)]
    df["total_score"] = df[score_cols].sum(axis=1)
    df["average_score"] = df[score_cols].mean(axis=1).round(2)
    df["pass_status"] = np.where((df[score_cols] >= PASS_MARK).all(axis=1), "Pass", "Fail")
    return df


if not os.path.exists(DATA_PATH):
    st.error(
        f"Couldn't find the CSV at:\n\n`{DATA_PATH}`\n\n"
        f"Double-check the file is still there, or update DATA_PATH "
        f"near the top of dashboard.py."
    )
    st.stop()

df = load_data(DATA_PATH)
score_cols = ["math_score", "reading_score", "writing_score"]

# ---------------------------------------------------------------------
# SIDEBAR FILTERS
# ---------------------------------------------------------------------
st.sidebar.header("Filters")

def multiselect_all(label, series):
    options = sorted(series.dropna().unique().tolist())
    return st.sidebar.multiselect(label, options, default=options)

gender_sel = multiselect_all("Gender", df["gender"]) if "gender" in df.columns else None
prep_sel = multiselect_all("Test Preparation", df["test_prep"])
edu_sel = multiselect_all("Parental Education", df["parental_education"]) if "parental_education" in df.columns else None

filtered = df.copy()
if gender_sel is not None:
    filtered = filtered[filtered["gender"].isin(gender_sel)]
filtered = filtered[filtered["test_prep"].isin(prep_sel)]
if edu_sel is not None:
    filtered = filtered[filtered["parental_education"].isin(edu_sel)]

st.sidebar.markdown(f"**Rows after filtering:** {filtered.shape[0]} / {df.shape[0]}")

# ---------------------------------------------------------------------
# HEADER + KPIs
# ---------------------------------------------------------------------
st.title("📊 Student Performance Dashboard")
st.caption("Exploratory analysis of math, reading and writing scores")

k1, k2, k3, k4 = st.columns(4)
p_pass = (filtered["pass_status"] == "Pass").mean() if len(filtered) else 0
k1.metric("Students", f"{filtered.shape[0]}")
k2.metric("Pass rate", f"{p_pass * 100:.1f}%")
k3.metric("Avg. score", f"{filtered['average_score'].mean():.1f}" if len(filtered) else "-")
k4.metric("Avg. total", f"{filtered['total_score'].mean():.1f}" if len(filtered) else "-")

st.divider()

if filtered.empty:
    st.warning("No rows match the current filters.")
    st.stop()

# ---------------------------------------------------------------------
# DISTRIBUTIONS
# ---------------------------------------------------------------------
st.subheader("Score Distributions")
col1, col2 = st.columns(2)

with col1:
    subject = st.selectbox("Subject", ["math_score", "reading_score", "writing_score", "average_score"])
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.histplot(filtered[subject], kde=True, bins=20, color="#4C72B0", ax=ax)
    ax.set_xlabel(subject.replace("_", " ").title())
    ax.set_ylabel("Number of Students")
    st.pyplot(fig)
    plt.close(fig)

with col2:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.boxplot(data=filtered[score_cols].rename(columns={
        "math_score": "Math", "reading_score": "Reading", "writing_score": "Writing"
    }), palette="Set2", ax=ax)
    ax.set_ylabel("Score")
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------------
# VARIANCE / CORRELATION
# ---------------------------------------------------------------------
st.subheader("Variance & Correlation")
col3, col4 = st.columns(2)

with col3:
    variance_table = pd.DataFrame({
        "Subject": ["Math", "Reading", "Writing"],
        "Variance": [filtered[c].var() for c in score_cols],
    })
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(data=variance_table, x="Subject", y="Variance", hue="Subject",
                palette="Blues_d", legend=False, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with col4:
    corr_matrix = filtered[score_cols].corr()
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", vmin=0, vmax=1, fmt=".2f", ax=ax)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------------
# PASS / FAIL + CONDITIONAL PROBABILITY
# ---------------------------------------------------------------------
st.subheader("Pass / Fail & Test Preparation")
col5, col6 = st.columns(2)

with col5:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.countplot(data=filtered, x="pass_status", hue="pass_status",
                  palette="Set1", legend=False, ax=ax)
    ax.set_xlabel("Status")
    ax.set_ylabel("Number of Students")
    st.pyplot(fig)
    plt.close(fig)

with col6:
    prep_group = filtered.groupby("test_prep")["pass_status"].apply(
        lambda s: (s == "Pass").mean()
    ).rename("P(Pass)").reset_index()
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.barplot(data=prep_group, x="test_prep", y="P(Pass)", hue="test_prep",
                palette="viridis", legend=False, ax=ax)
    ax.set_ylim(0, 1)
    st.pyplot(fig)
    plt.close(fig)

# ---------------------------------------------------------------------
# RAW DATA TABLE
# ---------------------------------------------------------------------
st.subheader("Filtered Data")
st.dataframe(filtered, width="stretch")

csv = filtered.to_csv(index=False).encode("utf-8")
st.download_button("Download filtered data as CSV", csv, "filtered_students.csv", "text/csv")