"""
Comprehensive Exploratory Data Analysis (EDA) Script
Reusable for any CSV dataset with minimal modification.
Run in VS Code (or any Python environment).
"""

# =============================================================================
# 1. IMPORT LIBRARIES
# =============================================================================
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# =============================================================================
# 2. LOAD DATASET
# =============================================================================
FILE_PATH = "googleplaystore.csv"  # Replace with actual file path if needed

try:
    df = pd.read_csv(FILE_PATH)
    print(f"[INFO] Dataset loaded successfully with shape: {df.shape}")
except FileNotFoundError:
    raise FileNotFoundError(f"[ERROR] File not found: {FILE_PATH}")
except Exception as e:
    raise Exception(f"[ERROR] Failed to load dataset: {e}")

# Target column for class imbalance analysis (set to None if not applicable)
TARGET_COLUMN = "Type"  # Change to any column name in df.columns, or set to None to skip

# =============================================================================
# 3. DATASET OVERVIEW
# =============================================================================
print("\n" + "=" * 80)
print("DATASET OVERVIEW")
print("=" * 80)

print("\n--- Head ---")
print(df.head())

print("\n--- Tail ---")
print(df.tail())

print("\n--- Shape ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n--- Columns ---")
print(df.columns.tolist())

print("\n--- Info ---")
df.info()

# =============================================================================
# 4. DATA TYPES INSPECTION
# =============================================================================
print("\n" + "=" * 80)
print("DATA TYPES")
print("=" * 80)
print(df.dtypes)

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

print(f"\nNumeric columns ({len(numeric_cols)}): {numeric_cols}")
print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")

# =============================================================================
# 5. SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 80)
print("SUMMARY STATISTICS")
print("=" * 80)

print("\n--- Numeric Summary ---")
if numeric_cols:
    print(df[numeric_cols].describe().T)
else:
    print("No numeric columns found.")

print("\n--- Categorical Summary ---")
if categorical_cols:
    print(df[categorical_cols].describe().T)
else:
    print("No categorical columns found.")

# =============================================================================
# 6. MISSING VALUE ANALYSIS AND VISUALIZATION
# =============================================================================
print("\n" + "=" * 80)
print("MISSING VALUE ANALYSIS")
print("=" * 80)

missing_count = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({"Missing_Count": missing_count, "Missing_Percent": missing_percent})
missing_df = missing_df[missing_df["Missing_Count"] > 0].sort_values("Missing_Percent", ascending=False)
print(missing_df)

if not missing_df.empty:
    plt.figure(figsize=(10, 6))
    sns.barplot(x=missing_df.index, y="Missing_Percent", data=missing_df)
    plt.xticks(rotation=90)
    plt.title("Missing Values Percentage by Column")
    plt.ylabel("Percentage (%)")
    plt.tight_layout()
    plt.show()

else:
    print("No missing values detected.")

# Remove rows containing any missing values (after checking/visualizing above)
rows_before_na = df.shape[0]
df = df.dropna().reset_index(drop=True)
print(f"\n[INFO] Removed {rows_before_na - df.shape[0]} rows containing missing values. New shape: {df.shape}")

# =============================================================================
# 7. DUPLICATE DETECTION AND REMOVAL
# =============================================================================
print("\n" + "=" * 80)
print("DUPLICATE DETECTION")
print("=" * 80)

duplicate_count = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicate_count}")

if duplicate_count > 0:
    df_before = df.shape[0]
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed {df_before - df.shape[0]} duplicate rows. New shape: {df.shape}")
else:
    print("No duplicate rows found.")

# =============================================================================
# 8. UNIQUE VALUES PER COLUMN
# =============================================================================
print("\n" + "=" * 80)
print("UNIQUE VALUES PER COLUMN")
print("=" * 80)

unique_counts = df.nunique().sort_values(ascending=False)
print(unique_counts)

# =============================================================================
# 9. CATEGORICAL FEATURE ANALYSIS
# =============================================================================
print("\n" + "=" * 80)
print("CATEGORICAL FEATURE ANALYSIS")
print("=" * 80)

for col in categorical_cols:
    try:
        print(f"\n--- Value counts for '{col}' (Top 10) ---")
        print(df[col].value_counts().head(10))
    except Exception as e:
        print(f"[WARNING] Could not analyze column '{col}': {e}")

# Count plots for categorical variables (limit to columns with reasonable cardinality)
for col in categorical_cols:
    try:
        if df[col].nunique() <= 30:
            plt.figure(figsize=(10, 6))
            order = df[col].value_counts().index
            sns.countplot(y=col, data=df, order=order, palette="viridis")
            plt.title(f"Count Plot: {col}")
            plt.tight_layout()
            plt.show()
        else:
            print(f"[INFO] Skipping count plot for '{col}' (too many unique categories: {df[col].nunique()})")
    except Exception as e:
        print(f"[WARNING] Could not plot column '{col}': {e}")

# =============================================================================
# 10. NUMERICAL FEATURE ANALYSIS
# =============================================================================
print("\n" + "=" * 80)
print("NUMERICAL FEATURE ANALYSIS")
print("=" * 80)

for col in numeric_cols:
    try:
        print(f"\n--- Statistics for '{col}' ---")
        print(df[col].describe())
    except Exception as e:
        print(f"[WARNING] Could not analyze column '{col}': {e}")

# =============================================================================
# 11. DISTRIBUTION PLOTS (HISTOGRAMS, KDE)
# =============================================================================
print("\n" + "=" * 80)
print("DISTRIBUTION PLOTS")
print("=" * 80)

for col in numeric_cols:
    try:
        plt.figure(figsize=(10, 6))
        sns.histplot(df[col].dropna(), kde=True, bins=30, color="steelblue")
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not plot distribution for '{col}': {e}")

# =============================================================================
# 12. BOXPLOTS FOR OUTLIER DETECTION
# =============================================================================
print("\n" + "=" * 80)
print("BOXPLOTS FOR OUTLIER DETECTION")
print("=" * 80)

for col in numeric_cols:
    try:
        plt.figure(figsize=(10, 4))
        sns.boxplot(x=df[col], color="orange")
        plt.title(f"Boxplot of {col}")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not create boxplot for '{col}': {e}")

# =============================================================================
# 13. CORRELATION MATRIX WITH HEATMAP
# =============================================================================
print("\n" + "=" * 80)
print("CORRELATION MATRIX")
print("=" * 80)

if len(numeric_cols) >= 2:
    try:
        corr_matrix = df[numeric_cols].corr()
        print(corr_matrix)

        plt.figure(figsize=(12, 8))
        sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
        plt.title("Correlation Heatmap")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not generate correlation heatmap: {e}")
else:
    print("Not enough numeric columns for correlation analysis.")

# =============================================================================
# 14. PAIRPLOTS (WHEN FEASIBLE)
# =============================================================================
print("\n" + "=" * 80)
print("PAIRPLOTS")
print("=" * 80)

MAX_PAIRPLOT_COLS = 6  # Limit for performance/readability

if 2 <= len(numeric_cols) <= MAX_PAIRPLOT_COLS:
    try:
        sns.pairplot(df[numeric_cols].dropna())
        plt.suptitle("Pairplot of Numeric Features", y=1.02)
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not generate pairplot: {e}")
elif len(numeric_cols) > MAX_PAIRPLOT_COLS:
    print(f"[INFO] Skipping pairplot: too many numeric columns ({len(numeric_cols)} > {MAX_PAIRPLOT_COLS}).")
    print("[INFO] Generating pairplot on a subset of columns instead.")
    try:
        subset_cols = numeric_cols[:MAX_PAIRPLOT_COLS]
        sns.pairplot(df[subset_cols].dropna())
        plt.suptitle("Pairplot of Numeric Features (Subset)", y=1.02)
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not generate pairplot subset: {e}")
else:
    print("Not enough numeric columns for a pairplot.")

# =============================================================================
# 15. SKEWNESS AND KURTOSIS
# =============================================================================
print("\n" + "=" * 80)
print("SKEWNESS AND KURTOSIS")
print("=" * 80)

skew_kurt = pd.DataFrame({
    "Skewness": df[numeric_cols].skew(),
    "Kurtosis": df[numeric_cols].kurt()
})
print(skew_kurt)

# =============================================================================
# 16. OUTLIER DETECTION (IQR AND Z-SCORE METHODS)
# =============================================================================
print("\n" + "=" * 80)
print("OUTLIER DETECTION")
print("=" * 80)

outlier_summary = {}

for col in numeric_cols:
    try:
        # IQR Method
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        iqr_outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]

        # Z-Score Method
        col_data = df[col].dropna()
        z_scores = np.abs(stats.zscore(col_data)) if len(col_data) > 0 else np.array([])
        z_outliers = col_data[z_scores > 3] if len(z_scores) > 0 else pd.Series(dtype=float)

        outlier_summary[col] = {
            "IQR_Outlier_Count": iqr_outliers.shape[0],
            "ZScore_Outlier_Count": z_outliers.shape[0]
        }
    except Exception as e:
        print(f"[WARNING] Could not compute outliers for '{col}': {e}")

outlier_df = pd.DataFrame(outlier_summary).T
print(outlier_df)

# --- Remove outliers from the dataset using the IQR method (applied to all numeric columns) ---
rows_before_outliers = df.shape[0]

for col in numeric_cols:
    try:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower_bound) & (df[col] <= upper_bound)]
    except Exception as e:
        print(f"[WARNING] Could not remove outliers for '{col}': {e}")

df = df.reset_index(drop=True)
print(f"\n[INFO] Removed {rows_before_outliers - df.shape[0]} outlier rows using IQR method. New shape: {df.shape}")

# --- Re-plot distributions and boxplots after outlier removal ---
print("\n--- Distribution Plots (After Outlier Removal) ---")
for col in numeric_cols:
    try:
        plt.figure(figsize=(10, 6))
        sns.histplot(df[col].dropna(), kde=True, bins=30, color="seagreen")
        plt.title(f"Distribution of {col} (After Outlier Removal)")
        plt.xlabel(col)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not plot distribution for '{col}': {e}")

print("\n--- Boxplots (After Outlier Removal) ---")
for col in numeric_cols:
    try:
        plt.figure(figsize=(10, 4))
        sns.boxplot(x=df[col], color="mediumseagreen")
        plt.title(f"Boxplot of {col} (After Outlier Removal)")
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not create boxplot for '{col}': {e}")

# =============================================================================
# 17. FEATURE RELATIONSHIP VISUALIZATIONS
# =============================================================================
print("\n" + "=" * 80)
print("FEATURE RELATIONSHIP VISUALIZATIONS")
print("=" * 80)

# Scatter plots between numeric column pairs (limited to first few combinations)
if len(numeric_cols) >= 2:
    try:
        pairs = [(numeric_cols[i], numeric_cols[j])
                 for i in range(len(numeric_cols))
                 for j in range(i + 1, len(numeric_cols))]
        for x_col, y_col in pairs[:5]:  # limit number of plots
            plt.figure(figsize=(8, 6))
            sns.scatterplot(x=df[x_col], y=df[y_col], alpha=0.6)
            plt.title(f"Scatter Plot: {x_col} vs {y_col}")
            plt.tight_layout()
            plt.show()
    except Exception as e:
        print(f"[WARNING] Could not create scatter plots: {e}")

# Violin plots (numeric vs categorical, if categorical cardinality is low)
if numeric_cols and categorical_cols:
    try:
        for cat_col in categorical_cols:
            if df[cat_col].nunique() <= 10:
                for num_col in numeric_cols[:3]:  # limit combinations
                    plt.figure(figsize=(10, 6))
                    sns.violinplot(x=cat_col, y=num_col, data=df)
                    plt.title(f"Violin Plot: {num_col} by {cat_col}")
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    plt.show()
                break  # only first suitable categorical column to limit output
    except Exception as e:
        print(f"[WARNING] Could not create violin plots: {e}")

# =============================================================================
# 18. BASIC FEATURE ENGINEERING CHECKS
# =============================================================================
print("\n" + "=" * 80)
print("BASIC FEATURE ENGINEERING CHECKS")
print("=" * 80)

# Check for constant columns
constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
print(f"Constant columns: {constant_cols}")

# Check for high-cardinality categorical columns
high_cardinality_cols = [col for col in categorical_cols if df[col].nunique() > 0.5 * len(df)]
print(f"High-cardinality categorical columns: {high_cardinality_cols}")

# Check for potential date columns
potential_date_cols = [col for col in df.columns if "date" in col.lower() or "time" in col.lower()]
print(f"Potential date/time columns: {potential_date_cols}")

# =============================================================================
# 19. DATA QUALITY CHECKS
# =============================================================================
print("\n" + "=" * 80)
print("DATA QUALITY CHECKS")
print("=" * 80)

print(f"Total rows: {df.shape[0]}")
print(f"Total columns: {df.shape[1]}")
print(f"Total missing values: {df.isnull().sum().sum()}")
print(f"Total duplicate rows (post-cleaning): {df.duplicated().sum()}")
print(f"Columns with all missing values: {[col for col in df.columns if df[col].isnull().all()]}")
print(f"Columns with a single unique value: {constant_cols}")

# =============================================================================
# 20. MEMORY USAGE
# =============================================================================
print("\n" + "=" * 80)
print("MEMORY USAGE")
print("=" * 80)

memory_usage = df.memory_usage(deep=True)
print(memory_usage)
print(f"\nTotal memory usage: {memory_usage.sum() / 1024 ** 2:.2f} MB")

# =============================================================================
# 21. CLASS IMBALANCE VISUALIZATION (IF TARGET COLUMN EXISTS)
# =============================================================================
print("\n" + "=" * 80)
print("CLASS IMBALANCE ANALYSIS")
print("=" * 80)

if TARGET_COLUMN and TARGET_COLUMN in df.columns:
    try:
        print(df[TARGET_COLUMN].value_counts(normalize=True) * 100)
        plt.figure(figsize=(10, 6))
        sns.countplot(x=TARGET_COLUMN, data=df, order=df[TARGET_COLUMN].value_counts().index)
        plt.title(f"Class Distribution: {TARGET_COLUMN}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[WARNING] Could not analyze target column '{TARGET_COLUMN}': {e}")
else:
    print("No target column specified or column not found in dataset. Skipping class imbalance check.")

# =============================================================================
# 22. OPTIONAL STATISTICAL TESTS
# =============================================================================
print("\n" + "=" * 80)
print("OPTIONAL STATISTICAL TESTS")
print("=" * 80)

# Shapiro-Wilk normality test for numeric columns (sample if dataset is large)
for col in numeric_cols:
    try:
        col_data = df[col].dropna()
        sample = col_data.sample(min(5000, len(col_data)), random_state=42) if len(col_data) > 0 else col_data
        if len(sample) >= 3:
            stat, p_value = stats.shapiro(sample)
            print(f"Shapiro-Wilk test for '{col}': stat={stat:.4f}, p-value={p_value:.4f}")
    except Exception as e:
        print(f"[WARNING] Could not run normality test for '{col}': {e}")

# Chi-square test of independence between categorical columns (first two, if available)
if len(categorical_cols) >= 2:
    try:
        col1, col2 = categorical_cols[0], categorical_cols[1]
        contingency_table = pd.crosstab(df[col1], df[col2])
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
        print(f"\nChi-Square test between '{col1}' and '{col2}': chi2={chi2:.4f}, p-value={p_value:.4f}")
    except Exception as e:
        print(f"[WARNING] Could not run chi-square test: {e}")

print("\n" + "=" * 80)
print("EDA SCRIPT COMPLETED")
print("=" * 80)