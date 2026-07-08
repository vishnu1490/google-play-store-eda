# Google Play Store Dataset — Exploratory Data Analysis

Comprehensive EDA on `googleplaystore.csv` (10,841 apps × 13 columns), covering data quality checks, missing value handling, outlier removal, and distribution/relationship visualizations.

## 📁 Dataset

| Property | Value |
|---|---|
| Rows | 10,841 |
| Columns | 13 |
| Numeric columns | `Rating` |
| Categorical columns | `App`, `Category`, `Reviews`, `Size`, `Installs`, `Type`, `Price`, `Content Rating`, `Genres`, `Last Updated`, `Current Ver`, `Android Ver` |
| Rows after cleaning (nulls + outliers removed) | 8,392 |

## 🛠️ Tech Stack

`pandas` · `numpy` · `matplotlib` · `seaborn` · `scipy`

## ▶️ How to Run

```bash
pip install pandas numpy matplotlib seaborn scipy
python eda_script.py
```

Update `FILE_PATH` in the script to point to your local copy of `googleplaystore.csv`.

## 📊 EDA Workflow

1. Dataset overview (head/tail/shape/info)
2. Data type inspection
3. Summary statistics
4. Missing value analysis + removal
5. Duplicate detection + removal
6. Unique value counts per column
7. Categorical feature analysis (value counts, count plots)
8. Numerical feature analysis (distribution, boxplots)
9. Correlation matrix & pairplots *(skipped here — only one numeric column)*
10. Skewness & kurtosis
11. Outlier detection (IQR + Z-score) and removal
12. Post-cleaning re-plots
13. Feature relationships (scatter/violin plots)
14. Class imbalance check (`Type` column)
15. Statistical tests (Shapiro-Wilk, Chi-square)

## 🖼️ Visualizations

### Missing Values
Percentage of missing data per column before cleaning.

![Missing Values](images/01_missing_values_percentage_by_column.png)

### Categorical Feature Distributions

**Installs**
![Installs Count Plot](images/02_count_plot_installs.png)

**Type (Free vs Paid)**
![Type Count Plot](images/03_count_plot_type.png)

**Content Rating**
![Content Rating Count Plot](images/04_count_plot_content_rating.png)

### Rating Distribution — Before Outlier Removal

![Rating Distribution](images/05_distribution_of_rating.png)
![Rating Boxplot](images/06_boxplot_of_rating.png)

### Rating Distribution — After Outlier Removal (IQR Method)

![Rating Distribution After Outlier Removal](images/07_distribution_of_rating_after_outlier_removal.png)
![Rating Boxplot After Outlier Removal](images/08_boxplot_of_rating_after_outlier_removal.png)

### Feature Relationship — Rating by Type

![Violin Plot Rating by Type](images/09_violin_plot_rating_by_type.png)

### Class Imbalance — Type Column

Free apps (~93%) heavily outnumber Paid apps (~7%).

![Class Distribution Type](images/10_class_distribution_type.png)

## 📂 Repository Structure

```
.
├── google-play-store.py
├── googleplaystore.csv
├── README.md
└── images/
    ├── 01_missing_values_percentage_by_column.png
    ├── 02_count_plot_installs.png
    ├── 03_count_plot_type.png
    ├── 04_count_plot_content_rating.png
    ├── 05_distribution_of_rating.png
    ├── 06_boxplot_of_rating.png
    ├── 07_distribution_of_rating_after_outlier_removal.png
    ├── 08_boxplot_of_rating_after_outlier_removal.png
    ├── 09_violin_plot_rating_by_type.png
    └── 10_class_distribution_type.png
```
