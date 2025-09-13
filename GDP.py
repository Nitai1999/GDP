"""
GDP 2020–2025: EDA, Top-10 charts, percent-change highlights, and a simple
linear regression baseline to predict 2025 from 2020 to 2024.

Pipeline (read-only; no in-place unit conversions):
1) Load CSV
2) Row-wise imputation for numeric columns (fill NaNs with the row mean)
3) Top-10 GDP bar charts for each year
4) Percent change (2020 → 2025): best/worst 10 countries + plots
5) Linear Regression (with median imputation) to predict 2025
6) Metrics + diagnostic plots (Predicted vs Actual, Residuals vs Fitted)
"""

import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
import os

# a single place for all figures
PLOT_DIR = "outputs/plots"
os.makedirs(PLOT_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
df = pd.read_csv('Data/2020-2025.csv')

# ---------------------------------------------------------------------
# Row-wise imputation for numeric columns
# - Compute the mean per row (across numeric year columns)
# - Fill NaNs in each numeric row with that row's mean
# ---------------------------------------------------------------------
numeric_cols = df.select_dtypes(include=[np.number])          # numeric-only frame (years)
row_means = numeric_cols.mean(axis=1)                         # row-wise mean (ignores NaNs)
df[numeric_cols.columns] = numeric_cols.apply(                # fill NaNs per row from row_means
    lambda row: row.fillna(row_means[row.name]), axis=1
)

# ---------------------------------------------------------------------
# 10 Largest GDP countries for each year (no unit conversion here)
# ---------------------------------------------------------------------
best_2020 = df.nlargest(10, "2020")
best_2021 = df.nlargest(10, "2021")
best_2022 = df.nlargest(10, "2022")
best_2023 = df.nlargest(10, "2023")
best_2024 = df.nlargest(10, "2024")
best_2025 = df.nlargest(10, "2025")

def plot_top10(top_df: pd.DataFrame, year: int):
    """
    Plot a bar chart of the Top-10 GDP countries for a given year.

    Parameters
    ----------
    top_df : pd.DataFrame
        DataFrame already filtered to Top-10 by the target year.
    year : int
        Year to plot (column name is cast to string).
    """
    col = str(year)
    d = top_df[['Country', col]].copy()
    d[col] = pd.to_numeric(d[col], errors='coerce')
    d = d.dropna().sort_values(col, ascending=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(d['Country'], d[col])
    ax.set_title(f"Top 10 GDP — {year}")
    ax.set_xlabel("Country")
    ax.set_ylabel("GDP (In Trillions)")
    ax.tick_params(axis='x', rotation=45)
    fig.tight_layout()

    # save + close
    fig.savefig(f"{PLOT_DIR}/top10_gdp_{year}.png", dpi=200)
    plt.close(fig)

# Render Top-10 charts for all years
plot_top10(best_2020, 2020)
plot_top10(best_2021, 2021)
plot_top10(best_2022, 2022)
plot_top10(best_2023, 2023)
plot_top10(best_2024, 2024)
plot_top10(best_2025, 2025)

# ---------------------------------------------------------------------
# Percent change 2020 → 2025 and Top/Bottom 10 leaderboards
# pct_change = ((2025 - 2020) / 2020) * 100  (safe for 2020==0)
# ---------------------------------------------------------------------
df["pct_change"] = np.where(
    df["2020"].eq(0),        # avoids divide-by-zero
    np.nan,
    (df["2025"] - df["2020"]) / df["2020"] * 100
)
change = df[["Country", "pct_change"]].dropna()

best_change  = change.nlargest(10, "pct_change").sort_values("pct_change", ascending=False)
worst_change = change.nsmallest(10, "pct_change").sort_values("pct_change", ascending=True)

# Top 10 increases (percent)
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(best_change["Country"], best_change["pct_change"])
ax.set_title("Top 10 GDP % Change (2020 → 2025)")
ax.set_xlabel("Country")
ax.set_ylabel("Percent change")
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.tick_params(axis='x', rotation=45)
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/pct_change_top10_2020_2025.png", dpi=200)
plt.close(fig)

# Bottom 10 declines (percent)
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(worst_change["Country"], worst_change["pct_change"])
ax.set_title("Bottom 10 GDP % Change (2020 → 2025)")
ax.set_xlabel("Country")
ax.set_ylabel("Percent change")
ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
ax.tick_params(axis='x', rotation=45)
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/pct_change_bottom10_2020_2025.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------
# Linear Regression baseline to predict 2025 from 2020 to 2024
# - Median imputation in a pipeline (LinearRegression cannot take NaNs)
# ---------------------------------------------------------------------
X = df[['2020', '2021', '2022', '2023', '2024']]
y = df['2025']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# Model: SimpleImputer(median) → LinearRegression
pipe = make_pipeline(SimpleImputer(strategy='median'), LinearRegression())
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

# ---------------------------------------------------------------------
# Metrics (absolute and relative error + fit quality)
# ---------------------------------------------------------------------
r2   = r2_score(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)
rmse = math.sqrt(mean_squared_error(y_test, y_pred))        # RMSE in target units
mape = np.mean(np.abs((y_test - y_pred) / y_test.replace(0, np.nan))) * 100

print(f"R^2:   {r2:.3f}")
print(f"MAE:   {mae:,.2f}")
print(f"RMSE:  {rmse:,.2f}")
print(f"MAPE:  {mape:.2f}%")

# Coefficients (relative influence for a linear model)
lr = pipe.named_steps['linearregression']
coef_series = pd.Series(lr.coef_, index=X.columns).sort_values(ascending=False)
print("\nCoefficients (bigger magnitude = stronger influence):")
print(coef_series)

# ---------------------------------------------------------------------
# Diagnostics
# - Predicted vs Actual: ideal points lie on y=x
# - Residuals vs Fitted: check bias/heteroscedasticity
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, y_pred, alpha=0.7)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
ax.plot(lims, lims, 'k--', linewidth=1)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel('Actual 2025 GDP')
ax.set_ylabel('Predicted 2025 GDP')
ax.set_title('Predicted vs Actual')
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/predicted_vs_actual.png", dpi=200)
plt.close(fig)

resid = y_test - y_pred
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(y_pred, resid, alpha=0.7)
ax.axhline(0, color='k', linestyle='--', linewidth=1)
ax.set_xlabel('Fitted (Predicted)')
ax.set_ylabel('Residuals (Actual - Predicted)')
ax.set_title('Residuals vs Fitted')
fig.tight_layout()
fig.savefig(f"{PLOT_DIR}/residuals_vs_fitted.png", dpi=200)
plt.close(fig)

