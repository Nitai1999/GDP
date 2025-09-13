
**Expected columns**

- `Country` — country name (string)
- `2020`, `2021`, `2022`, `2023`, `2024`, `2025` — numeric GDP values

> The script treats the year columns as numeric and performs **row-wise imputation** for missing numeric values. The plot y-labels say “GDP (In Trillions)” purely for display; set the label to match your dataset’s units.

---

## What the script does

1. **Imputation (row-wise, numeric only)**  
   For each row, fill `NaN` in numeric year columns with that row’s mean.

2. **Top-10 by year (6 charts)**  
   For each year 2020–2025: select the 10 largest GDP values and plot **Country (x)** vs **GDP (y)**, sorted descending.

3. **% Change 2020 → 2025 (2 charts)**  
   Compute  
   \[
   \text{pct_change} = \frac{2025 - 2020}{2020} \times 100
   \]  
   (safe when `2020 == 0`) and plot **Top 10 increases** and **Bottom 10 declines**.

4. **Linear Regression baseline**  
   - Features `X`: columns `2020..2024`  
   - Target `y`: column `2025`  
   - Pipeline: `SimpleImputer(median)` → `LinearRegression`  
   - Split: `train_test_split(test_size=0.2, random_state=42)`

5. **Metrics (printed)**  
   - `R^2`, `MAE`, `RMSE`, `MAPE`  
   - Coefficients (feature importances for the linear model)

6. **Diagnostics (2 plots)**  
   - Predicted vs Actual (ideal: y=x)  
   - Residuals vs Fitted (checks bias/heteroscedasticity)

---

## Run

```bash
pip install -r requirements.txt
python GDP.py
