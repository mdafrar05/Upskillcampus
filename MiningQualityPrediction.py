import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# -------------------------
# 1. Load Cleaned Dataset
# -------------------------
df = pd.read_excel("Cleaned_Mining_Dataset.xlsx")
print("Dataset shape:", df.shape)

# -------------------------
# 2. Features & Target
# -------------------------
target_column = "% Silica Concentrate"
X = df.drop(columns=[target_column, 'date'], errors='ignore')
y = df[target_column]

# -------------------------
# 3. Train-Test Split
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# 4. Define Random Forest
# -------------------------
rf_model = RandomForestRegressor(random_state=42)

# Hyperparameter Grid
param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, None],
    'min_samples_split': [2, 5, 10]
}

# -------------------------
# 5. GridSearchCV (safe mode with 1 core)
# -------------------------
print("\n🔍 Performing GridSearchCV for RandomForest...")
grid_search = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid,
    cv=3,
    scoring='r2',
    n_jobs=1,   #  Prevent memory crash
    verbose=2
)

grid_search.fit(X_train, y_train)

best_rf = grid_search.best_estimator_
print("\n Best Parameters:", grid_search.best_params_)

# -------------------------
# 6. Evaluate Random Forest
# -------------------------
y_pred_rf = best_rf.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_rf)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2 = r2_score(y_test, y_pred_rf)

print("\n Random Forest Performance:")
print(f"MAE  : {mae:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"R²   : {r2:.4f}")

# -------------------------
# 7. Baseline Model: Linear Regression
# -------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)
y_pred_lr = lr_model.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)

print("\n Linear Regression Performance:")
print(f"MAE  : {mae_lr:.4f}")
print(f"RMSE : {rmse_lr:.4f}")
print(f"R²   : {r2_lr:.4f}")

# -------------------------
# 8. Save Results
# -------------------------
results_df = pd.DataFrame({
    "Model": ["Random Forest (Tuned)", "Linear Regression"],
    "MAE": [mae, mae_lr],
    "RMSE": [rmse, rmse_lr],
    "R²": [r2, r2_lr]
})

results_df.to_excel("Week4_Model_Comparison.xlsx", index=False)
print("\n Results saved to Week4_Model_Comparison.xlsx")

# -------------------------
# 9. Visualization
# -------------------------
plt.figure(figsize=(8, 5))
plt.bar(results_df["Model"], results_df["R²"], color=['green', 'blue'])
plt.title("Model R² Score Comparison")
plt.ylabel("R² Score")
plt.tight_layout()
plt.savefig("Week4_Model_Comparison.png")
plt.show()

# -------------------------
# 10. Save Tuned RF Model
# -------------------------
joblib.dump(best_rf, "random_forest_tuned.pkl")
print("\n Tuned Random Forest model saved as random_forest_tuned.pkl")
