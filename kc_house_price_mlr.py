# ML LIFECYCLE - HOUSE PRICE PREDICTION (Multiple Linear Regression)
# Dataset: King County, USA house sales (real transaction data, Kaggle)
# DATA COLLECTION -> INDEPENDENT/DEPENDENT VARS -> TRAIN TEST SPLIT
# -> MODEL TRAINING -> PREDICTION -> EVALUATION -> VISUALIZATION

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---------- DATA COLLECTION ----------
df = pd.read_csv("https://raw.githubusercontent.com/codewithchirag18/House-Sale-Analysis-EDA-Regression-Python/master/data/kc_house_data_NaN.csv")

print("--- Dataset Head ---")
print(df.head(), "\n")

print("--- Dataset Info ---")
df.info()
print("\n")

# ---------- HANDLE MISSING VALUES ----------
# 'bedrooms' and 'bathrooms' have a small number of missing values
# (13 and 10 out of 21,613 rows). We fill them with the column mean
# rather than dropping rows, since it's such a tiny fraction.
print("--- Missing Values Before Cleaning ---")
print(df[["bedrooms", "bathrooms"]].isnull().sum(), "\n")

df["bedrooms"] = df["bedrooms"].fillna(df["bedrooms"].mean())
df["bathrooms"] = df["bathrooms"].fillna(df["bathrooms"].mean())

# ---------- INDEPENDENT (X) AND DEPENDENT (y) VARIABLES ----------
# Chosen features are all numeric and have real correlation with price
# (checked via df.corr()['price'] beforehand). 'sqft_basement' is left
# out on purpose since sqft_living = sqft_above + sqft_basement, and
# including all three would cause multicollinearity.
features = ["bedrooms", "bathrooms", "sqft_living", "floors",
            "waterfront", "view", "condition", "grade"]

X = df[features]
y = df["price"]

# ---------- TRAIN TEST SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- MODEL TRAINING ----------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------- MODEL PREDICTION ----------
y_pred = model.predict(X_test)

# ---------- MODEL EVALUATION ----------
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.4f}\n")

print("Model intercept:", model.intercept_)
print("Model coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: {coef:.2f}")

# Ask the user for each feature the model was trained on, in the SAME
# order as `features`, then predict the price for that combination.
print("\n--- Enter House Details to Predict Price ---")
 
new_bedrooms = float(input("Number of bedrooms: "))
new_bathrooms = float(input("Number of bathrooms: "))
new_sqft_living = float(input("Living area (sqft): "))
new_floors = float(input("Number of floors: "))
new_waterfront = float(input("Waterfront view? (0 = No, 1 = Yes): "))
new_view = float(input("View quality rating (0 to 4): "))
new_condition = float(input("Overall condition rating (1 to 5): "))
new_grade = float(input("Construction/design grade (1 to 13): "))
 
# Must be given as a 2-D structure (one row, one column per feature),
# in the exact same column order the model was trained on. Wrapping it
# in a DataFrame with matching column names avoids a harmless sklearn
# warning about missing feature names.
new_data = pd.DataFrame([[new_bedrooms, new_bathrooms, new_sqft_living, new_floors,
                           new_waterfront, new_view, new_condition, new_grade]],
                         columns=features)
 
predicted_price = model.predict(new_data)
 
print(f"\nPredicted House Price: ${predicted_price[0]:,.2f}")

# ---------- VISUALIZATION ----------
# Actual vs Predicted price
plt.figure(figsize=(10, 6))
sns.regplot(x=y_test, y=y_pred, scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs. Predicted House Price")
plt.grid(True)
plt.savefig("kc_actual_vs_predicted.png", dpi=120, bbox_inches="tight")
plt.show()

# Residuals vs Predicted price
residuals = y_test - y_pred

plt.figure(figsize=(10, 6))
plt.scatter(y_pred, residuals, alpha=0.3)
plt.axhline(y=0, color="red", linestyle="--")
plt.xlabel("Predicted Price")
plt.ylabel("Residuals")
plt.title("Residuals vs. Predicted Price")
plt.grid(True)
plt.savefig("kc_residuals_vs_predicted.png", dpi=120, bbox_inches="tight")
plt.show()


