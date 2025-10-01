import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt

df = pd.read_csv('car data.csv')

#  Data Exploration 
print("--- Head of the Dataset ---")
print(df.head())
print("\n")



#  column 
df = df.drop('Car_Name', axis=1)

# One-Hot Encoding
df_encoded = pd.get_dummies(df, drop_first=True)

print("--- Encoded Data Features ---")
print(df_encoded.head())
print(f"\nShape after encoding: {df_encoded.shape}")
# Separate features (X) and target (y)
X = df_encoded.drop('Selling_Price', axis=1)
y = df_encoded['Selling_Price']

# Splitting data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#  Random Forest Regressor
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)

# Train the model
rf_model.fit(X_train, y_train)

print(f"\nX_train shape: {X_train.shape}")
print(f"X_test shape: {X_test.shape}")
# Make predictions on the test set
y_pred = rf_model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("--- Model Evaluation (Used Car Price Prediction) ---")
print(f"Mean Absolute Error (MAE): {mae:.2f} (Average prediction error in lakhs/units)")
print(f"R-squared (R² Score): {r2:.4f} (Closer to 1.0 is better)")

# Visualization: Actual vs Predicted Selling Price 
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue')
plt.xlabel('Actual Selling Price')
plt.ylabel('Predicted Selling Price')
plt.title('Actual vs Predicted Selling Price')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.tight_layout()
plt.show()