
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load Dataset
df = pd.read_csv("housing.csv")

print("HOUSE PRICE PREDICTION SYSTEM")
print("----------------------------")

# Display Dataset
print("\nDataset:")
print(df.head())

# Handle Missing Values
df["Area"] = df["Area"].fillna(df["Area"].median())
df["Bedrooms"] = df["Bedrooms"].fillna(df["Bedrooms"].median())
df["Bathrooms"] = df["Bathrooms"].fillna(df["Bathrooms"].median())
df["Location"] = df["Location"].fillna("Unknown")

df = df.dropna(subset=["Price"])

# Convert Location into Numerical Features
df = pd.get_dummies(df, columns=["Location"], dtype=int)

# Separate Features and Target
X = df.drop("Price", axis=1)
y = df["Price"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict Test Data
predictions = model.predict(X_test)

# Evaluate Model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Save Model and Feature Names
joblib.dump(
    {"model": model, "features": X.columns.tolist()},
    "house_price_model.pkl"
)

print("\nModel Saved Successfully!")
