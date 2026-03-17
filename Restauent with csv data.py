import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ----------------------------
# Load CSV
# ----------------------------
df = pd.read_csv(
    "C:\\Users\\Hxtreme\\Documents\\resturant project\\sample1.csv",
    encoding="utf-8-sig"
)

# Normalize column names
df.columns = (
    df.columns
    .str.replace('\ufeff', '', regex=False)
    .str.strip()
)

print("Final columns:", df.columns.tolist())

# ----------------------------
# Feature & Target
# ----------------------------
X = df[['Votes', 'Price_Range', 'Online_Delivery', 'Table_Booking']]
y = df['Aggregate_Rating']

# ----------------------------
# Train-Test Split
# ----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ----------------------------
# Train Model
# ----------------------------
model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# ----------------------------
# Predict Ratings (Test Data)
# ----------------------------
y_pred = model.predict(X_test)

# ----------------------------
# Evaluation
# ----------------------------
print("\nModel Evaluation:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# ----------------------------
# SHOW ACTUAL vs PREDICTED RATINGS
# ----------------------------
results = pd.DataFrame({
    'Actual_Rating': y_test.values,
    'Predicted_Rating': y_pred
})

print("\nSample Predicted Restaurant Ratings:")
print(results.head())

# ----------------------------
# PREDICT RATING FOR NEW RESTAURANT
# ----------------------------
new_restaurant = pd.DataFrame({
    'Votes': [220],
    'Price_Range': [2],
    'Online_Delivery': [0],
    'Table_Booking': [0]
})

predicted_rating = model.predict(new_restaurant)

print("\nPredicted Rating for New Restaurant:", round(predicted_rating[0], 2))
