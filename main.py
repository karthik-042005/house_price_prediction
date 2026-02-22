import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import webbrowser

# 1. Load dataset
df = pd.read_csv("data.csv")
print(df.head())

# 2. Select only numeric features
features = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "waterfront", "view", "condition", "grade",
    "sqft_above", "sqft_basement", "yr_built", "yr_renovated"
]

# Ensure all expected features exist in the dataframe. If any are missing,
# add them with a default value of 0 so the code doesn't raise KeyError.
missing_features = [f for f in features if f not in df.columns]
if missing_features:
    print(f"Warning: missing columns {missing_features}. Filling with 0s.")
    for col in missing_features:
        df[col] = 0

X = df[features]
y = df["price"]

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Evaluate model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("R2 Score:", r2)

# 6. User input for prediction
print("\n--- Predict House Price ---")

# Build prompts for each feature. If a feature was missing from the CSV,
# we use the default value (0) and skip asking the user.
prompts = {
    "bedrooms": "Enter bedrooms: ",
    "bathrooms": "Enter bathrooms: ",
    "sqft_living": "Enter sqft_living: ",
    "sqft_lot": "Enter sqft_lot: ",
    "floors": "Enter floors: ",
    "waterfront": "Enter waterfront (0 or 1): ",
    "view": "Enter view (0-4): ",
    "condition": "Enter condition (1-5): ",
    "grade": "Enter grade: ",
    "sqft_above": "Enter sqft_above: ",
    "sqft_basement": "Enter sqft_basement: ",
    "yr_built": "Enter yr_built: ",
    "yr_renovated": "Enter yr_renovated (0 if none): "
}

input_values = []
for feat in features:
    if feat in missing_features:
        print(f"{feat} not present in dataset; using default 0.")
        input_values.append(0.0)
    else:
        while True:
            try:
                val = float(input(prompts.get(feat, f"Enter {feat}: ")))
                input_values.append(val)
                break
            except ValueError:
                print("Invalid input. Please enter a numeric value.")

prediction = model.predict([input_values])
print("Predicted House Price:", prediction[0])

# 7. Heuristic house-style classifier (returns a style name and an image URL)
def classify_house_style(feat_dict):
    sqft = float(feat_dict.get("sqft_living", 0))
    floors = float(feat_dict.get("floors", 0))
    waterfront = float(feat_dict.get("waterfront", 0))
    bedrooms = float(feat_dict.get("bedrooms", 0))
    grade = float(feat_dict.get("grade", 0))

    # Use Unsplash search pages as fallbacks (these won't 404)
    if waterfront >= 1:
        return (
            "Waterfront House",
            "https://unsplash.com/s/photos/waterfront-house"
        )
    if sqft >= 4000 or grade >= 11:
        return (
            "Mansion",
            "https://unsplash.com/s/photos/mansion-house"
        )
    if sqft < 900 and bedrooms <= 2:
        return (
            "Cottage",
            "https://unsplash.com/s/photos/cottage-house"
        )
    if floors >= 2:
        return (
            "Townhouse",
            "https://unsplash.com/s/photos/townhouse"
        )
    return (
        "Single-Family",
        "https://unsplash.com/s/photos/house"
    )

# Show predicted style and open an example image in the web browser
features_dict = dict(zip(features, input_values))
style, img_url = classify_house_style(features_dict)
print("Predicted House Style:", style)
print("Example image URL:", img_url)
try:
    webbrowser.open(img_url)
except Exception:
    pass