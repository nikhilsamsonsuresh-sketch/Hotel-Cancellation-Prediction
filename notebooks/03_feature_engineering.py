import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("dataset/hotel_bookings_cleaned.csv")

print("Starting feature engineering...")
print("Dataset shape:", df.shape)

target = "is_canceled"

categorical_features = [
    "hotel", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type",
    "deposit_type", "customer_type", "arrival_date_month"
]

numerical_features = [
    "lead_time", "arrival_date_year", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations",
    "previous_bookings_not_canceled", "required_car_parking_spaces",
    "total_of_special_requests", "adr"
]

X = df[categorical_features + numerical_features].copy()
y = df[target].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

X_train_cat = encoder.fit_transform(X_train[categorical_features])
X_test_cat = encoder.transform(X_test[categorical_features])

encoded_columns = encoder.get_feature_names_out(categorical_features)

X_train_encoded = pd.DataFrame(
    X_train_cat, columns=encoded_columns, index=X_train.index
)

X_test_encoded = pd.DataFrame(
    X_test_cat, columns=encoded_columns, index=X_test.index
)

X_train_final = pd.concat(
    [X_train[numerical_features], X_train_encoded], axis=1
)

X_test_final = pd.concat(
    [X_test[numerical_features], X_test_encoded], axis=1
)

X_train_final.to_csv("models/X_train.csv", index=False)
X_test_final.to_csv("models/X_test.csv", index=False)
y_train.to_csv("models/y_train.csv", index=False)
y_test.to_csv("models/y_test.csv", index=False)

joblib.dump(encoder, "models/encoder.joblib")
joblib.dump(numerical_features, "models/numerical_features.joblib")
joblib.dump(X_train_final.columns.tolist(), "models/feature_columns.joblib")

print("\nTRAINING DATA:", X_train_final.shape)
print("TESTING DATA:", X_test_final.shape)
print("Saved encoder and feature information.")

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY!")
