import pandas as pd
import joblib

MODEL_PATH = "models/best_model.joblib"
ENCODER_PATH = "models/encoder.joblib"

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

defaults = {
    "hotel": "City Hotel",
    "meal": "BB",
    "country": "PRT",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "reserved_room_type": "A",
    "deposit_type": "No Deposit",
    "customer_type": "Transient",
    "arrival_date_month": "July",
    "lead_time": 30,
    "arrival_date_year": 2017,
    "arrival_date_week_number": 28,
    "arrival_date_day_of_month": 15,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "babies": 0,
    "is_repeated_guest": 0,
    "previous_cancellations": 0,
    "previous_bookings_not_canceled": 0,
    "required_car_parking_spaces": 0,
    "total_of_special_requests": 0,
    "adr": 100.0
}


def predict_cancellation(booking):

    data = defaults.copy()
    data.update(booking)

    booking_df = pd.DataFrame([data])

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)
    feature_columns = joblib.load("models/feature_columns.joblib")

    encoded_data = encoder.transform(
        booking_df[categorical_features]
    )

    encoded_columns = encoder.get_feature_names_out(
        categorical_features
    )

    encoded_df = pd.DataFrame(
        encoded_data,
        columns=encoded_columns
    )

    numerical_df = booking_df[numerical_features].reset_index(drop=True)

    final_data = pd.concat(
        [numerical_df, encoded_df],
        axis=1
    )

    final_data = final_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    probability = model.predict_proba(final_data)[0][1]

    if probability < 0.30:
        risk = "Low"
    elif probability < 0.60:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "cancellation_probability": round(float(probability) * 100, 2),
        "risk_level": risk
    }


if __name__ == "__main__":

    sample_booking = {
        "hotel": "City Hotel",
        "lead_time": 180,
        "deposit_type": "No Deposit",
        "market_segment": "Online TA",
        "customer_type": "Transient",
        "total_of_special_requests": 0
    }

    result = predict_cancellation(sample_booking)

    print("=" * 45)
    print("HOTEL CANCELLATION PREDICTION AGENT")
    print("=" * 45)
    print("Cancellation Probability:",
          str(result["cancellation_probability"]) + "%")
    print("Risk Level:", result["risk_level"])
    print("\nPrediction completed successfully!")
