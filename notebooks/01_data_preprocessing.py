import pandas as pd

df = pd.read_csv("dataset/hotel_bookings.csv")

print("Original dataset:", df.shape)

df["children"] = df["children"].fillna(0)
df["country"] = df["country"].fillna("Unknown")
df["agent"] = df["agent"].fillna(0)

df.drop(columns=["company"], inplace=True)

df.drop(columns=["reservation_status", "reservation_status_date"], inplace=True)

zero_guests = (df["adults"] == 0) & (df["children"] == 0) & (df["babies"] == 0)
negative_adr = df["adr"] < 0

print("\nRemoving zero-guest bookings:", zero_guests.sum())
print("Removing negative ADR records:", negative_adr.sum())

df = df[~zero_guests & ~negative_adr].copy()

df.to_csv("dataset/hotel_bookings_cleaned.csv", index=False)

print("\nFINAL DATASET SHAPE:", df.shape)
print("MISSING VALUES:", df.isnull().sum().sum())
print("CANCELLATION DISTRIBUTION:")
print(df["is_canceled"].value_counts())

print("\nPreprocessing completed successfully!")
