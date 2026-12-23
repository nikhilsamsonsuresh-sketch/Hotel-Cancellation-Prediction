import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("dataset/hotel_bookings_cleaned.csv")

hotel_analysis = df.groupby("hotel")["is_canceled"].agg(
    total_bookings="count",
    cancellations="sum",
    cancellation_rate="mean"
)

hotel_analysis["cancellation_rate"] *= 100

print("HOTEL CANCELLATION ANALYSIS")
print(hotel_analysis)

plt.figure(figsize=(8, 5))
sns.barplot(
    x=hotel_analysis.index,
    y=hotel_analysis["cancellation_rate"]
)

plt.title("Cancellation Rate by Hotel Type")
plt.xlabel("Hotel Type")
plt.ylabel("Cancellation Rate (%)")
plt.tight_layout()
plt.savefig("reports/hotel_cancellation_rate.png", dpi=300)
plt.show()

print("\nCANCELLATION ANALYSIS BY DISTRIBUTION CHANNEL")

channel_analysis = df.groupby("distribution_channel")["is_canceled"].agg(
    total_bookings="count",
    cancellations="sum",
    cancellation_rate="mean"
)

channel_analysis["cancellation_rate"] *= 100

print(channel_analysis.sort_values("cancellation_rate", ascending=False))

plt.figure(figsize=(9, 5))
sns.barplot(
    x=channel_analysis.index,
    y=channel_analysis["cancellation_rate"]
)

plt.title("Cancellation Rate by Distribution Channel")
plt.xlabel("Distribution Channel")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/channel_cancellation_rate.png", dpi=300)
plt.show()

print("\nCANCELLATION ANALYSIS BY CUSTOMER TYPE")

customer_analysis = df.groupby("customer_type")["is_canceled"].agg(
    total_bookings="count",
    cancellations="sum",
    cancellation_rate="mean"
)

customer_analysis["cancellation_rate"] *= 100

print(customer_analysis.sort_values("cancellation_rate", ascending=False))

plt.figure(figsize=(9, 5))
sns.barplot(
    x=customer_analysis.index,
    y=customer_analysis["cancellation_rate"]
)

plt.title("Cancellation Rate by Customer Type")
plt.xlabel("Customer Type")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("reports/customer_cancellation_rate.png", dpi=300)
plt.show()

print("\nCANCELLATION ANALYSIS BY LEAD TIME")

df["lead_time_group"] = pd.cut(
    df["lead_time"],
    bins=[-1, 30, 90, 180, 365, float("inf")],
    labels=["0-30 days", "31-90 days", "91-180 days",
            "181-365 days", "Above 365 days"]
)

lead_analysis = df.groupby("lead_time_group", observed=False)["is_canceled"].agg(
    total_bookings="count",
    cancellations="sum",
    cancellation_rate="mean"
)

lead_analysis["cancellation_rate"] *= 100

print(lead_analysis)

plt.figure(figsize=(9, 5))
sns.barplot(
    x=lead_analysis.index,
    y=lead_analysis["cancellation_rate"]
)

plt.title("Cancellation Rate by Booking Lead Time")
plt.xlabel("Booking Lead Time")
plt.ylabel("Cancellation Rate (%)")
plt.tight_layout()
plt.savefig("reports/lead_time_cancellation_rate.png", dpi=300)
plt.show()

print("\nCANCELLATION ANALYSIS BY DEPOSIT TYPE")

deposit_analysis = df.groupby("deposit_type")["is_canceled"].agg(
    total_bookings="count",
    cancellations="sum",
    cancellation_rate="mean"
)

deposit_analysis["cancellation_rate"] *= 100

print(deposit_analysis.sort_values("cancellation_rate", ascending=False))

plt.figure(figsize=(8, 5))
sns.barplot(
    x=deposit_analysis.index,
    y=deposit_analysis["cancellation_rate"]
)

plt.title("Cancellation Rate by Deposit Type")
plt.xlabel("Deposit Type")
plt.ylabel("Cancellation Rate (%)")
plt.tight_layout()
plt.savefig("reports/deposit_cancellation_rate.png", dpi=300)
plt.show()

print("\nMONTHLY CANCELLATION ANALYSIS")

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

df["arrival_date_month"] = pd.Categorical(
    df["arrival_date_month"],
    categories=month_order,
    ordered=True
)

monthly_analysis = df.groupby(
    "arrival_date_month", observed=False
)["is_canceled"].agg(
    total_bookings="count",
    cancellations="sum",
    cancellation_rate="mean"
)

monthly_analysis["cancellation_rate"] *= 100

print(monthly_analysis)

plt.figure(figsize=(11, 5))
sns.lineplot(
    x=monthly_analysis.index,
    y=monthly_analysis["cancellation_rate"],
    marker="o"
)

plt.title("Monthly Hotel Cancellation Trends")
plt.xlabel("Arrival Month")
plt.ylabel("Cancellation Rate (%)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/monthly_cancellation_trends.png", dpi=300)
plt.show()

print("\n" + "=" * 55)
print("HOTEL BOOKING EXPLORATORY ANALYSIS SUMMARY")
print("=" * 55)

print("\n1. HOTEL TYPE")
print(hotel_analysis)

print("\n2. DISTRIBUTION CHANNEL")
print(channel_analysis)

print("\n3. CUSTOMER TYPE")
print(customer_analysis)

print("\n4. LEAD TIME")
print(lead_analysis)

print("\n5. DEPOSIT TYPE")
print(deposit_analysis)

print("\n6. MONTHLY CANCELLATION")
print(monthly_analysis)

print("\nEDA COMPLETED SUCCESSFULLY.")
