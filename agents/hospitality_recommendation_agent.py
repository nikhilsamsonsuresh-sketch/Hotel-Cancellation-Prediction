import pandas as pd

class HospitalityRecommendationAgent:

    def __init__(self):
        self.data = pd.read_csv("dataset/hotel_bookings_cleaned.csv")

    def generate_recommendations(self):

        recommendations = []

        customer_rates = self.data.groupby("customer_type")["is_canceled"].mean() * 100
        highest_customer = customer_rates.idxmax()

        recommendations.append({
            "area": "Customer Management",
            "finding": f"{highest_customer} customers have the highest cancellation rate of {customer_rates.max():.2f}%.",
            "recommendation": "Use personalised reminders, flexible booking options and targeted retention offers for high-cancellation customer segments."
        })

        hotel_rates = self.data.groupby("hotel")["is_canceled"].mean() * 100
        highest_hotel = hotel_rates.idxmax()

        recommendations.append({
            "area": "Hotel Management",
            "finding": f"{highest_hotel} has the highest cancellation rate of {hotel_rates.max():.2f}%.",
            "recommendation": "Prioritise cancellation monitoring and customer engagement strategies at this hotel."
        })

        lead_time_rates = self.data.copy()
        lead_time_rates["lead_time_group"] = pd.cut(
            lead_time_rates["lead_time"],
            bins=[-1, 30, 90, 180, 365, float("inf")],
            labels=["0-30 days", "31-90 days", "91-180 days", "181-365 days", "Above 365 days"]
        )

        lead_rates = lead_time_rates.groupby(
            "lead_time_group", observed=True
        )["is_canceled"].mean() * 100

        highest_lead_group = lead_rates.idxmax()

        recommendations.append({
            "area": "Booking Management",
            "finding": f"Bookings made {highest_lead_group} in advance have the highest cancellation rate of {lead_rates.max():.2f}%.",
            "recommendation": "Send timely booking confirmations and reminders, and monitor long-lead-time reservations."
        })

        repeat_rates = self.data.groupby("is_repeated_guest")["is_canceled"].mean() * 100

        recommendations.append({
            "area": "Customer Retention",
            "finding": f"Repeat customers have a cancellation rate of {repeat_rates.get(1, 0):.2f}%, compared with {repeat_rates.get(0, 0):.2f}% for non-repeat customers.",
            "recommendation": "Develop loyalty programmes and personalised benefits to encourage repeat bookings."
        })

        deposit_rates = self.data.groupby("deposit_type")["is_canceled"].mean() * 100
        highest_deposit = deposit_rates.idxmax()

        recommendations.append({
            "area": "Deposit Policy Analysis",
            "finding": f"The {highest_deposit} category has the highest observed cancellation rate of {deposit_rates.max():.2f}%.",
            "recommendation": "Review deposit policies and booking conditions to understand this pattern before changing payment requirements."
        })

        return recommendations


if __name__ == "__main__":

    agent = HospitalityRecommendationAgent()
    recommendations = agent.generate_recommendations()

    print("=" * 60)
    print("HOSPITALITY RECOMMENDATION AGENT")
    print("=" * 60)

    for i, item in enumerate(recommendations, 1):
        print(f"\nRECOMMENDATION {i}: {item['area']}")
        print("-" * 50)
        print("Finding:", item["finding"])
        print("Action:", item["recommendation"])

    print("\nHospitality recommendations generated successfully!")
