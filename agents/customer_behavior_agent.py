import pandas as pd


class CustomerBehaviourAgent:

    def __init__(self):
        self.data = pd.read_csv("dataset/hotel_bookings_cleaned.csv")

    def cancellation_by_customer_type(self):
        result = self.data.groupby("customer_type")["is_canceled"].mean() * 100
        return result.sort_values(ascending=False).round(2).to_dict()

    def cancellation_by_hotel(self):
        result = self.data.groupby("hotel")["is_canceled"].mean() * 100
        return result.sort_values(ascending=False).round(2).to_dict()

    def repeat_customer_analysis(self):
        result = self.data.groupby("is_repeated_guest")["is_canceled"].agg(
            total_bookings="count",
            cancellations="sum",
            cancellation_rate="mean"
        )

        result["cancellation_rate"] *= 100

        return result.round(2).to_dict()

    def lead_time_analysis(self):
        cancelled = self.data[self.data["is_canceled"] == 1]
        not_cancelled = self.data[self.data["is_canceled"] == 0]

        return {
            "cancelled_average_lead_time": round(
                cancelled["lead_time"].mean(), 2
            ),
            "successful_average_lead_time": round(
                not_cancelled["lead_time"].mean(), 2
            )
        }

    def generate_insights(self):

        customer_rates = self.cancellation_by_customer_type()
        hotel_rates = self.cancellation_by_hotel()
        repeat_rates = self.repeat_customer_analysis()
        lead_times = self.lead_time_analysis()

        insights = {
            "customer_type_cancellation_rates": customer_rates,
            "hotel_cancellation_rates": hotel_rates,
            "repeat_customer_analysis": repeat_rates,
            "lead_time_analysis": lead_times
        }

        return insights


if __name__ == "__main__":

    agent = CustomerBehaviourAgent()
    insights = agent.generate_insights()

    print("=" * 55)
    print("CUSTOMER BEHAVIOUR ANALYSIS AGENT")
    print("=" * 55)

    for category, result in insights.items():
        print(f"\n{category.replace('_', ' ').upper()}")
        print("-" * 45)
        print(result)

    print("\nCustomer behaviour analysis completed successfully!")
