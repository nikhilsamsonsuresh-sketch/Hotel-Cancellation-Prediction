import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents.prediction_agent import (
    predict_cancellation, defaults,
    categorical_features, numerical_features
)
from agents.customer_behavior_agent import CustomerBehaviourAgent
from agents.hospitality_recommendation_agent import HospitalityRecommendationAgent
from agents.central_orchestrator import run_orchestrator

DATA_PATH = ROOT / "dataset" / "hotel_bookings_cleaned.csv"

st.set_page_config(
    page_title="Hotel Intelligence System",
    page_icon="🏨",
    layout="wide"
)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_data
def get_customer_insights():
    agent = CustomerBehaviourAgent()
    return agent.generate_insights()

data = load_data()

st.title("🏨 Hotel Intelligence System")
st.subheader("AI-Powered Hotel Cancellation Prediction and Management")

st.write(
    "An agentic AI-based system for predicting booking cancellations, "
    "analysing customer behaviour and generating intelligent hospitality recommendations."
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Home",
        "Cancellation Prediction",
        "Customer Analytics",
        "AI Recommendations",
        "Multi-Agent System"
    ]
)

if page == "Home":

    st.header("Project Overview")

    st.write(
        "This platform combines machine learning and multiple AI agents "
        "to help hotels understand cancellation patterns and make better decisions."
    )

    col1, col2, col3, col4 = st.columns(4)

    total = len(data)
    cancelled = int(data["is_canceled"].sum())
    not_cancelled = total - cancelled
    cancellation_rate = cancelled / total * 100

    col1.metric("Total Bookings", f"{total:,}")
    col2.metric("Cancelled Bookings", f"{cancelled:,}")
    col3.metric("Successful Bookings", f"{not_cancelled:,}")
    col4.metric("Cancellation Rate", f"{cancellation_rate:.2f}%")

    st.header("Booking Cancellation Distribution")

    chart_data = pd.DataFrame({
        "Booking Status": ["Not Cancelled", "Cancelled"],
        "Bookings": [not_cancelled, cancelled]
    }).set_index("Booking Status")

    st.bar_chart(chart_data)

    st.header("Our Intelligent Agents")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Prediction Agent")
        st.write("Predicts the probability and risk level of booking cancellations.")

    with col2:
        st.subheader("Customer Behaviour Agent")
        st.write("Analyses customer segments and identifies cancellation patterns.")

    with col3:
        st.subheader("Hospitality Recommendation Agent")
        st.write("Generates actionable recommendations for hotel management.")

    st.success("Multi-Agent Framework: Implemented using LangGraph.")


elif page == "Cancellation Prediction":

    st.header("Hotel Booking Cancellation Prediction")

    st.write(
        "Enter the booking details below. Our trained Random Forest model "
        "will estimate the probability of cancellation."
    )

    with st.form("prediction_form"):

        st.subheader("Booking Information")

        col1, col2, col3 = st.columns(3)
        booking = {}

        for index, feature in enumerate(categorical_features):

            options = sorted(data[feature].dropna().unique().tolist())
            default_value = defaults[feature]

            default_index = (
                options.index(default_value)
                if default_value in options else 0
            )

            with [col1, col2, col3][index % 3]:
                booking[feature] = st.selectbox(
                    feature.replace("_", " ").title(),
                    options,
                    index=default_index
                )

        st.subheader("Numerical Booking Details")

        for index, feature in enumerate(numerical_features):

            default_value = defaults[feature]

            with [col1, col2, col3][index % 3]:

                if feature == "adr":
                    booking[feature] = st.number_input(
                        "Average Daily Rate (ADR)",
                        min_value=0.0,
                        value=float(default_value),
                        step=10.0
                    )

                elif feature == "is_repeated_guest":
                    booking[feature] = st.selectbox(
                        "Repeated Guest",
                        [0, 1],
                        index=int(default_value),
                        format_func=lambda x: "Yes" if x == 1 else "No"
                    )

                else:
                    booking[feature] = st.number_input(
                        feature.replace("_", " ").title(),
                        min_value=0,
                        value=int(default_value),
                        step=1
                    )

        submitted = st.form_submit_button(
            "Predict Cancellation",
            use_container_width=True
        )

    if submitted:

        try:
            result = predict_cancellation(booking)

            st.divider()
            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Cancellation Probability",
                f"{result['cancellation_probability']}%"
            )

            col2.metric(
                "Cancellation Risk",
                result["risk_level"]
            )

            if result["risk_level"] == "High":
                st.error("High cancellation risk. Consider proactive customer engagement.")

            elif result["risk_level"] == "Medium":
                st.warning("Moderate cancellation risk. Monitor this booking.")

            else:
                st.success("Low cancellation risk.")

        except Exception as e:
            st.error(f"Prediction failed: {e}")


elif page == "Customer Analytics":

    st.header("Customer Behaviour and Booking Analytics")

    st.write(
        "Insights generated by the Customer Behaviour Agent "
        "using the hotel booking dataset."
    )

    insights = get_customer_insights()

    st.subheader("1. Cancellation Rate by Customer Type")

    customer_data = pd.DataFrame(
        list(insights["customer_type_cancellation_rates"].items()),
        columns=["Customer Type", "Cancellation Rate"]
    )

    fig1 = px.bar(
        customer_data,
        x="Customer Type",
        y="Cancellation Rate",
        text="Cancellation Rate",
        title="Customer Type vs Cancellation Rate",
        labels={"Cancellation Rate": "Cancellation Rate (%)"}
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.info(
        "Transient customers have the highest cancellation rate, "
        "at 40.79%."
    )

    st.divider()

    st.subheader("2. Cancellation Rate by Hotel Type")

    hotel_data = pd.DataFrame(
        list(insights["hotel_cancellation_rates"].items()),
        columns=["Hotel Type", "Cancellation Rate"]
    )

    fig2 = px.bar(
        hotel_data,
        x="Hotel Type",
        y="Cancellation Rate",
        text="Cancellation Rate",
        title="Hotel Type vs Cancellation Rate",
        labels={"Cancellation Rate": "Cancellation Rate (%)"}
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.info(
        "City Hotel has a higher cancellation rate than Resort Hotel."
    )

    st.divider()

    st.subheader("3. Repeat Customer Analysis")

    repeat_data = insights["repeat_customer_analysis"]

    repeat_df = pd.DataFrame({
        "Customer Category": ["Non-repeat Customers", "Repeat Customers"],
        "Total Bookings": [
            repeat_data["total_bookings"][0],
            repeat_data["total_bookings"][1]
        ],
        "Cancellations": [
            repeat_data["cancellations"][0],
            repeat_data["cancellations"][1]
        ],
        "Cancellation Rate": [
            repeat_data["cancellation_rate"][0],
            repeat_data["cancellation_rate"][1]
        ]
    })

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Non-repeat Customer Cancellation",
            f"{repeat_data['cancellation_rate'][0]:.2f}%"
        )

    with col2:
        st.metric(
            "Repeat Customer Cancellation",
            f"{repeat_data['cancellation_rate'][1]:.2f}%"
        )

    fig3 = px.bar(
        repeat_df,
        x="Customer Category",
        y="Cancellation Rate",
        text="Cancellation Rate",
        title="Repeat vs Non-repeat Customer Cancellation",
        labels={"Cancellation Rate": "Cancellation Rate (%)"}
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.dataframe(repeat_df, use_container_width=True, hide_index=True)

    st.info(
        "Repeat customers have a substantially lower cancellation rate "
        "than non-repeat customers."
    )

    st.divider()

    st.subheader("4. Average Booking Lead Time Analysis")

    lead_data = insights["lead_time_analysis"]

    lead_df = pd.DataFrame({
        "Booking Status": ["Cancelled", "Not Cancelled"],
        "Average Lead Time (Days)": [
            lead_data["cancelled_average_lead_time"],
            lead_data["successful_average_lead_time"]
        ]
    })

    fig4 = px.bar(
        lead_df,
        x="Booking Status",
        y="Average Lead Time (Days)",
        text="Average Lead Time (Days)",
        title="Average Lead Time by Booking Status"
    )

    st.plotly_chart(fig4, use_container_width=True)

    st.info(
        f"Cancelled bookings have an average lead time of "
        f"{lead_data['cancelled_average_lead_time']:.2f} days, "
        f"compared with "
        f"{lead_data['successful_average_lead_time']:.2f} days "
        f"for bookings that were not cancelled."
    )

    st.success("Customer Behaviour Analysis completed successfully!")


elif page == "AI Recommendations":

    st.header("AI Hospitality Recommendations")

    st.write(
        "Actionable recommendations generated by the Hospitality "
        "Recommendation Agent using observed booking patterns."
    )

    agent = HospitalityRecommendationAgent()
    recommendations = agent.generate_recommendations()

    for i, item in enumerate(recommendations, 1):

        with st.container(border=True):

            st.subheader(f"Recommendation {i}: {item['area']}")
            st.markdown(f"**Finding:** {item['finding']}")
            st.markdown(f"**Recommended Action:** {item['recommendation']}")

    st.success("Hospitality recommendations generated successfully!")


elif page == "Multi-Agent System":

    st.header("Intelligent Multi-Agent System")

    st.write(
        "Execute the Prediction Agent, Customer Behaviour Agent and "
        "Hospitality Recommendation Agent together using LangGraph."
    )

    st.subheader("Agent Workflow")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("1. Prediction Agent")

    with col2:
        st.info("2. Customer Behaviour Agent")

    with col3:
        st.info("3. Hospitality Recommendation Agent")

    if st.button("Run Multi-Agent Analysis", use_container_width=True):

        try:
            with st.spinner("Executing all three AI agents..."):

                results = run_orchestrator()

            st.success("All three agents executed successfully!")

            st.divider()
            st.subheader("1. Cancellation Prediction")

            prediction = results["prediction"]

            col1, col2 = st.columns(2)

            col1.metric(
                "Cancellation Probability",
                f"{prediction['cancellation_probability']}%"
            )

            col2.metric(
                "Risk Level",
                prediction["risk_level"]
            )

            st.divider()
            st.subheader("2. Customer Behaviour Insights")

            insights = results["customer_insights"]

            for category, details in insights.items():

                with st.expander(category.replace("_", " ").title()):
                    st.json(details)

            st.divider()
            st.subheader("3. Hospitality Recommendations")

            for i, item in enumerate(results["recommendations"], 1):

                with st.container(border=True):
                    st.markdown(f"**Recommendation {i}: {item['area']}**")
                    st.markdown(f"**Finding:** {item['finding']}")
                    st.markdown(f"**Action:** {item['recommendation']}")

            st.success("Multi-Agent Analysis completed successfully!")

        except Exception as e:
            st.error(f"Multi-Agent execution failed: {e}")

