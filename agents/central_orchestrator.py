import sys
from pathlib import Path
from typing import TypedDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.graph import StateGraph, START, END

from agents.prediction_agent import predict_cancellation
from agents.customer_behavior_agent import CustomerBehaviourAgent
from agents.hospitality_recommendation_agent import HospitalityRecommendationAgent


class HotelAgentState(TypedDict, total=False):
    booking: dict
    prediction: dict
    customer_insights: dict
    recommendations: list


def prediction_node(state: HotelAgentState):
    print("\n[1/3] Running Prediction Agent...")
    return {
        "prediction": predict_cancellation(state.get("booking", {}))
    }


def customer_behavior_node(state: HotelAgentState):
    print("[2/3] Running Customer Behaviour Agent...")
    agent = CustomerBehaviourAgent()
    return {"customer_insights": agent.generate_insights()}


def recommendation_node(state: HotelAgentState):
    print("[3/3] Running Hospitality Recommendation Agent...")
    agent = HospitalityRecommendationAgent()
    return {"recommendations": agent.generate_recommendations()}


def build_orchestrator():
    workflow = StateGraph(HotelAgentState)

    workflow.add_node("prediction", prediction_node)
    workflow.add_node("customer_behavior", customer_behavior_node)
    workflow.add_node("recommendations", recommendation_node)

    workflow.add_edge(START, "prediction")
    workflow.add_edge("prediction", "customer_behavior")
    workflow.add_edge("customer_behavior", "recommendations")
    workflow.add_edge("recommendations", END)

    return workflow.compile()


def run_orchestrator(booking=None):
    orchestrator = build_orchestrator()

    initial_state = {
        "booking": booking if booking is not None else {}
    }

    return orchestrator.invoke(initial_state)


if __name__ == "__main__":

    print("=" * 60)
    print("HOTEL INTELLIGENT MULTI-AGENT ORCHESTRATOR")
    print("=" * 60)

    results = run_orchestrator()

    print("\n" + "=" * 60)
    print("FINAL COMBINED AGENT RESULTS")
    print("=" * 60)

    print("\nPREDICTION RESULTS")
    print(results["prediction"])

    print("\nCUSTOMER BEHAVIOUR INSIGHTS")
    for category, details in results["customer_insights"].items():
        print(f"\n{category.replace('_', ' ').title()}:")
        print(details)

    print("\nHOSPITALITY RECOMMENDATIONS")
    for i, item in enumerate(results["recommendations"], 1):
        print(f"\nRecommendation {i}: {item['area']}")
        print("Finding:", item["finding"])
        print("Action:", item["recommendation"])

    print("\n" + "=" * 60)
    print("MULTI-AGENT EXECUTION COMPLETED SUCCESSFULLY!")
    print("=" * 60)
