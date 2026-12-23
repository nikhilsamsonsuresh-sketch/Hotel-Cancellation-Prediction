# Hotel Cancellation Prediction and Intelligent Hospitality Management

## Project Overview

An Agentic AI-Based Multi-Agent Framework for Hotel Booking Cancellation Prediction, Customer Behaviour Analysis, and Intelligent Hospitality Management.

This project combines machine learning and multiple AI agents to predict hotel booking cancellations, analyse customer behaviour, and generate actionable recommendations for hotel management.

## Objectives

- Predict the probability of hotel booking cancellations.
- Identify customer segments with high cancellation rates.
- Analyse hotel booking and customer behaviour patterns.
- Generate intelligent hospitality management recommendations.
- Coordinate multiple AI agents using LangGraph.
- Provide an interactive dashboard using Streamlit.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib and Seaborn
- Plotly
- Streamlit
- LangGraph
- Joblib

## Dataset

Hotel Booking Demand Dataset.

- Original records: 119,390
- Cleaned records: 119,209
- Input features: 24
- Encoded model features: 234
- Target variable: is_canceled

## Machine Learning Models

Three machine learning algorithms were trained:

1. Logistic Regression
2. Random Forest
3. XGBoost

Hyperparameter optimization was performed using RandomizedSearchCV.

The tuned Random Forest model was selected as the final prediction model.

### Final Model Performance

| Metric | Tuned Random Forest |
|---|---:|
| Accuracy | 88.65% |
| Precision | 88.36% |
| Recall | 79.90% |
| F1 Score | 83.92% |
| ROC-AUC | 95.32% |

## Multi-Agent Architecture

### 1. Prediction Agent
Uses the trained Random Forest model to estimate booking cancellation probability and classify cancellation risk.

### 2. Customer Behaviour Agent
Analyses:
- Cancellation rates by customer type.
- Cancellation rates by hotel type.
- Repeat and non-repeat customer behaviour.
- Average lead time of cancelled and successful bookings.

### 3. Hospitality Recommendation Agent
Generates recommendations for:
- Customer management.
- Hotel management.
- Booking management.
- Customer retention.
- Deposit policy analysis.

### 4. Central Agent Orchestrator
Uses LangGraph to coordinate the three agents and combine their outputs.

## Streamlit Dashboard

The dashboard provides five sections:

1. Home – Project overview and booking statistics.
2. Cancellation Prediction – Interactive booking cancellation prediction.
3. Customer Analytics – Customer behaviour visualisations.
4. AI Recommendations – Hospitality management recommendations.
5. Multi-Agent System – Combined execution of all three agents.

## Project Structure

```text
Hotel-Cancellation-Prediction/
|
|-- dataset/
|-- notebooks/
|-- models/
|-- agents/
|   |-- prediction_agent.py
|   |-- customer_behavior_agent.py
|   |-- hospitality_recommendation_agent.py
|   |-- central_orchestrator.py
|
|-- dashboard/
|   |-- app.py
|
|-- reports/
|-- main.py
|-- requirements.txt
|-- README.md
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Hotel-Cancellation-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Ensure the dataset and trained model files are available in their respective folders.

## Running the Application

Start the Streamlit dashboard:

```bash
python -m streamlit run dashboard/app.py
```

## Running the Multi-Agent Orchestrator

```bash
python agents/central_orchestrator.py
```

## Project Outcome

The project demonstrates how machine learning and multi-agent AI systems can be combined to support hotel cancellation prediction, customer behaviour analysis, and intelligent hospitality decision-making.

