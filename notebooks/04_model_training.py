import pandas as pd
import joblib
import time

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from xgboost import XGBClassifier

print("=" * 55)
print("HOTEL CANCELLATION - MODEL TRAINING")
print("=" * 55)

X_train = pd.read_csv("models/X_train.csv")
X_test = pd.read_csv("models/X_test.csv")

y_train = pd.read_csv("models/y_train.csv").squeeze()
y_test = pd.read_csv("models/y_test.csv").squeeze()

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )
}

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")
    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "Training Time (seconds)": round(training_time, 2)
    })

    trained_models[name] = model

    filename = name.lower().replace(" ", "_") + ".joblib"
    joblib.dump(model, f"models/{filename}")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print(f"Training time: {training_time:.2f} seconds")

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))

comparison = pd.DataFrame(results)
comparison = comparison.sort_values(by="ROC AUC", ascending=False)

comparison.to_csv("models/model_comparison.csv", index=False)

best_name = comparison.iloc[0]["Model"]
best_model = trained_models[best_name]

joblib.dump(best_model, "models/best_model.joblib")

print("\n" + "=" * 55)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 55)
print(comparison.to_string(index=False))

print(f"\nBEST MODEL: {best_name}")
print("Saved as: models/best_model.joblib")
print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
