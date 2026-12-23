import pandas as pd
import joblib
import time

from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from xgboost import XGBClassifier

print("=" * 60)
print("HOTEL CANCELLATION - HYPERPARAMETER OPTIMIZATION")
print("=" * 60)

X_train = pd.read_csv("models/X_train.csv")
X_test = pd.read_csv("models/X_test.csv")

y_train = pd.read_csv("models/y_train.csv").squeeze()
y_test = pd.read_csv("models/y_test.csv").squeeze()

search_spaces = {
    "Random Forest": {
        "model": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "n_estimators": [150, 200, 300],
            "max_depth": [12, 20, None],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", 0.7]
        }
    },

    "XGBoost": {
        "model": XGBClassifier(
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
            tree_method="hist"
        ),
        "params": {
            "n_estimators": [200, 300, 400],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "reg_lambda": [1, 5]
        }
    }
}

results = []

for name, config in search_spaces.items():

    print(f"\nOptimizing {name}...")
    start = time.time()

    search = RandomizedSearchCV(
        estimator=config["model"],
        param_distributions=config["params"],
        n_iter=6,
        scoring="roc_auc",
        cv=3,
        random_state=42,
        n_jobs=1,
        verbose=1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

    results.append({
        "Model": name,
        "CV ROC-AUC": search.best_score_,
        "Test Accuracy": accuracy_score(y_test, predictions),
        "Test Precision": precision_score(y_test, predictions),
        "Test Recall": recall_score(y_test, predictions),
        "Test F1": f1_score(y_test, predictions),
        "Test ROC-AUC": roc_auc_score(y_test, probabilities),
        "Optimization Time": round(time.time() - start, 2)
    })

    filename = name.lower().replace(" ", "_")
    joblib.dump(best_model, f"models/{filename}_tuned.joblib")

    print("\nBest parameters:")
    print(search.best_params_)
    print(f"Best cross-validation ROC-AUC: {search.best_score_:.4f}")

comparison = pd.DataFrame(results)
comparison = comparison.sort_values(
    by="Test ROC-AUC",
    ascending=False
)

comparison.to_csv("models/tuned_model_comparison.csv", index=False)

print("\n" + "=" * 60)
print("TUNED MODEL COMPARISON")
print("=" * 60)
print(comparison.to_string(index=False))

best_name = comparison.iloc[0]["Model"]
best_filename = best_name.lower().replace(" ", "_")

best_model = joblib.load(f"models/{best_filename}_tuned.joblib")
joblib.dump(best_model, "models/best_model.joblib")

print(f"\nBEST TUNED MODEL: {best_name}")
print("Updated models/best_model.joblib")
print("\nOPTIMIZATION COMPLETED SUCCESSFULLY!")
