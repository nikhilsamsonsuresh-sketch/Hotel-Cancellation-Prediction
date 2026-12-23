import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score
)

os.makedirs("reports", exist_ok=True)

X_test = pd.read_csv("models/X_test.csv")
y_test = pd.read_csv("models/y_test.csv").squeeze()

model_files = {
    "Logistic Regression": "models/logistic_regression.joblib",
    "Random Forest": "models/random_forest.joblib",
    "XGBoost": "models/xgboost.joblib"
}

models = {}

print("=" * 60)
print("HOTEL CANCELLATION - MODEL EVALUATION")
print("=" * 60)

report_text = []

plt.figure(figsize=(9, 6))

for name, filename in model_files.items():

    model = joblib.load(filename)
    models[name] = model

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    auc_score = roc_auc_score(y_test, probabilities)

    print(f"\n{name}")
    print("-" * 40)
    print(classification_report(y_test, predictions))

    report_text.append(
        f"\n{name}\n"
        + classification_report(y_test, predictions)
        + f"\nROC-AUC: {auc_score:.4f}\n"
    )

    fpr, tpr, thresholds = roc_curve(y_test, probabilities)

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_score:.4f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()
plt.savefig("reports/roc_curve_comparison.png", dpi=300)
plt.close()

print("\nROC curve saved.")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (name, model) in zip(axes, models.items()):
    predictions = model.predict(X_test)
    cm = confusion_matrix(y_test, predictions)

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Not Cancelled", "Cancelled"]
    ).plot(ax=ax, colorbar=False, values_format="d")

    ax.set_title(name)

plt.tight_layout()
plt.savefig("reports/confusion_matrices.png", dpi=300)
plt.close()

print("Confusion matrices saved.")

for name in ["Random Forest", "XGBoost"]:

    model = models[name]

    importance = pd.DataFrame({
        "Feature": X_test.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    ).head(15)

    print(f"\nTOP 15 FEATURES - {name}")
    print(importance.to_string(index=False))

    plt.figure(figsize=(10, 7))

    plt.barh(
        importance["Feature"][::-1],
        importance["Importance"][::-1]
    )

    plt.xlabel("Feature Importance")
    plt.title(f"Top 15 Features - {name}")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"reports/{filename}_feature_importance.png",
        dpi=300
    )

    plt.close()

report_text = "\n".join(report_text)

with open("reports/model_evaluation.txt", "w") as file:
    file.write(report_text)

print("\n" + "=" * 60)
print("MODEL EVALUATION COMPLETED SUCCESSFULLY!")
print("=" * 60)
