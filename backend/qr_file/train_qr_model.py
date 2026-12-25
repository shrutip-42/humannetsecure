import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    ConfusionMatrixDisplay
)


# ============================================================
# 1. LOAD DATASET
# ============================================================

print("=" * 70)
print("QR CODE URL DETECTION MODEL EVALUATION")
print("=" * 70)

data = pd.read_csv("phishing.csv")

print("\nDataset preview:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nMissing values:")
print(data.isnull().sum())

print("\nDataset information:")
data.info()


# ============================================================
# 2. SPLIT FEATURES AND LABEL
# ============================================================

X = data.drop("class", axis=1)
y = data["class"]

print("\nClass distribution:")
print(y.value_counts())


# ============================================================
# 3. FEATURE NAMES
# ============================================================

feature_names = list(X.columns)

print("\nFeatures used by the model:")
for i, feature in enumerate(feature_names, start=1):
    print(f"{i}. {feature}")


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples :", X_test.shape[0])


# ============================================================
# 5. TRAIN RANDOM FOREST
# ============================================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(
    X_train,
    y_train
)

print("Training completed.")


# ============================================================
# 6. PREDICTIONS
# ============================================================

y_pred = model.predict(X_test)

# Probability of the positive/malicious class
y_probability = model.predict_proba(X_test)[:, 1]


# ============================================================
# 7. CALCULATE PERFORMANCE METRICS
# ============================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted"
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted"
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

# ROC-AUC
# This works directly when the QR dataset has binary classes.
try:
    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )
except ValueError:
    roc_auc = None


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred
)


# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("QR CODE URL DETECTION MODEL PERFORMANCE")
print("=" * 70)

print(f"\nAccuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")

if roc_auc is not None:
    print(f"ROC-AUC   : {roc_auc:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred
    )
)


# ============================================================
# 10. SAVE MODEL
# ============================================================

with open(
    "qr_model.pkl",
    "wb"
) as file:

    pickle.dump(
        model,
        file
    )

print("\nModel saved successfully as:")
print("qr_model.pkl")


# ============================================================
# 11. FEATURE IMPORTANCE
# ============================================================

importance = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)


print("\nFeature Importance:")
print(
    importance_df.sort_values(
        by="Importance",
        ascending=False
    )
)


# ============================================================
# 12. CREATE MAIN REPORT IMAGE
# ============================================================

fig = plt.figure(
    figsize=(14, 10)
)

fig.suptitle(
    "QR Code URL Detection Model - Random Forest",
    fontsize=20,
    fontweight="bold"
)


# ------------------------------------------------------------
# TOP LEFT: PERFORMANCE METRICS
# ------------------------------------------------------------

ax1 = plt.subplot2grid(
    (2, 2),
    (0, 0)
)

ax1.axis("off")

if roc_auc is not None:
    roc_text = f"{roc_auc:.4f}"
else:
    roc_text = "N/A"

metrics_text = (
    f"MODEL PERFORMANCE\n\n"
    f"Accuracy     : {accuracy * 100:.2f}%\n"
    f"Precision    : {precision * 100:.2f}%\n"
    f"Recall       : {recall * 100:.2f}%\n"
    f"F1 Score     : {f1 * 100:.2f}%\n"
    f"ROC-AUC      : {roc_text}\n\n"
    f"Training Samples : {len(X_train)}\n"
    f"Testing Samples  : {len(X_test)}\n"
    f"Trees             : 100"
)

ax1.text(
    0.05,
    0.95,
    metrics_text,
    transform=ax1.transAxes,
    fontsize=15,
    verticalalignment="top",
    bbox=dict(
        boxstyle="round,pad=0.7",
        facecolor="white",
        edgecolor="black"
    )
)


# ------------------------------------------------------------
# TOP RIGHT: CONFUSION MATRIX
# ------------------------------------------------------------

ax2 = plt.subplot2grid(
    (2, 2),
    (0, 1)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    ax=ax2,
    values_format="d"
)

ax2.set_title(
    "Confusion Matrix",
    fontsize=15,
    fontweight="bold"
)


# ------------------------------------------------------------
# BOTTOM: FEATURE IMPORTANCE
# ------------------------------------------------------------

ax3 = plt.subplot2grid(
    (2, 2),
    (1, 0),
    colspan=2
)

ax3.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax3.set_title(
    "Random Forest Feature Importance",
    fontsize=15,
    fontweight="bold"
)

ax3.set_xlabel(
    "Importance"
)

ax3.set_ylabel(
    "QR URL Feature"
)


# ============================================================
# 13. SAVE MAIN REPORT IMAGE
# ============================================================

plt.tight_layout(
    rect=[0, 0, 1, 0.95]
)

plt.savefig(
    "qr_model_results.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nMain report image saved as:")
print("qr_model_results.png")


# ============================================================
# 14. SAVE CONFUSION MATRIX SEPARATELY
# ============================================================

fig_cm, ax_cm = plt.subplots(
    figsize=(7, 6)
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    ax=ax_cm,
    values_format="d"
)

ax_cm.set_title(
    "QR Code URL Detection - Confusion Matrix",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "qr_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig_cm)

print("Confusion matrix saved as:")
print("qr_confusion_matrix.png")


# ============================================================
# 15. SAVE FEATURE IMPORTANCE SEPARATELY
# ============================================================

fig_fi, ax_fi = plt.subplots(
    figsize=(10, 7)
)

ax_fi.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax_fi.set_title(
    "QR Code URL Detection - Feature Importance",
    fontsize=16,
    fontweight="bold"
)

ax_fi.set_xlabel(
    "Importance"
)

ax_fi.set_ylabel(
    "Feature"
)

plt.tight_layout()

plt.savefig(
    "qr_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig_fi)

print("Feature importance saved as:")
print("qr_feature_importance.png")


# ============================================================
# 16. FINAL MESSAGE
# ============================================================

print("\n")
print("=" * 70)
print("ALL QR MODEL RESULTS GENERATED SUCCESSFULLY")
print("=" * 70)