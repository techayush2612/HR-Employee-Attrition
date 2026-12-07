
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("HR-Employee-Attrition.csv")

# Convert Attrition into numerical values
df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

# Remove unnecessary columns
X = df.drop(columns=["Attrition", "EmployeeCount", "EmployeeNumber",
                     "Over18", "StandardHours"])
y = df["Attrition"]

# Convert categorical columns into numeric
X = pd.get_dummies(X, drop_first=True)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Apply SMOTE on training data only
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_smote)
X_test_scaled = scaler.transform(X_test)

# Train Logistic Regression
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train_smote)

# Prediction
y_pred = model.predict(X_test_scaled)

# Accuracy and report
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Attrition", "Attrition"]
)

display.plot(cmap="Blues")
plt.title("HR Employee Attrition - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# Save evaluation report
with open("model_accuracy_report.txt", "w") as file:
    file.write("HR EMPLOYEE ATTRITION - MODEL EVALUATION\n\n")
    file.write(f"Model Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(classification_report(y_test, y_pred))

print("\nEvaluation completed successfully!")
print("Report and Confusion Matrix saved.")
