
import pandas as pd

# Load dataset
df = pd.read_csv("HR-Employee-Attrition.csv")

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Dataset shape
print("\nDataset Shape:")
print(df.shape)

# Column names
print("\nColumn Names:")
print(df.columns.tolist())

# Dataset information
print("\nDataset Information:")
df.info()

# Missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Attrition count
print("\nAttrition Count:")
print(df["Attrition"].value_counts())


# Total employees
total_employees = len(df)

# Employees who left the company
employees_left = (df["Attrition"] == "Yes").sum()

# Calculate attrition rate
attrition_rate = (employees_left / total_employees) * 100

print("\n--- Attrition Analysis ---")
print("Total Employees:", total_employees)
print("Employees Left:", employees_left)
print("Attrition Rate:", round(attrition_rate, 2), "%")


# Department-wise total employees
department_total = df.groupby("Department").size()

# Department-wise employees who left
department_left = df[df["Attrition"] == "Yes"].groupby("Department").size()

# Department-wise attrition rate
department_attrition = (department_left / department_total) * 100

print("\n--- Department-wise Attrition Rate ---")
print(department_attrition.round(2))


# Average monthly income by attrition
salary_analysis = df.groupby("Attrition")["MonthlyIncome"].mean()

print("\n--- Average Salary by Attrition ---")
print(salary_analysis.round(2))


import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# 1. Attrition Count
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Attrition")
plt.title("Employee Attrition Count")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.savefig("attrition_count.png")
plt.show()


# 2. Department-wise Attrition
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Department", hue="Attrition")
plt.title("Department-wise Employee Attrition")
plt.xlabel("Department")
plt.ylabel("Number of Employees")
plt.xticks(rotation=15)
plt.savefig("department_attrition.png")
plt.show()


# 3. Salary Comparison
plt.figure(figsize=(7, 5))
sns.boxplot(data=df, x="Attrition", y="MonthlyIncome")
plt.title("Monthly Income vs Attrition")
plt.xlabel("Attrition")
plt.ylabel("Monthly Income")
plt.savefig("salary_attrition.png")
plt.show()



from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create a copy of dataset
ml_df = df.copy()

# Remove columns that are not useful for prediction
ml_df = ml_df.drop(["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"], axis=1)

# Convert categorical columns into numeric values
for column in ml_df.select_dtypes(include="object").columns:
    encoder = LabelEncoder()
    ml_df[column] = encoder.fit_transform(ml_df[column])

# Separate features and target
X = ml_df.drop("Attrition", axis=1)
y = ml_df["Attrition"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


from sklearn.preprocessing import StandardScaler


# Feature Scaling
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Apply SMOTE
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_scaled, y_train
)

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

# Train Logistic Regression
model_smote = LogisticRegression(
    max_iter=5000,
    solver="lbfgs"
)

model_smote.fit(X_train_smote, y_train_smote)

# Prediction
y_pred_smote = model_smote.predict(X_test_scaled)

# Evaluation
print("\n--- Final Model Evaluation ---")

print("Accuracy:",
      round(accuracy_score(y_test, y_pred_smote) * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred_smote))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_smote))


import joblib

# Save trained model
joblib.dump(model_smote, "hr_attrition_model.pkl")

# Save scaler
joblib.dump(scaler, "hr_scaler.pkl")

print("\nModel and Scaler Saved Successfully!")

import shap

# SHAP Analysis

print("\nStarting SHAP Analysis...")

# Create background dataset
background = X_train_scaled[:100]

# Create SHAP explainer
explainer = shap.LinearExplainer(
    model_smote,
    background
)

# Calculate SHAP values
X_test_sample = pd.DataFrame(
    X_test_scaled[:100],
    columns=X.columns
)

shap_values = explainer(X_test_sample)

# SHAP Summary Plot
shap.plots.beeswarm(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Impact Analysis")
plt.tight_layout()
plt.savefig("shap_summary.png", bbox_inches="tight")
plt.show()

# SHAP Feature Importance
shap.plots.bar(
    shap_values,
    max_display=15,
    show=False
)

plt.title("SHAP Feature Importance")
plt.tight_layout()
plt.savefig("shap_importance.png", bbox_inches="tight")
plt.show()

print("\nSHAP Analysis Completed Successfully!")
