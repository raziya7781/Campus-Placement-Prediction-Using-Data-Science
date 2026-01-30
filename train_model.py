import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load Data
try:
    df = pd.read_csv('placement_data.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: placement_data.csv not found. Please run generate_data.py first.")
    exit()

# Exploratory Data Analysis (EDA)
print("\n--- Dataset Info ---")
print(df.info())
print("\n--- Basic Statistics ---")
print(df.describe())

# Check for imbalances
print("\n--- Class Distribution ---")
print(df['Placed'].value_counts())

# Visualization
plt.figure(figsize=(10, 6))
sns.pairplot(df, hue='Placed', diag_kind='kde')
plt.savefig('pairplot.png')
print("\nSaved pairplot.png")

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix')
plt.savefig('correlation_matrix.png')
print("Saved correlation_matrix.png")

# Data Splitting
X = df.drop('Placed', axis=1)
y = df['Placed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training: Logistic Regression
log_reg = LogisticRegression()
log_reg.fit(X_train, y_train)
y_pred_log = log_reg.predict(X_test)

print("\n--- Logistic Regression Results ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_log):.4f}")
print(classification_report(y_test, y_pred_log))

# Model Training: Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\n--- Random Forest Results ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(classification_report(y_test, y_pred_rf))

# Feature Importance
feature_importances = pd.Series(rf_model.feature_importances_, index=X.columns)
feature_importances.sort_values(ascending=False).plot(kind='barh')
plt.title('Feature Importance (Random Forest)')
plt.savefig('feature_importance.png')
print("Saved feature_importance.png")

print("\nProject ran successfully. Check generated PNG files for visualizations.")
