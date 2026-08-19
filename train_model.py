import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

df = pd.read_csv('clean_data.csv')

FEATURES = ['AGE', 'TEMPF', 'PULSE', 'RESPR', 'BPSYS', 'BPDIAS', 'POPCT', 'PAINSCALE']
TARGET = 'IMMEDR'

X = df[FEATURES]
y = df[TARGET]

# Train/test split FIRST - before any imputation, to avoid leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Add missingness indicator columns for features that have NaNs
cols_with_na = X_train.columns[X_train.isna().any()].tolist()
print(f"Columns with missing values: {cols_with_na}")

for col in cols_with_na:
    X_train[f'{col}_missing'] = X_train[col].isna().astype(int)
    X_test[f'{col}_missing'] = X_test[col].isna().astype(int)

# Impute medians - fit on train only
imputer = SimpleImputer(strategy='median')
imputer.fit(X_train[FEATURES])

X_train[FEATURES] = imputer.transform(X_train[FEATURES])
X_test[FEATURES] = imputer.transform(X_test[FEATURES])

# Scale features - logistic regression is sensitive to feature scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train logistic regression - multiclass (weighted to handle class imbalance)
model = LogisticRegression(max_iter=1000, class_weight='balanced')
model.fit(X_train_scaled, y_train)

# Also train an unweighted version for comparison
model_unweighted = LogisticRegression(max_iter=1000)
model_unweighted.fit(X_train_scaled, y_train)
y_pred_unweighted = model_unweighted.predict(X_test_scaled)

# Evaluate
y_pred = model.predict(X_test_scaled)

print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Immediate','Emergent','Urgent','Semi-urgent','Nonurgent']))
print(f"\nConfusion Matrix (rows=true, cols=pred):")
print(confusion_matrix(y_test, y_pred))

# Baseline: always predict the majority class
majority_class = y_train.mode()[0]
baseline_acc = (y_test == majority_class).mean()
print(f"\nMajority-class baseline (always predict '{majority_class}'): {baseline_acc:.3f}")
print(f"Unweighted logistic regression accuracy:                 {accuracy_score(y_test, y_pred_unweighted):.3f}")
print(f"Class-weighted logistic regression accuracy:             {accuracy_score(y_test, y_pred):.3f}")

print(f"\nUnweighted - Classification Report:")
print(classification_report(y_test, y_pred_unweighted, target_names=['Immediate','Emergent','Urgent','Semi-urgent','Nonurgent']))

# Save model artifacts for reuse
import joblib
joblib.dump(model, 'model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(imputer, 'imputer.pkl')
print("\nSaved model.pkl, scaler.pkl, imputer.pkl")
