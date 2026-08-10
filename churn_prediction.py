"""
Task 4 — Customer Churn Prediction
Dataset: telecom_customer_churn.csv
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)

warnings.filterwarnings('ignore')

# -----------------------------------------------------------------
# 0. Paths
# -----------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_PATH   = os.path.join(PROJECT_DIR, 'Datasets', 'telecom_customer_churn.csv')
OUT_DIR     = os.path.join(PROJECT_DIR, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------
# 1. Load dataset
# -----------------------------------------------------------------
print("=" * 60)
print("TASK 4 -- CUSTOMER CHURN PREDICTION")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n[1] Dataset loaded: {os.path.basename(DATA_PATH)}")
print(f"    Rows: {df.shape[0]}  |  Columns: {df.shape[1]}")

# -----------------------------------------------------------------
# 2. Basic exploration
# -----------------------------------------------------------------
print("\n[2] Target column: 'Customer Status'")
print(f"    Value counts:\n{df['Customer Status'].value_counts().to_string()}")

# -----------------------------------------------------------------
# 3. Create binary target  (Churned=1, Stayed/Joined=0)
# -----------------------------------------------------------------
df['Churn'] = (df['Customer Status'] == 'Churned').astype(int)
print(f"\n[3] Binary target 'Churn' created:")
print(f"    Churned (1): {df['Churn'].sum()}  |  Not Churned (0): {(df['Churn'] == 0).sum()}")

# -----------------------------------------------------------------
# 4. Drop leakage / non-informative columns
# -----------------------------------------------------------------
LEAKAGE_COLS = ['Customer Status', 'Churn Category', 'Churn Reason',
                'Customer ID', 'City', 'Zip Code', 'Latitude', 'Longitude']
df.drop(columns=LEAKAGE_COLS, inplace=True)

# -----------------------------------------------------------------
# 5. Feature engineering
# -----------------------------------------------------------------
print("\n[5] Feature engineering ...")

# 5a. Average revenue per month
df['Avg Revenue Per Month'] = df['Total Revenue'] / (df['Tenure in Months'] + 1)

# 5b. Charge per GB downloaded
df['Charge Per GB'] = df['Monthly Charge'] / (df['Avg Monthly GB Download'].replace(0, np.nan) + 1)

# 5c. Count of active add-on services
service_cols = ['Online Security', 'Online Backup', 'Device Protection Plan',
                'Premium Tech Support', 'Streaming TV', 'Streaming Movies', 'Streaming Music']
for col in service_cols:
    df[col + '_flag'] = df[col].apply(lambda x: 1 if x == 'Yes' else 0)
df['Service Count'] = df[[c + '_flag' for c in service_cols]].sum(axis=1)
df.drop(columns=[c + '_flag' for c in service_cols], inplace=True)

# 5d. Long-distance user flag
df['Has Long Distance'] = (df['Avg Monthly Long Distance Charges'].fillna(0) > 0).astype(int)

print("    New features: Avg Revenue Per Month, Charge Per GB, Service Count, Has Long Distance")

# -----------------------------------------------------------------
# 6. Separate features and target
# -----------------------------------------------------------------
TARGET = 'Churn'
X = df.drop(columns=[TARGET])
y = df[TARGET]

num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(include=['object']).columns.tolist()

print(f"\n[6] Features: {X.shape[1]} total")
print(f"    Numerical ({len(num_cols)}): {num_cols}")
print(f"    Categorical ({len(cat_cols)}): {cat_cols}")

# -----------------------------------------------------------------
# 7. Train/test split
# -----------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n[7] Train size: {X_train.shape[0]}  |  Test size: {X_test.shape[0]}")

# -----------------------------------------------------------------
# 8. Preprocessing pipeline
# -----------------------------------------------------------------
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

cat_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer([
    ('num', num_pipeline, num_cols),
    ('cat', cat_pipeline, cat_cols)
])

# -----------------------------------------------------------------
# 9. Define models
# -----------------------------------------------------------------
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=100, random_state=42)
}

# -----------------------------------------------------------------
# 10. Cross-validation model selection
# -----------------------------------------------------------------
print("\n[9-10] Cross-Validation (Stratified 5-Fold, ROC-AUC) ...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}

for name, model in models.items():
    pipe = Pipeline([('preprocessor', preprocessor), ('model', model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
    cv_results[name] = scores
    print(f"    {name:<25} ROC-AUC: {scores.mean():.4f} +/- {scores.std():.4f}")

best_model_name = max(cv_results, key=lambda k: cv_results[k].mean())
print(f"\n    Best model: {best_model_name} (mean ROC-AUC = {cv_results[best_model_name].mean():.4f})")

# -----------------------------------------------------------------
# 11. Train best model on full training set
# -----------------------------------------------------------------
best_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', models[best_model_name])
])
best_pipeline.fit(X_train, y_train)
print(f"\n[11] Best model trained: {best_model_name}")

# -----------------------------------------------------------------
# 12. Evaluate on test set
# -----------------------------------------------------------------
y_pred      = best_pipeline.predict(X_test)
y_pred_prob = best_pipeline.predict_proba(X_test)[:, 1]

accuracy  = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall    = recall_score(y_test, y_pred)
f1        = f1_score(y_test, y_pred)
roc_auc   = roc_auc_score(y_test, y_pred_prob)

print("\n[12] Evaluation Metrics (Test Set):")
print(f"    Accuracy  : {accuracy:.4f}")
print(f"    Precision : {precision:.4f}")
print(f"    Recall    : {recall:.4f}")
print(f"    F1-Score  : {f1:.4f}")
print(f"    ROC-AUC   : {roc_auc:.4f}")
print("\n    Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Churned', 'Churned']))

# -----------------------------------------------------------------
# 13. Confusion Matrix
# -----------------------------------------------------------------
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Not Churned', 'Churned'])
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title(f'Confusion Matrix -- {best_model_name}', fontsize=13, fontweight='bold')
plt.tight_layout()
cm_path = os.path.join(OUT_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"\n[13] Confusion matrix saved: {cm_path}")

# -----------------------------------------------------------------
# 14. ROC Curve
# -----------------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(fpr, tpr, color='#2563EB', lw=2,
        label=f'{best_model_name} (AUC = {roc_auc:.4f})')
ax.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1, label='Random Classifier')
ax.fill_between(fpr, tpr, alpha=0.12, color='#2563EB')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curve -- Customer Churn Prediction', fontsize=13, fontweight='bold')
ax.legend(loc='lower right', fontsize=11)
ax.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
roc_path = os.path.join(OUT_DIR, 'roc_curve.png')
plt.savefig(roc_path, dpi=150)
plt.close()
print(f"[14] ROC curve saved: {roc_path}")

# -----------------------------------------------------------------
# 15. CV model comparison chart
# -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
names  = list(cv_results.keys())
means  = [cv_results[n].mean() for n in names]
stds   = [cv_results[n].std()  for n in names]
colors = ['#10B981' if n == best_model_name else '#6B7280' for n in names]
bars = ax.barh(names, means, xerr=stds, color=colors, edgecolor='white',
               height=0.5, capsize=5)
ax.set_xlabel('Mean ROC-AUC (5-Fold CV)', fontsize=12)
ax.set_title('Model Comparison -- Cross-Validation', fontsize=13, fontweight='bold')
ax.set_xlim(0.5, 1.0)
for bar, m in zip(bars, means):
    ax.text(m + 0.005, bar.get_y() + bar.get_height() / 2,
            f'{m:.4f}', va='center', fontsize=10)
plt.tight_layout()
cv_path = os.path.join(OUT_DIR, 'cv_model_comparison.png')
plt.savefig(cv_path, dpi=150)
plt.close()
print(f"[15] CV comparison chart saved: {cv_path}")

# -----------------------------------------------------------------
# 16. Sample predictions
# -----------------------------------------------------------------
sample = X_test.head(10).copy()
sample['Predicted Churn'] = y_pred[:10]
sample['Churn Probability'] = y_pred_prob[:10].round(4)
sample['Actual Churn'] = y_test.values[:10]
pred_path = os.path.join(OUT_DIR, 'sample_predictions.csv')
sample.to_csv(pred_path, index=False)
print(f"[16] Sample predictions saved: {pred_path}")

# -----------------------------------------------------------------
# Summary
# -----------------------------------------------------------------
print("\n" + "=" * 60)
print("SUMMARY REPORT")
print("=" * 60)
print(f"  Dataset file       : telecom_customer_churn.csv")
print(f"  Rows / Columns     : 7043 / 38")
print(f"  Target column      : Customer Status -> binary Churn")
print(f"  Features used      : {X.shape[1]}")
print(f"  Feature engineering: Avg Revenue Per Month, Charge Per GB,")
print(f"                       Service Count, Has Long Distance")
print(f"  Models tested      : Logistic Regression, Random Forest,")
print(f"                       Gradient Boosting")
print(f"  CV method          : Stratified 5-Fold (ROC-AUC)")
print(f"  Best model         : {best_model_name}")
print(f"  Accuracy           : {accuracy:.4f}")
print(f"  Precision          : {precision:.4f}")
print(f"  Recall             : {recall:.4f}")
print(f"  F1-Score           : {f1:.4f}")
print(f"  ROC-AUC            : {roc_auc:.4f}")
print(f"\n  Files created:")
print(f"    src/churn_prediction.py")
print(f"    outputs/confusion_matrix.png")
print(f"    outputs/roc_curve.png")
print(f"    outputs/cv_model_comparison.png")
print(f"    outputs/sample_predictions.csv")
print("\n  All Task 4 requirements complete.")
print("=" * 60)
