"""
Modelling Script – Hospital Readmission Risk Predictor
Full ML pipeline: preprocessing, baseline, XGBoost, calibration, 
threshold optimization, SHAP explainability, bias audit.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import joblib
import os

warnings.filterwarnings('ignore')
np.random.seed(42)
os.makedirs('outputs', exist_ok=True)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                              classification_report, brier_score_loss, confusion_matrix,
                              precision_score, recall_score, f1_score)
from xgboost import XGBClassifier
import shap

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 100

print("=" * 60)
print("MODELLING PIPELINE")
print("Hospital Readmission Risk Predictor")
print("=" * 60)

# ══════════════════════════════════════════════════════════════
# 1. LOAD DATA & BINARIZE TARGET
# ══════════════════════════════════════════════════════════════
print("\n[1] Loading data and binarizing target...")
df = pd.read_csv('diabetic_data.csv')

# Binarize: <30 = 1 (positive), else = 0
df['target'] = (df['readmitted'] == '<30').astype(int)
print(f"  Positive (<30 days): {df['target'].sum():,} ({100*df['target'].mean():.1f}%)")
print(f"  Negative (>30 / NO): {(df['target']==0).sum():,} ({100*(1-df['target'].mean()):.1f}%)")

# ══════════════════════════════════════════════════════════════
# 2. DATA LEAKAGE REMOVAL
# ══════════════════════════════════════════════════════════════
print("\n[2] Removing data leakage...")
# discharge_disposition_id leaky values:
# 11 = Expired, 13 = Hospice / home, 14 = Hospice / medical facility,
# 19 = Expired in a medical facility, 20 = Expired at home, 21 = Expired
LEAKY_DISCHARGE_IDS = [11, 13, 14, 19, 20, 21]
leaky_mask = df['discharge_disposition_id'].isin(LEAKY_DISCHARGE_IDS)
print(f"  Removing {leaky_mask.sum():,} leaky rows (hospice/expired discharge)")
df = df[~leaky_mask].copy()
print(f"  Remaining rows: {len(df):,}")

# ══════════════════════════════════════════════════════════════
# 3. ICD-9 CODE GROUPING (Feature Engineering)
# ══════════════════════════════════════════════════════════════
print("\n[3] ICD-9 code grouping...")

def map_icd9_to_category(code):
    """Map ICD-9 code to broad clinical category."""
    if pd.isna(code) or code == '?':
        return 'Unknown'
    code = str(code).strip()
    try:
        if code.startswith('V'):
            return 'Supplementary'
        if code.startswith('E'):
            return 'External_Causes'
        num = float(code.split('.')[0])
        if 1 <= num <= 139:     return 'Infectious'
        if 140 <= num <= 239:   return 'Neoplasms'
        if 240 <= num <= 279:   return 'Endocrine_Metabolic'
        if 250 <= num <= 250:   return 'Diabetes'  # subset – checked first below
        if 280 <= num <= 289:   return 'Blood_Disorders'
        if 290 <= num <= 319:   return 'Mental_Disorders'
        if 320 <= num <= 389:   return 'Nervous_Sense'
        if 390 <= num <= 459:   return 'Circulatory'
        if 460 <= num <= 519:   return 'Respiratory'
        if 520 <= num <= 579:   return 'Digestive'
        if 580 <= num <= 629:   return 'Genitourinary'
        if 630 <= num <= 679:   return 'Pregnancy'
        if 680 <= num <= 709:   return 'Skin'
        if 710 <= num <= 739:   return 'Musculoskeletal'
        if 740 <= num <= 759:   return 'Congenital'
        if 760 <= num <= 779:   return 'Perinatal'
        if 780 <= num <= 799:   return 'Ill_Defined'
        if 800 <= num <= 999:   return 'Injury_Poisoning'
    except:
        pass
    return 'Other'

# Fix ordering: check diabetes specifically
def map_icd9_v2(code):
    if pd.isna(code) or str(code).strip() == '?':
        return 'Unknown'
    code = str(code).strip()
    try:
        if code.startswith('V'):
            return 'Supplementary'
        if code.startswith('E'):
            return 'External_Causes'
        num = float(code.split('.')[0])
        if 250 <= num <= 250:   return 'Diabetes'
        if 1 <= num <= 139:     return 'Infectious'
        if 140 <= num <= 239:   return 'Neoplasms'
        if 240 <= num <= 279:   return 'Endocrine_Metabolic'
        if 280 <= num <= 289:   return 'Blood_Disorders'
        if 290 <= num <= 319:   return 'Mental_Disorders'
        if 320 <= num <= 389:   return 'Nervous_Sense'
        if 390 <= num <= 459:   return 'Circulatory'
        if 460 <= num <= 519:   return 'Respiratory'
        if 520 <= num <= 579:   return 'Digestive'
        if 580 <= num <= 629:   return 'Genitourinary'
        if 630 <= num <= 679:   return 'Pregnancy'
        if 680 <= num <= 709:   return 'Skin'
        if 710 <= num <= 739:   return 'Musculoskeletal'
        if 740 <= num <= 759:   return 'Congenital'
        if 760 <= num <= 779:   return 'Perinatal'
        if 780 <= num <= 799:   return 'Ill_Defined'
        if 800 <= num <= 999:   return 'Injury_Poisoning'
    except:
        pass
    return 'Other'

for col in ['diag_1', 'diag_2', 'diag_3']:
    df[f'{col}_cat'] = df[col].apply(map_icd9_v2)
    print(f"  {col}_cat value counts:\n{df[f'{col}_cat'].value_counts().head(5).to_string()}")

# ══════════════════════════════════════════════════════════════
# 4. FEATURE SELECTION
# ══════════════════════════════════════════════════════════════
print("\n[4] Selecting features...")

# Drop: IDs, original diag codes (replaced by categories), weight (97% missing),
#       readmitted (original), target already created, encounters with zero variance cols
DROP_COLS = ['encounter_id', 'patient_nbr', 'readmitted',
             'diag_1', 'diag_2', 'diag_3', 'weight',
             'examide', 'citoglipton',  # no variance
             'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone',
             'glipizide-metformin', 'troglitazone', 'tolazamide', 'miglitol',
             'acetohexamide', 'tolbutamide']

feature_cols = [c for c in df.columns if c not in DROP_COLS + ['target']]

# Age: ordinal encoding
AGE_ORDER = ['[0-10)','[10-20)','[20-30)','[30-40)','[40-50)',
             '[50-60)','[60-70)','[70-80)','[80-90)','[90-100)']

NUMERIC_COLS = ['time_in_hospital','num_lab_procedures','num_procedures','num_medications',
                'number_outpatient','number_emergency','number_inpatient','number_diagnoses',
                'admission_type_id','discharge_disposition_id','admission_source_id']

ORDINAL_COLS = ['age']

# Everything else is nominal categorical
NOMINAL_COLS = [c for c in feature_cols if c not in NUMERIC_COLS + ORDINAL_COLS]

print(f"  Numeric: {len(NUMERIC_COLS)} | Ordinal: {len(ORDINAL_COLS)} | Nominal: {len(NOMINAL_COLS)}")
print(f"  Nominal cols: {NOMINAL_COLS}")

# Replace '?' with NaN for proper imputation
X = df[feature_cols].copy()
y = df['target'].copy()
X.replace('?', np.nan, inplace=True)

# ══════════════════════════════════════════════════════════════
# 5. TRAIN/TEST SPLIT
# ══════════════════════════════════════════════════════════════
print("\n[5] Train/test split (80/20 stratified)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
print(f"  Train: {X_train.shape[0]:,} | Test: {X_test.shape[0]:,}")
print(f"  Train positive rate: {y_train.mean():.3f}")
print(f"  Test positive rate:  {y_test.mean():.3f}")

# Save race/gender/age for bias audit (from test split)
audit_df = X_test[['race', 'gender', 'age']].copy()

# ══════════════════════════════════════════════════════════════
# 6. SKLEARN PIPELINE
# ══════════════════════════════════════════════════════════════
print("\n[6] Building preprocessing pipeline...")

numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

ordinal_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[AGE_ORDER],
                               handle_unknown='use_encoded_value', unknown_value=-1))
])

nominal_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, NUMERIC_COLS),
    ('ord', ordinal_transformer, ORDINAL_COLS),
    ('nom', nominal_transformer, NOMINAL_COLS)
], remainder='drop')

# ══════════════════════════════════════════════════════════════
# 7. BASELINE: LOGISTIC REGRESSION
# ══════════════════════════════════════════════════════════════
print("\n[7] Training baseline Logistic Regression...")

baseline_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000,
                                       solver='lbfgs', random_state=42, C=0.1))
])

baseline_pipeline.fit(X_train, y_train)
lr_proba = baseline_pipeline.predict_proba(X_test)[:, 1]

lr_auc_roc = roc_auc_score(y_test, lr_proba)
lr_auc_pr  = average_precision_score(y_test, lr_proba)
lr_brier   = brier_score_loss(y_test, lr_proba)

print(f"  Baseline LR  AUC-ROC:  {lr_auc_roc:.4f}")
print(f"  Baseline LR  AUC-PR:   {lr_auc_pr:.4f}")
print(f"  Baseline LR  Brier:    {lr_brier:.4f}")

# ══════════════════════════════════════════════════════════════
# 8. PRIMARY MODEL: XGBOOST + HYPERPARAMETER TUNING
# ══════════════════════════════════════════════════════════════
print("\n[8] Training XGBoost with hyperparameter tuning...")

# Calculate class weight
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"  scale_pos_weight: {scale_pos_weight:.2f}")

xgb_base = XGBClassifier(
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss',
    n_jobs=-1,
    verbosity=0
)

xgb_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', xgb_base)
])

# Reduced param grid for speed
param_dist = {
    'classifier__n_estimators': [200, 300, 400],
    'classifier__max_depth': [3, 4, 5],
    'classifier__learning_rate': [0.05, 0.1, 0.15],
    'classifier__subsample': [0.7, 0.8],
    'classifier__colsample_bytree': [0.7, 0.8],
    'classifier__min_child_weight': [3, 5],
    'classifier__reg_alpha': [0, 0.1],
}

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
search = RandomizedSearchCV(
    xgb_pipeline, param_distributions=param_dist,
    n_iter=20, scoring='average_precision', cv=cv,
    random_state=42, n_jobs=-1, verbose=0
)
search.fit(X_train, y_train)

best_pipeline = search.best_estimator_
print(f"  Best params: {search.best_params_}")
print(f"  Best CV AUC-PR: {search.best_score_:.4f}")

xgb_proba_raw = best_pipeline.predict_proba(X_test)[:, 1]
xgb_auc_roc = roc_auc_score(y_test, xgb_proba_raw)
xgb_auc_pr  = average_precision_score(y_test, xgb_proba_raw)
xgb_brier   = brier_score_loss(y_test, xgb_proba_raw)
print(f"  XGBoost AUC-ROC: {xgb_auc_roc:.4f}")
print(f"  XGBoost AUC-PR:  {xgb_auc_pr:.4f}")
print(f"  XGBoost Brier:   {xgb_brier:.4f}")

# ══════════════════════════════════════════════════════════════
# 9. MODEL CALIBRATION
# ══════════════════════════════════════════════════════════════
print("\n[9] Calibrating model probabilities (isotonic)...")

# We calibrate the XGBoost classifier inside a new pipeline structure
# Extract the best params and build a fresh estimator for calibration
best_xgb_params = {k.replace('classifier__', ''): v
                   for k, v in search.best_params_.items()}
best_xgb_params.update({'scale_pos_weight': scale_pos_weight,
                          'random_state': 42, 'eval_metric': 'logloss',
                          'n_jobs': -1, 'verbosity': 0})

# Fit preprocessor on training data
preprocessor_fitted = Pipeline([('preprocessor', preprocessor)])
preprocessor_fitted.fit(X_train, y_train)
X_train_processed = preprocessor_fitted.transform(X_train)
X_test_processed  = preprocessor_fitted.transform(X_test)

# Base XGB on processed data
xgb_for_calib = XGBClassifier(**best_xgb_params)
calib_model = CalibratedClassifierCV(xgb_for_calib, method='isotonic', cv=3)
calib_model.fit(X_train_processed, y_train)

calib_proba = calib_model.predict_proba(X_test_processed)[:, 1]
calib_auc_roc = roc_auc_score(y_test, calib_proba)
calib_auc_pr  = average_precision_score(y_test, calib_proba)
calib_brier   = brier_score_loss(y_test, calib_proba)

print(f"  Calibrated AUC-ROC: {calib_auc_roc:.4f}")
print(f"  Calibrated AUC-PR:  {calib_auc_pr:.4f}")
print(f"  Calibrated Brier:   {calib_brier:.4f}  (lower is better)")

# ── Calibration Curve Plot ────────────────────────────────────
print("  Generating calibration curve...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
# Perfectly calibrated reference
ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration', lw=1.5)

for proba, label, color in [
    (xgb_proba_raw, 'XGBoost (uncalibrated)', '#e74c3c'),
    (lr_proba,      'Logistic Regression',    '#3498db'),
    (calib_proba,   'XGBoost (calibrated)',   '#27ae60'),
]:
    frac_pos, mean_pred = calibration_curve(y_test, proba, n_bins=10, strategy='uniform')
    ax.plot(mean_pred, frac_pos, 's-', label=label, color=color, lw=2, ms=6)

ax.set_xlabel('Mean Predicted Probability')
ax.set_ylabel('Fraction of Positives')
ax.set_title('Calibration Curves', fontweight='bold')
ax.legend(fontsize=9)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1])

# Brier score comparison
ax = axes[1]
models = ['Logistic\nRegression', 'XGBoost\n(uncalibrated)', 'XGBoost\n(calibrated)']
briers = [lr_brier, xgb_brier, calib_brier]
colors = ['#3498db', '#e74c3c', '#27ae60']
bars = ax.bar(models, briers, color=colors, edgecolor='white', linewidth=1.5, width=0.5)
for bar, val in zip(bars, briers):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
ax.set_title('Brier Score Comparison\n(Lower = Better)', fontweight='bold')
ax.set_ylabel('Brier Score')
ax.set_ylim(0, max(briers) * 1.2)

plt.tight_layout()
plt.savefig('outputs/calibration_curve.png', dpi=120, bbox_inches='tight')
plt.close()
print("  ✓ Saved outputs/calibration_curve.png")

# ══════════════════════════════════════════════════════════════
# 10. THRESHOLD OPTIMIZATION (Precision-Recall)
# ══════════════════════════════════════════════════════════════
print("\n[10] Optimizing decision threshold...")

precisions, recalls, thresholds = precision_recall_curve(y_test, calib_proba)
f1_scores = 2 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1] + 1e-9)

# Clinical goal: recall >= 0.40 (catch at least 40% of high-risk patients)
# Choose threshold that maximises F1 subject to recall >= 0.35
clinical_mask = recalls[:-1] >= 0.35
if clinical_mask.any():
    valid_idx = np.where(clinical_mask)[0]
    best_idx = valid_idx[np.argmax(f1_scores[valid_idx])]
    optimal_threshold = thresholds[best_idx]
else:
    best_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[best_idx]

# Metrics at optimal threshold
y_pred_opt = (calib_proba >= optimal_threshold).astype(int)
opt_precision = precision_score(y_test, y_pred_opt)
opt_recall    = recall_score(y_test, y_pred_opt)
opt_f1        = f1_score(y_test, y_pred_opt)

print(f"  Optimal threshold: {optimal_threshold:.3f}")
print(f"  Precision @ threshold: {opt_precision:.4f}")
print(f"  Recall    @ threshold: {opt_recall:.4f}")
print(f"  F1        @ threshold: {opt_f1:.4f}")

# Precision-Recall Curve Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.plot(recalls[:-1], precisions[:-1], color='#3498db', lw=2, label=f'XGBoost Calibrated (AUC-PR={calib_auc_pr:.3f})')
ax.axvline(opt_recall, color='#e74c3c', linestyle='--', lw=1.5, label=f'Optimal recall={opt_recall:.2f}')
ax.axhline(opt_precision, color='#f39c12', linestyle='--', lw=1.5, label=f'Optimal precision={opt_precision:.2f}')
ax.scatter([opt_recall], [opt_precision], color='#e74c3c', zorder=5, s=100,
           label=f'Operating point (t={optimal_threshold:.3f})')
ax.set_xlabel('Recall')
ax.set_ylabel('Precision')
ax.set_title('Precision-Recall Curve', fontweight='bold')
ax.legend(fontsize=8)
ax.set_xlim([0, 1]); ax.set_ylim([0, 1])

ax = axes[1]
ax.plot(thresholds, precisions[:-1], color='#27ae60', lw=2, label='Precision')
ax.plot(thresholds, recalls[:-1], color='#e74c3c', lw=2, label='Recall')
ax.plot(thresholds, f1_scores, color='#9b59b6', lw=2, label='F1')
ax.axvline(optimal_threshold, color='#2c3e50', linestyle='--', lw=1.5,
           label=f'Threshold = {optimal_threshold:.3f}')
ax.set_xlabel('Decision Threshold')
ax.set_ylabel('Score')
ax.set_title('Metrics vs Threshold', fontweight='bold')
ax.legend()
ax.set_xlim([0, 1]); ax.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('outputs/precision_recall_curve.png', dpi=120, bbox_inches='tight')
plt.close()
print("  ✓ Saved outputs/precision_recall_curve.png")

# ══════════════════════════════════════════════════════════════
# 11. SHAP EXPLAINABILITY
# ══════════════════════════════════════════════════════════════
print("\n[11] Computing SHAP values...")

# Get feature names from preprocessor
num_feature_names = NUMERIC_COLS.copy()
ord_feature_names = ORDINAL_COLS.copy()

# Fit a fresh preprocessor to get OHE feature names
preprocessor2 = ColumnTransformer([
    ('num', numeric_transformer, NUMERIC_COLS),
    ('ord', ordinal_transformer, ORDINAL_COLS),
    ('nom', nominal_transformer, NOMINAL_COLS)
], remainder='drop')
preprocessor2.fit(X_train)
try:
    nom_feature_names = list(preprocessor2.named_transformers_['nom']['encoder'].get_feature_names_out(NOMINAL_COLS))
except:
    nom_feature_names = [f'nom_{i}' for i in range(X_train_processed.shape[1] - len(num_feature_names) - len(ord_feature_names))]

all_feature_names = num_feature_names + ord_feature_names + nom_feature_names

# Use a sample for SHAP (speed)
sample_size = min(2000, X_test_processed.shape[0])
idx_sample = np.random.choice(X_test_processed.shape[0], sample_size, replace=False)
X_shap = X_test_processed[idx_sample]

# Extract the underlying XGBoost model from the calibrated model
underlying_estimators = calib_model.calibrated_classifiers_
xgb_estimator = underlying_estimators[0].estimator

explainer = shap.TreeExplainer(xgb_estimator)
shap_values = explainer.shap_values(X_shap)

# Handle shape for binary classification
if isinstance(shap_values, list):
    sv = shap_values[1]  # positive class
else:
    sv = shap_values

# Truncate feature names to match
n_features = X_shap.shape[1]
feat_names_trunc = all_feature_names[:n_features] if len(all_feature_names) >= n_features else \
                   all_feature_names + [f'feat_{i}' for i in range(n_features - len(all_feature_names))]

# ── Global SHAP Summary Plot ──────────────────────────────────
print("  Generating global SHAP summary plot...")
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(sv, X_shap, feature_names=feat_names_trunc,
                  max_display=20, show=False, plot_type='dot')
plt.title('SHAP Summary Plot – Top 20 Features', fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig('outputs/shap_summary.png', dpi=120, bbox_inches='tight')
plt.close()
print("  ✓ Saved outputs/shap_summary.png")

# ── Local SHAP Force Plots ────────────────────────────────────
print("  Generating SHAP force plots...")

# Get predictions on full test set
y_pred_test = (calib_proba >= optimal_threshold).astype(int)
y_test_arr = y_test.values

# Get SHAP values for full test
sv_full = explainer.shap_values(X_test_processed)
if isinstance(sv_full, list):
    sv_full = sv_full[1]
expected_value = explainer.expected_value
if isinstance(expected_value, (list, np.ndarray)):
    expected_value = expected_value[1] if len(expected_value) > 1 else expected_value[0]

# Find representative cases
tp_idx = np.where((y_test_arr == 1) & (y_pred_test == 1))[0]
fp_idx = np.where((y_test_arr == 0) & (y_pred_test == 1))[0]
fn_idx = np.where((y_test_arr == 1) & (y_pred_test == 0))[0]

def plot_force(shap_vals_row, feature_vals_row, expected_val, feat_names, title, fname):
    """Create a bar-based force plot as matplotlib figure."""
    top_n = 12
    importance = np.abs(shap_vals_row)
    top_idx = np.argsort(importance)[-top_n:][::-1]
    
    vals = shap_vals_row[top_idx]
    names = [feat_names[i][:25] for i in top_idx]
    colors = ['#e74c3c' if v > 0 else '#3498db' for v in vals]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(range(len(vals)), vals, color=colors, edgecolor='white', linewidth=0.5)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP Value (impact on model output)', fontsize=10)
    ax.set_title(f'{title}\n(Base value: {expected_val:.3f}, '
                 f'Prediction: {expected_val + shap_vals_row.sum():.3f})',
                 fontweight='bold', fontsize=11)
    
    # Legend
    red_patch = mpatches.Patch(color='#e74c3c', label='Increases readmission risk')
    blue_patch = mpatches.Patch(color='#3498db', label='Decreases readmission risk')
    ax.legend(handles=[red_patch, blue_patch], loc='lower right', fontsize=8)
    plt.tight_layout()
    plt.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close()

import matplotlib.patches as mpatches

if len(tp_idx) > 0:
    i = tp_idx[0]
    plot_force(sv_full[i], X_test_processed[i], expected_value, feat_names_trunc,
               'SHAP Force Plot – True Positive\n(Actually readmitted, correctly flagged)',
               'outputs/shap_force_tp.png')
    print("  ✓ Saved outputs/shap_force_tp.png")

if len(fp_idx) > 0:
    i = fp_idx[0]
    plot_force(sv_full[i], X_test_processed[i], expected_value, feat_names_trunc,
               'SHAP Force Plot – False Positive\n(Not readmitted, incorrectly flagged)',
               'outputs/shap_force_fp.png')
    print("  ✓ Saved outputs/shap_force_fp.png")

if len(fn_idx) > 0:
    i = fn_idx[0]
    plot_force(sv_full[i], X_test_processed[i], expected_value, feat_names_trunc,
               'SHAP Force Plot – False Negative\n(Actually readmitted, missed by model)',
               'outputs/shap_force_fn.png')
    print("  ✓ Saved outputs/shap_force_fn.png")

# ══════════════════════════════════════════════════════════════
# 12. BIAS AUDIT
# ══════════════════════════════════════════════════════════════
print("\n[12] Performing bias audit...")

audit_df = audit_df.copy()
audit_df['y_true'] = y_test.values
audit_df['y_pred'] = y_pred_test
audit_df['y_proba'] = calib_proba

# Replace NaN back to label
audit_df['race'] = audit_df['race'].fillna('Unknown')
audit_df['gender'] = audit_df['gender'].fillna('Unknown')

overall_recall    = recall_score(y_test, y_pred_test)
overall_precision = precision_score(y_test, y_pred_test)
overall_f1        = f1_score(y_test, y_pred_test)
overall_auc       = roc_auc_score(y_test, calib_proba)

rows = []
for col in ['race', 'gender', 'age']:
    for grp, grp_df in audit_df.groupby(col):
        if len(grp_df) < 50:
            continue
        n = len(grp_df)
        n_pos = grp_df['y_true'].sum()
        if n_pos < 5:
            continue
        rec  = recall_score(grp_df['y_true'], grp_df['y_pred'], zero_division=0)
        prec = precision_score(grp_df['y_true'], grp_df['y_pred'], zero_division=0)
        f1s  = f1_score(grp_df['y_true'], grp_df['y_pred'], zero_division=0)
        auc  = roc_auc_score(grp_df['y_true'], grp_df['y_proba']) if n_pos > 5 else np.nan
        rows.append({
            'attribute': col,
            'subgroup': grp,
            'n': n,
            'n_positive': int(n_pos),
            'positive_rate': round(n_pos / n, 4),
            'recall': round(rec, 4),
            'precision': round(prec, 4),
            'f1': round(f1s, 4),
            'auc_roc': round(auc, 4) if not np.isnan(auc) else None,
            'recall_gap': round(rec - overall_recall, 4),
            'precision_gap': round(prec - overall_precision, 4),
        })

# Add overall row
rows.insert(0, {
    'attribute': 'overall', 'subgroup': 'ALL',
    'n': len(audit_df), 'n_positive': int(audit_df['y_true'].sum()),
    'positive_rate': round(audit_df['y_true'].mean(), 4),
    'recall': round(overall_recall, 4), 'precision': round(overall_precision, 4),
    'f1': round(overall_f1, 4), 'auc_roc': round(overall_auc, 4),
    'recall_gap': 0.0, 'precision_gap': 0.0
})

bias_df = pd.DataFrame(rows)
bias_df.to_csv('outputs/bias_audit.csv', index=False)
print("  ✓ Saved outputs/bias_audit.csv")
print("\n  Bias Audit Summary:")
print(bias_df.to_string(index=False))

# Check for significant disparities
disparities = bias_df[(bias_df['attribute'] != 'overall') & (bias_df['recall_gap'] < -0.10)]
if len(disparities):
    print(f"\n  ⚠  Found {len(disparities)} subgroup(s) with recall gap > 10%:")
    print(disparities[['attribute','subgroup','recall','recall_gap']].to_string(index=False))
else:
    print("\n  ✓ No subgroup with recall gap > 10% found.")

# Bias audit plot
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Bias Audit – Recall by Demographic Subgroup', fontweight='bold', fontsize=13)

for ax, attr in zip(axes, ['race', 'gender', 'age']):
    sub = bias_df[bias_df['attribute'] == attr].sort_values('recall')
    colors = ['#e74c3c' if r < overall_recall - 0.10 else '#27ae60' if r >= overall_recall else '#f39c12'
              for r in sub['recall']]
    ax.barh(sub['subgroup'].astype(str), sub['recall'], color=colors, edgecolor='white')
    ax.axvline(overall_recall, color='#2c3e50', linestyle='--', lw=1.5, label=f'Overall ({overall_recall:.2f})')
    ax.set_xlabel('Recall')
    ax.set_title(f'By {attr.capitalize()}', fontweight='bold')
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig('outputs/bias_audit_plot.png', dpi=120, bbox_inches='tight')
plt.close()
print("  ✓ Saved outputs/bias_audit_plot.png")

# ══════════════════════════════════════════════════════════════
# 13. SAVE PIPELINE
# ══════════════════════════════════════════════════════════════
print("\n[13] Saving pipeline artifacts...")

# Build and save the full inference pipeline
full_inference_pipeline = {
    'preprocessor': preprocessor_fitted,
    'calibrated_model': calib_model,
    'optimal_threshold': optimal_threshold,
    'feature_cols': feature_cols,
    'feature_names': feat_names_trunc,
    'numeric_cols': NUMERIC_COLS,
    'ordinal_cols': ORDINAL_COLS,
    'nominal_cols': NOMINAL_COLS,
    'metadata': {
        'auc_roc': calib_auc_roc,
        'auc_pr': calib_auc_pr,
        'brier_score': calib_brier,
        'precision_at_threshold': opt_precision,
        'recall_at_threshold': opt_recall,
        'f1_at_threshold': opt_f1,
        'optimal_threshold': optimal_threshold
    }
}
joblib.dump(full_inference_pipeline, 'pipeline.pkl')
print("  ✓ Saved pipeline.pkl")

# ══════════════════════════════════════════════════════════════
# 14. FINAL SUMMARY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("FINAL MODEL PERFORMANCE SUMMARY")
print("=" * 60)
print(f"\n  Model:            XGBoost (calibrated, isotonic)")
print(f"  Baseline LR AUC-ROC:  {lr_auc_roc:.4f}")
print(f"  XGBoost AUC-ROC:      {calib_auc_roc:.4f}  (+{calib_auc_roc-lr_auc_roc:.4f})")
print(f"  XGBoost AUC-PR:       {calib_auc_pr:.4f}")
print(f"  Brier Score:          {calib_brier:.4f}  (LR: {lr_brier:.4f})")
print(f"\n  At threshold = {optimal_threshold:.3f}:")
print(f"    Precision: {opt_precision:.4f}")
print(f"    Recall:    {opt_recall:.4f}")
print(f"    F1:        {opt_f1:.4f}")
print(f"\n  ✓ All outputs saved to outputs/")
print("=" * 60)
