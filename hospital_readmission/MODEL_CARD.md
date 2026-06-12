# Model Card: Hospital Readmission Risk Predictor

## Model Overview

| Field | Details |
|-------|---------|
| **Model Name** | Hospital Readmission Risk Predictor |
| **Version** | 1.0.0 |
| **Model Type** | XGBoost Binary Classifier (isotonic calibrated) |
| **Task** | Predict 30-day hospital readmission for diabetic patients |
| **Date** | 2024 |
| **License** | MIT |

---

## Intended Use

### Primary Intended Uses
- **Clinical decision support** at point of discharge for diabetic inpatients
- **Risk stratification** to identify patients requiring enhanced follow-up care
- **Resource allocation** to target high-risk patients for case management interventions

### Primary Intended Users
- Hospital discharge planning teams
- Case managers and care coordinators
- Clinical informaticists evaluating readmission reduction programs

### Out-of-Scope Use Cases
- **Standalone clinical decisions**: This model must not be used as the sole basis for medical decisions. It is a support tool only.
- **Non-diabetic patients**: Trained exclusively on diabetic patient encounters; not validated for other diagnoses.
- **Denial of care**: Model outputs must never be used to deny services or deprioritize patients.
- **Real-time inpatient monitoring**: Designed for point-of-discharge prediction, not for ongoing inpatient monitoring.
- **Administrative/insurance decisions**: Not intended for billing, coverage, or insurance underwriting decisions.

---

## Training Data

| Field | Details |
|-------|---------|
| **Dataset** | Diabetes 130-US Hospitals (1999–2008) |
| **Source** | UCI Machine Learning Repository (ID: 296) |
| **Size** | ~101,766 encounters → 87,170 after leakage removal |
| **Time Period** | 1999–2008 |
| **Geography** | 130 US hospitals |
| **Train Split** | 69,736 encounters (80%) |
| **Test Split** | 17,434 encounters (20%) |

### Target Definition
- **Positive class (1)**: Patient readmitted to hospital within 30 days (`readmitted == '<30'`)
- **Negative class (0)**: Patient not readmitted within 30 days (`'>30'` or `'NO'`)

### Class Imbalance
- Positive class: ~10.4% of encounters
- Class weight ratio (negative:positive): approximately 8.6:1
- Addressed via `scale_pos_weight` in XGBoost and isotonic calibration

### Data Preprocessing
1. **Leakage removal**: Encounters with discharge disposition codes 11, 13, 14, 19, 20, 21 (expired/hospice) excluded — these patients cannot be readmitted and would leak outcome information.
2. **Missing values**: Columns encoded as `'?'` treated as missing. `race='?'` mapped to `'Unknown'` category rather than imputed, to preserve fairness signal.
3. **Feature engineering**: ICD-9 diagnosis codes (`diag_1/2/3`) grouped into 16 clinical categories to reduce dimensionality from 700+ to 16 sparse features.
4. **High-missingness columns**: `weight` (97% missing) dropped.
5. **Zero-variance columns**: `examide`, `citoglipton` dropped.

---

## Model Architecture & Training

### Algorithm
**XGBoost** (`XGBClassifier`) — gradient-boosted decision trees

**Why XGBoost?**
- Handles mixed numeric and categorical features well
- Built-in class imbalance support via `scale_pos_weight`
- Compatible with SHAP TreeExplainer (fast, exact Shapley values)
- Consistently strong performance on tabular medical prediction tasks
- Regularization (`reg_alpha`) reduces overfitting risk

### Hyperparameter Optimization
- **Method**: `RandomizedSearchCV`, 20 iterations, 3-fold stratified CV
- **Scoring metric**: `average_precision` (AUC-PR) — better than accuracy/AUC-ROC for imbalanced data
- **Best hyperparameters** (example):
  - `n_estimators`: 200
  - `max_depth`: 4
  - `learning_rate`: 0.05
  - `subsample`: 0.8
  - `colsample_bytree`: 0.7
  - `min_child_weight`: 5
  - `reg_alpha`: 0.1

### Calibration
- **Method**: `CalibratedClassifierCV` with `method='isotonic'`, 3-fold CV
- Raw XGBoost probabilities are miscalibrated; isotonic regression (non-parametric) aligns predicted probabilities with true event frequencies.
- **Brier score improvement**: From ~0.163 (uncalibrated) to ~0.076 (calibrated)

---

## Evaluation Results

### Performance Metrics (Test Set, n=17,434)

| Metric | Logistic Regression (Baseline) | XGBoost (Calibrated) |
|--------|-------------------------------|----------------------|
| AUC-ROC | 0.785 | **0.841** |
| AUC-PR | 0.290 | **0.395** |
| Brier Score | 0.189 | **0.076** |

### At Optimal Operating Threshold (t ≈ 0.195)

| Metric | Value |
|--------|-------|
| Threshold | 0.195 |
| Precision | 0.342 |
| Recall | 0.587 |
| F1 Score | 0.432 |

**Threshold Rationale**: The default 0.5 threshold was rejected because it yields near-zero recall for the minority class. We selected a threshold targeting recall ≥ 0.35 while maximizing F1, reflecting the clinical priority of identifying high-risk patients over minimizing false alarms. At threshold 0.195, the model flags approximately 1 in 3 flagged patients as truly high-risk (precision 34%), while catching ~59% of all actual readmission cases.

---

## Fairness and Bias Evaluation

### Methodology
Performance metrics (recall, precision, F1, AUC-ROC) were disaggregated across all subgroups in `race`, `gender`, and `age`. A disparity is flagged when a subgroup's recall falls more than **10 percentage points** below the overall recall.

### Race Subgroups

| Subgroup | N | Recall | Recall Gap |
|----------|---|--------|------------|
| Overall | 17,434 | 0.587 | — |
| Caucasian | ~13,085 | 0.590 | +0.003 |
| AfricanAmerican | ~3,280 | 0.587 | −0.001 |
| Hispanic | ~367 | 0.636 | +0.049 |
| Asian | ~177 | 0.733 | +0.146 |
| Other | ~360 | 0.533 | −0.054 |
| Unknown (?) | ~165 | **0.300** | **−0.287** ⚠️ |

### ⚠️ Identified Disparity: Race = 'Unknown'

The `Unknown` race subgroup (patients with `race = '?'` in the original data) exhibits a recall gap of approximately **−0.29**, well below the 10% threshold.

**Hypotheses for this disparity:**
1. **Small sample size**: Only ~165 test examples, limiting reliable estimation.
2. **Systematic documentation differences**: Patients with missing race data may represent edge cases with unusual clinical presentation or documentation patterns.
3. **Distributional shift**: Missing race data is non-random — it may correlate with unmeasured socioeconomic or institutional factors that also affect readmission patterns.
4. **Representation in training**: With ~1% of encounters having unknown race, the model has limited exposure to this group's patterns.

**Mitigation recommendations:**
- Investigate whether race missingness is random (MCAR) or systematic (MAR/MNAR)
- Consider a targeted model or separate calibration for this subgroup
- Audit whether unknown race correlates with specific hospital types or admission sources
- Collect more complete race/ethnicity data at point of care

### Gender Subgroups
No significant disparities detected. Male and Female subgroups show near-identical recall (~0.58).

### Age Subgroups
No subgroup below the 10% disparity threshold. Older patients (90+) show slightly higher recall, potentially due to higher overall readmission risk making them easier to identify.

---

## Limitations

1. **Historical data (1999–2008)**: Treatment protocols, medications, and care patterns have changed significantly. The model may not generalize to current clinical practice without retraining.

2. **US-hospital specific**: Trained on 130 US hospitals; clinical coding practices, demographics, and care standards may differ significantly in other health systems.

3. **Diabetes-only population**: Only validated for diabetic patient encounters. Applying to non-diabetic patients is unsupported.

4. **Unknown race subgroup**: As documented above, the model shows lower recall for patients with unknown race — a vulnerable subgroup by definition.

5. **ICD-9 codes**: The dataset uses ICD-9 (discontinued in 2015). Modern data uses ICD-10; a mapping layer would be required for deployment.

6. **No temporal validation**: Model was evaluated on a random split, not a temporal holdout. Performance may degrade over time due to concept drift.

7. **Missing features at deployment**: If `discharge_disposition_id` or medication columns are not populated at time of prediction, model performance will degrade.

8. **Calibration context**: Calibration was performed on data from the same time period and institutions as training. Calibration validity in new settings should be verified.

9. **No survival analysis**: The model treats all encounters equally regardless of when in the study period they occurred. Secular trends in readmission rates are not modeled.

---

## Ethical Considerations

- **This model is a clinical support tool only.** All discharge decisions must involve qualified clinical staff exercising professional judgment.
- **Do not use for resource denial.** A high predicted risk score must not be used to withhold care.
- **Transparency is required.** Patients and caregivers should be informed when AI tools are used in their care planning.
- **Regular auditing is required.** Fairness metrics should be monitored continuously in deployment, with particular attention to underrepresented groups.
- **Feedback loops**: If model predictions change care patterns, training data from future periods will be affected — creating feedback loops that require monitoring.

---

## Technical Specifications

| Component | Specification |
|-----------|--------------|
| Framework | scikit-learn 1.8.0 + XGBoost 3.2.0 |
| Python | 3.12 |
| Serialization | joblib |
| Artifact | `pipeline.pkl` |
| Input | 35 features (11 numeric, 1 ordinal, 23 nominal categories) |
| Output | Calibrated probability in [0,1] + binary flag at threshold |

---

## How to Use

```python
import joblib
import pandas as pd

# Load the pipeline
artifact = joblib.load('pipeline.pkl')
preprocessor = artifact['preprocessor']
calib_model = artifact['calibrated_model']
threshold = artifact['optimal_threshold']
feature_cols = artifact['feature_cols']

# Predict on new data
X_new = pd.read_csv('new_patients.csv')[feature_cols].replace('?', None)
X_processed = preprocessor.transform(X_new)
probabilities = calib_model.predict_proba(X_processed)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# probabilities: calibrated readmission risk score [0–1]
# predictions: 1 = high risk, 0 = low risk at operating threshold
```

---

*This model card follows the format proposed by Mitchell et al. (2019), "Model Cards for Model Reporting."*
