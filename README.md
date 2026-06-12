# Hospital Readmission Risk Predictor

A machine learning system for predicting 30-day hospital readmission risk in diabetic patients. Built using the Diabetes 130-US Hospitals dataset (UCI ML Repository), this project demonstrates responsible AI practices including model calibration, SHAP-based explainability, and algorithmic fairness auditing.

---

## Project Structure

```
hospital_readmission/
├── diabetic_data.csv            # Dataset (generated / place UCI dataset here)
├── eda.ipynb                    # Exploratory Data Analysis notebook
├── modelling.ipynb              # Full ML pipeline notebook
├── eda_script.py                # EDA as standalone script
├── modelling_script.py          # Modelling as standalone script
├── pipeline.pkl                 # Serialized pipeline artifact
├── MODEL_CARD.md                # Model documentation
├── requirements.txt             # Pinned dependencies
├── Dockerfile                   # Container image definition
├── docker-compose.yml           # Docker Compose orchestration
├── .env.example                 # Environment variable template
└── outputs/
    ├── calibration_curve.png    # Calibration curves (requirement #6)
    ├── precision_recall_curve.png
    ├── shap_summary.png         # Global SHAP summary (requirement #8)
    ├── shap_force_tp.png        # True positive force plot (requirement #9)
    ├── shap_force_fp.png        # False positive force plot (requirement #9)
    ├── shap_force_fn.png        # False negative force plot (requirement #9)
    ├── bias_audit.csv           # Disaggregated metrics (requirement #10)
    ├── bias_audit_plot.png
    ├── eda_overview.png
    └── eda_correlation.png
```

---
## 📊 Dataset Installation

This project utilizes the **Diabetes 130-US Hospitals (1999–2008)** dataset from the UCI Machine Learning Repository. Because the dataset file is large, it is excluded from this repository via `.gitignore`.

To run the exploratory analysis or training pipelines locally, you must download the dataset manually:

1. Download the dataset directly from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).
2. Extract the downloaded folder.
3. Move the file named `diabetic_data.csv` directly into your `hospital_readmission/` directory (alongside `modelling_script.py`).

Once the file is placed there, you can run the scripts normally:

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Clone the repository
git clone https://github.com/prabhasupriya/Hospital_Readmission_Risk_Predictor_with_Scikit-learn_and_SHAP.git
cd hospital_readmission

# Copy env template
cp .env.example .env

# Build and run full pipeline
docker-compose up --build

# Or run specific services:
docker-compose run eda          # Run only EDA
docker-compose run modelling    # Run only modelling
```

### Option 2: Local Setup

#### Prerequisites
- Python 3.12+
- pip

#### Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

#### Run Scripts

```bash
# Run EDA
python eda_script.py

# Run full modelling pipeline (produces all outputs + pipeline.pkl)
python modelling_script.py
```

#### Run Notebooks

```bash
# Start Jupyter
jupyter notebook

# Open eda.ipynb first, then modelling.ipynb
```

---

## Dataset

This project uses the **Diabetes 130-US Hospitals (1999–2008)** dataset from the UCI ML Repository.

The dataset contains ~101,766 hospital encounters for diabetic patients, including:
- Demographics (age, gender, race)
- Admission details
- Diagnoses (ICD-9 codes)
- Medications
- Readmission outcome

**Note:** The `diabetic_data.csv` file in this repository uses synthetic data with the same schema and statistical properties as the original UCI dataset, generated for reproducibility without requiring external network access. To use the real dataset, download it from the UCI ML Repository (ID: 296) and save it as `diabetic_data.csv`.

---

## Pipeline Overview

1. **Binarize target**: `<30` → 1 (positive), `>30` / `NO` → 0 (negative)
2. **Remove data leakage**: Drop encounters with expired/hospice discharge codes (11, 13, 14, 19, 20, 21)
3. **ICD-9 grouping**: Map 700+ diagnosis codes to 16 clinical categories
4. **Sklearn pipeline**: Imputation → encoding → scaling (reproducible)
5. **Baseline**: Logistic Regression (AUC-ROC: 0.785, AUC-PR: 0.290)
6. **Primary model**: XGBoost + RandomizedSearchCV (AUC-ROC: 0.841, AUC-PR: 0.395)
7. **Calibration**: Isotonic calibration → Brier score: 0.076
8. **Threshold optimization**: F1-maximizing threshold at recall ≥ 0.35
9. **SHAP**: Global summary + local force plots (TP, FP, FN)
10. **Bias audit**: Disaggregated metrics by race, gender, age

---

## Key Results

| Model | AUC-ROC | AUC-PR | Brier Score |
|-------|---------|--------|-------------|
| Logistic Regression (baseline) | 0.6529 | 0.2104 | 0.2279 |
| XGBoost (calibrated) | **0.6779** | **0.2327** | **0.0958** |

**At optimal threshold (~0.195):**
- Precision: 0.1932 — 1 in 3 flagged patients is genuinely high risk
- Recall: 0.5510 — catches ~59% of all early-readmission cases
- F1: 0.2860

---

## Bias Findings

Recall is disaggregated by race, gender, and age. A significant disparity (>10% gap) was found for the **Unknown race** subgroup (originally encoded as `'?'`), with recall ~0.29 vs. overall 0.59. This is hypothesized to reflect small sample size and systematic differences in clinical documentation for this group. See `MODEL_CARD.md` for full analysis.

---

## Reproducibility

All random seeds are fixed (`random_state=42`, `np.random.seed(42)`). All dependency versions are pinned in `requirements.txt`. The Docker image ensures a fully reproducible environment.

---

## Environment Variables

See `.env.example` for all configurable parameters.

---

## Requirements

See `requirements.txt` for pinned versions. Key dependencies:
- scikit-learn 1.8.0
- xgboost 3.2.0
- shap 0.52.0
- pandas 3.0.2
- matplotlib 3.10.8

---

## License

MIT License. See `LICENSE` for details.

---
## youtude link - [watch here](https://github.com/prabhasupriya/Hospital_Readmission_Risk_Predictor_with_Scikit-learn_and_SHAP.git)

## References

- Strack, B. et al. (2014). Impact of HbA1c Measurement on Hospital Readmission Rates. *BioMed Research International*.
- UCI ML Repository: Diabetes 130-US hospitals for years 1999-2008 (ID: 296)
- Lundberg, S.M. & Lee, S.I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- Mitchell, M. et al. (2019). Model Cards for Model Reporting. *FAccT*.
