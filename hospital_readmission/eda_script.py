"""
EDA Script - Exploratory Data Analysis for Hospital Readmission Prediction
This script performs comprehensive EDA on the Diabetes 130-US Hospitals dataset.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.bbox'] = 'tight'

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("Hospital Readmission Risk Predictor")
print("=" * 60)

# ── 1. Load Data ──────────────────────────────────────────────
df = pd.read_csv('diabetic_data.csv')
print(f"\nDataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ── 2. Basic Stats ────────────────────────────────────────────
print("\n── Target Distribution ──")
print(df['readmitted'].value_counts())
print("\n── Missing Values (encoded as '?') ──")
for col in df.columns:
    n_missing = (df[col] == '?').sum()
    if n_missing > 0:
        pct = 100 * n_missing / len(df)
        print(f"  {col}: {n_missing} ({pct:.1f}%)")

# ── 3. Plots ──────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Exploratory Data Analysis – Diabetes 130-US Hospitals', fontsize=14, fontweight='bold')

# Target distribution
ax = axes[0, 0]
counts = df['readmitted'].value_counts()
colors = ['#e74c3c', '#f39c12', '#27ae60']
bars = ax.bar(counts.index, counts.values, color=colors, edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 300,
            f'{val:,}\n({100*val/len(df):.1f}%)', ha='center', va='bottom', fontsize=9)
ax.set_title('Readmission Distribution', fontweight='bold')
ax.set_xlabel('Readmission Status')
ax.set_ylabel('Count')

# Age vs readmission
ax = axes[0, 1]
age_order = ['[0-10)','[10-20)','[20-30)','[30-40)','[40-50)','[50-60)','[60-70)','[70-80)','[80-90)','[90-100)']
age_read = df.groupby('age')['readmitted'].apply(lambda x: (x == '<30').mean()).reindex(age_order)
ax.bar(range(len(age_order)), age_read.values * 100, color='#3498db', edgecolor='white')
ax.set_xticks(range(len(age_order)))
ax.set_xticklabels(age_order, rotation=45, ha='right', fontsize=8)
ax.set_title('<30 Readmission Rate by Age Group', fontweight='bold')
ax.set_ylabel('Readmission Rate (%)')

# Time in hospital
ax = axes[0, 2]
for label, color, ls in [('<30', '#e74c3c', '-'), ('>30', '#f39c12', '--'), ('NO', '#27ae60', ':')]:
    vals = df[df['readmitted'] == label]['time_in_hospital']
    ax.hist(vals, bins=14, alpha=0.5, color=color, label=label, edgecolor='white', density=True, linestyle=ls)
ax.set_title('Time in Hospital by Readmission', fontweight='bold')
ax.set_xlabel('Days in Hospital')
ax.set_ylabel('Density')
ax.legend()

# Race readmission rate
ax = axes[1, 0]
race_read = df[df['race'] != '?'].groupby('race')['readmitted'].apply(lambda x: (x == '<30').mean()) * 100
race_read = race_read.sort_values(ascending=False)
ax.barh(race_read.index, race_read.values, color='#9b59b6', edgecolor='white')
ax.set_title('<30 Readmission Rate by Race', fontweight='bold')
ax.set_xlabel('Readmission Rate (%)')

# Number of medications
ax = axes[1, 1]
bp = ax.boxplot([df[df['readmitted'] == r]['num_medications'].values for r in ['<30', '>30', 'NO']],
                labels=['<30', '>30', 'NO'], patch_artist=True,
                boxprops=dict(facecolor='#3498db', alpha=0.7))
ax.set_title('Number of Medications by Readmission', fontweight='bold')
ax.set_xlabel('Readmission Status')
ax.set_ylabel('# Medications')

# Discharge disposition leakage
ax = axes[1, 2]
leaky_ids = [11, 13, 14, 19, 20, 21]
leaky_mask = df['discharge_disposition_id'].isin(leaky_ids)
ax.pie([leaky_mask.sum(), (~leaky_mask).sum()],
       labels=[f'Leaky rows\n({leaky_mask.sum():,})', f'Clean rows\n({(~leaky_mask).sum():,})'],
       colors=['#e74c3c', '#27ae60'], autopct='%1.1f%%', startangle=90)
ax.set_title('Data Leakage: Discharge Disposition', fontweight='bold')

plt.tight_layout()
plt.savefig('outputs/eda_overview.png', dpi=120, bbox_inches='tight')
plt.close()
print("\n✓ Saved outputs/eda_overview.png")

# Correlation heatmap for numeric features
numeric_cols = ['time_in_hospital','num_lab_procedures','num_procedures','num_medications',
                'number_outpatient','number_emergency','number_inpatient','number_diagnoses']
df['target_binary'] = (df['readmitted'] == '<30').astype(int)
corr = df[numeric_cols + ['target_binary']].corr()
fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            ax=ax, linewidths=0.5, square=True, cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Matrix – Numeric Features', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig('outputs/eda_correlation.png', dpi=120, bbox_inches='tight')
plt.close()
print("✓ Saved outputs/eda_correlation.png")

print("\n✓ EDA complete.")
