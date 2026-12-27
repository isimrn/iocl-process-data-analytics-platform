# IOCL Process Data Analytics Platform

**An Industrial Process Intelligence Platform for Catalytic Cracking Unit Operations**

A Python-based Six Sigma analytics platform designed around catalytic cracking unit operations at Panipat Refinery. The platform integrates Exploratory Data Analysis (EDA), Root Cause Analysis (RCA), Bottleneck Detection, and Statistical Process Control (SPC) to identify process inefficiencies, investigate performance variations, and support data-driven operational improvement.

The project applies industrial analytics techniques and Six Sigma methodologies to transform process data into actionable insights.

**Dataset:** Kaggle-sourced catalytic cracking dataset (used for analytical and demonstration purposes; not proprietary IOCL historian data).

---

## Key Features

### 1. Data Preprocessing
- Data cleaning and validation.
- Missing-value and data-quality assessment.
- Feature engineering.
- Preparation of structured process data for downstream analytics.

### 2. Exploratory Data Analysis (EDA)
- Descriptive and shift-wise statistical analysis.
- Correlation analysis between process parameters.
- Disturbance impact analysis.
- Identification of significant process variations and patterns.

### 3. Root Cause Analysis (RCA)
- Correlation-based root cause investigation.
- Pareto analysis for prioritizing contributing factors.
- Fishbone analysis for cause categorization.
- Change-point detection for identifying process shifts.
- Automated RCA reports and visualizations.

### 4. Bottleneck Detection and Analysis
- Coefficient of Variation (CV) analysis.
- Process-stage performance comparison.
- Identification of operational bottlenecks.
- What-if scenario analysis for evaluating improvement opportunities.

### 5. Statistical Process Control (SPC)
- Statistical control limits.
- Western Electric (WE) rule-based violation detection.
- Process capability analysis.
- Cp and Cpk calculations.
- Sigma-level and PPM defect estimation.

### 6. Interactive Analytics Dashboard
A consolidated interactive HTML dashboard presenting process performance indicators, analytical findings, bottleneck rankings, RCA results, and SPC insights.

**Dashboard location:** `data/processed/dashboard.html`

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Statistical Analysis | SciPy |
| Data Visualization | Matplotlib |
| Process Improvement | Six Sigma, SPC, RCA |
| Testing | Pytest |
| Dashboard | HTML, CSS, JavaScript |

---

## Project Architecture

```text
iocl-platform/
│
├── run_pipeline.py
├── requirements.txt
├── README.md
│
├── config/
│   └── settings.py
│
├── data/
│   └── processed/
│       └── dashboard.html
│
├── src/
│   ├── preprocessing/
│   │   ├── clean_data.py
│   │   └── logger.py
│   │
│   ├── eda/
│   │   └── explore_data.py
│   │
│   ├── rca/
│   │   ├── rca_engine.py
│   │   ├── changepoint.py
│   │   └── rca_visualize.py
│   │
│   ├── bottleneck/
│   │   ├── bottleneck_engine.py
│   │   └── bottleneck_visualize.py
│   │
│   ├── spc/
│   │   ├── spc_engine.py
│   │   ├── we_rules.py
│   │   └── spc_visualize.py
│   │
│   └── dashboard/
│
└── tests/
    ├── test_rca_engine.py
    ├── test_bottleneck_engine.py
    └── test_spc_engine.py
```

---

## Analytical Modules and Outputs

| Module | Key Outputs |
|---|---|
| Data Preprocessing | Cleaned data, engineered features, data-quality report |
| EDA | Summary statistics, shift-wise statistics, correlation matrix, disturbance impact |
| Root Cause Analysis | Correlation rankings, Pareto analysis, fishbone report, change-points |
| Bottleneck Analysis | CV rankings, stage analysis, what-if scenarios |
| Statistical Process Control | Control limits, WE violations, capability indices |
| Interactive Dashboard | Consolidated visualization of process analytics and findings |

*Intermediate datasets and generated analysis outputs are excluded from the public repository. The interactive dashboard is retained.*

---

## Key Analytical Findings

The analysis identified several areas of process instability and opportunities for operational improvement.

| Performance Indicator | Observed Value | Reference Target |
|---|---:|---:|
| Average Product Yield | 49.75% | ≥ 55% |
| Process Cpk | 0.574 | ≥ 1.33 |
| Sigma Level | 1.72σ | ≥ 3σ |
| Estimated PPM Defects | 78,000 | ≤ 66 |
| Western Electric Violations | 314 (R3/R4) | 0 |
| R1 Violations | 0 | 0 |
| Strongest Correlation-Based RCA Factor | Control_Stability_Index (r = −0.101) | — |
| Primary Bottleneck | Feed_Flow_Rate (CV = 23.56%) | CV ≤ 12% |

### Key Insights

- **Product Yield:** The average yield of 49.75% is below the defined reference target, indicating scope for process improvement.
- **Process Capability:** A Cpk of 0.574 indicates that the process does not consistently meet the defined specification limits.
- **Process Stability:** Western Electric rule violations highlight patterns requiring further investigation.
- **Bottleneck Identification:** Feed Flow Rate exhibits the highest identified variability, with a CV of 23.56%.
- **Root Cause Investigation:** Control Stability Index emerged as the strongest correlation-based factor in the analysis, although its correlation is weak (r = −0.101).

*All reported values are analytical outputs from the Kaggle-sourced dataset and are not verified measurements from IOCL refinery operations. Reference targets are analytical benchmarks used in this project.*

---

## Installation and Execution

### Prerequisites
- Python 3.10 or later
- Git

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd iocl-platform
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Obtain the dataset

The original Kaggle dataset is not distributed with this repository.

Obtain the corresponding dataset from its Kaggle source and place it at:

```text
data/raw/catalytic_cracking_dataset.csv
```

### 5. Execute the analytics pipeline

```bash
python run_pipeline.py
```

### 6. Launch the dashboard

```bash
open data/processed/dashboard.html
```

---

## Testing

Run the project test suite using:

```bash
python -m pytest tests/
```

---

## Project Objectives

- Apply statistical analysis to industrial process data.
- Identify process inefficiencies and operational bottlenecks.
- Investigate potential contributors to process variation.
- Evaluate process stability and capability using Six Sigma methodologies.
- Develop an integrated analytics platform to support data-driven process improvement.

---

## Disclaimer

This is an independent educational and analytical project developed using a publicly sourced Kaggle dataset. It is not an official Indian Oil Corporation Limited (IOCL) software system and does not contain confidential or proprietary refinery historian data.

The analytical results should not be interpreted as verified operational findings from Panipat Refinery.

pip install pandas numpy scipy matplotlib
open data/processed/dashboard.html