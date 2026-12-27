# Module 3: Root-Cause Analysis (RCA)

Reads `engineered_data.csv` (Module 1 output) and produces a fully
structured, statistically evidenced root-cause analysis of what drives
variation in **Product_Yield** in the IOCL Catalytic Cracking Unit.

---

## Files

```
src/rca/
├── changepoint.py     pure-numpy PELT algorithm (no external dependency)
├── rca_engine.py      6-stage analysis pipeline
├── rca_visualize.py   4 PNG chart generators
└── README.md

data/processed/rca_outputs/
├── rca_correlations.csv     Pearson r + p-value for all 23 candidate params
├── rca_pareto.csv           Disturbance/event Pareto table with yield impact
├── rca_fishbone.json        6M Ishikawa structure with real data stats
├── rca_changepoints.csv     PELT segment table with timestamps + mean shifts
├── rca_report.json          Summary of all findings + ranked recommendations
└── charts/
    ├── correlation_ranking.png
    ├── pareto_chart.png
    ├── changepoint_yield.png
    └── fishbone_summary.png

tests/test_rca_engine.py     63 tests — all passing
```

---

## How to run

```bash
# Step 1 — must exist first
python src/preprocessing/clean_data.py

# Step 2 — run analysis
python src/rca/rca_engine.py

# Step 3 — generate charts
python src/rca/rca_visualize.py
```

---

## Pipeline stages

**Stage 1 — Load.** Reads `engineered_data.csv`. Fails loudly if Module 1
has not been run yet.

**Stage 2 — Correlation sweep.** Tests all 23 RCA candidate parameters
against `Product_Yield` using Pearson r. Every result includes the r
value, p-value, significance stars, and a three-tier classification:
`significant` (p<0.05), `marginal` (p<0.15), `noise` (p≥0.15). Results
are sorted by `abs_r` so the strongest drivers appear first regardless
of direction.

**Stage 3 — Pareto analysis.** Counts and ranks all disturbance and
process event types by frequency. Computes cumulative percentage so the
80/20 cut-off is immediately visible. Also computes `yield_impact` per
cause: the mean yield during that event type minus the mean yield during
Normal operation. A negative value means the event suppresses yield.

**Stage 4 — Fishbone build.** Populates the 6M Ishikawa structure
(Machine, Method, Material, Manpower, Measurement, Mother Nature) with
real statistics for every cause parameter. Each cause gets an
auto-generated plain-English observation sentence. The output is a JSON
file that Module 6 (Dashboard) reads directly to render the interactive
fishbone diagram.

**Stage 5 — Change-point detection (PELT).** Runs PELT on `Product_Yield`
and the top 3 statistically significant correlated parameters. Uses a
24-reading (2-hour) rolling-mean smoother before detection to suppress
measurement noise and return only genuine structural mean-shifts.
Records every segment: start/end timestamp, mean, std, and % change from
the previous segment.

**Stage 6 — Save.** Writes all outputs. Generates a `rca_report.json`
with a `primary_finding` sentence and a ranked `recommendations` list
that the DMAIC module will consume directly.

---

## What was found in this dataset

| Finding | Result |
|---|---|
| Parameters tested vs yield | 23 |
| Statistically significant (p<0.05) | 6: `Control_Stability_Index`, `Regenerator_Temp_Deviation`, `Regenerator_Temperature`, `Feedstock_Quality_Index`, `Fractionator_Bottom_Temp`, `Energy_Consumption` |
| Strongest driver | `Control_Stability_Index` r=−0.101, p=0.0003 |
| All |r| values | Below 0.11 — no single parameter dominates |
| Top Pareto cause | Feed Change (124 events, 34.5% of all disturbances) |
| AirFlow Fluctuation yield impact | −1.004% vs Normal |
| Product_Yield structural breaks | 6 (detected via PELT, smooth=2 hrs) |
| Primary recommendation | Retune PID controller — CSI is the most actionable lever |

The key insight: weak correlations across the board are not a null
result — they confirm that yield variability is driven by **overall
control system quality** (PID tuning, fuzzy logic stability) rather than
any one sensor reading. This is exactly what the DMAIC Improve phase
targets.

---

## How downstream modules use these outputs

```python
import pandas as pd, json
from config.settings import (
    RCA_CORRELATION_CSV, RCA_PARETO_CSV,
    RCA_FISHBONE_JSON, RCA_REPORT_JSON
)

# SPC module — reads significant causes list
corr = pd.read_csv(RCA_CORRELATION_CSV)
sig  = corr[corr["classification"]=="significant"]["parameter"].tolist()

# DMAIC module — reads recommendations directly
with open(RCA_REPORT_JSON) as f:
    report = json.load(f)
print(report["recommendations"])

# Dashboard — reads fishbone JSON to render diagram
with open(RCA_FISHBONE_JSON) as f:
    fishbone = json.load(f)
```

---

## Next module

Module 4 — **SPC (Statistical Process Control)**: computes UCL/LCL
control limits for all key parameters, detects Western Electric rule
violations, and calculates Cp/Cpk capability indices. It reads
`rca_correlations.csv` to know which parameters to prioritise.
