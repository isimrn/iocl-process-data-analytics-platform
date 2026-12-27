# Module 5: Statistical Process Control (SPC)

Reads `engineered_data.csv` (Module 1 output) and produces a complete
SPC analysis of the IOCL Catalytic Cracking Unit — control charts,
Western Electric rule violation detection, and Cp/Cpk capability indices
for all 11 key process parameters.

---

## Files

```
src/spc/
├── we_rules.py            Western Electric rule detector (pure logic, no I/O)
├── spc_engine.py          6-stage analysis pipeline
├── spc_visualize.py       Chart generator (14 PNGs)
└── README.md

data/processed/spc_outputs/
├── control_limits.csv     UCL/LCL/2σ/1σ limits for all 11 parameters
├── we_violations.csv      Every WE violation with timestamp, rule, value
├── capability_indices.csv Cp, Cpk, Cpu, Cpl, sigma level, PPM per parameter
├── spc_report.json        Full findings + violation breakdown + recommendations
└── charts/
    ├── control_chart_Product_Yield.png
    ├── control_chart_Reactor_Temperature.png
    ├── control_chart_Feed_Flow_Rate.png
    ├── control_chart_Conversion_Rate.png
    ├── control_chart_Reactor_Pressure.png
    ├── control_chart_Catalyst_to_Oil_Ratio.png
    ├── control_chart_Catalyst_Activity.png
    ├── control_chart_Energy_Consumption.png
    ├── control_chart_Air_Flow_Rate.png
    ├── control_chart_Regenerator_Temperature.png
    ├── control_chart_Emissions_NOx.png
    ├── capability_comparison.png
    ├── violation_heatmap.png
    └── ppm_comparison.png

tests/test_spc_engine.py   54 tests — all passing
```

---

## How to run

```bash
# Module 1 must have run first
python src/preprocessing/clean_data.py

# Run SPC analysis
python src/spc/spc_engine.py

# Generate all 14 charts
python src/spc/spc_visualize.py
```

---

## Architecture — three separate files, one clear job each

**`we_rules.py`** is a pure logic module — no file I/O, no pandas, no
matplotlib. It contains the `Violation` dataclass and four WE rule
detector functions that each accept a raw numpy array and return a list
of `Violation` objects. This makes the rule logic independently testable:
you can verify `check_rule_1([...])` returns the right violations without
running any pipeline at all. The engine imports from this file; the tests
test this file directly before testing the engine.

**`spc_engine.py`** orchestrates the 6-stage pipeline. It loads data,
calls `we_rules.py` to detect violations, computes Cp/Cpk from scipy,
classifies stability, and writes all outputs. The engine does not import
matplotlib — charts are completely separated so the analytical logic can
be tested without a display.

**`spc_visualize.py`** reads the engine's output CSVs from disk and
generates 14 charts. It never re-computes statistics — it only reads and
visualises. This means Member 6 (Dashboard) can replace this file with
interactive Plotly charts without touching any SPC logic.

---

## Pipeline stages

**Stage 1 — Load.** Reads `engineered_data.csv`, sorts chronologically.

**Stage 2 — Control limits.** For each of the 11 monitored parameters,
computes mean and σ from the full dataset. Control limits are set at
±1σ, ±2σ, ±3σ. These are statistical limits derived entirely from the
data — they represent the natural variation of the process, NOT the
engineering specification limits (those come in Stage 4).

**Stage 3 — WE violation detection.** Applies 4 Western Electric rules
to every parameter time-series:

| Rule | Pattern | What it signals |
|---|---|---|
| R1 | 1 point beyond ±3σ | Extreme outlier or sudden large shift |
| R2 | 2 of 3 consecutive beyond ±2σ same side | Sudden process level shift |
| R3 | 4 of 5 consecutive beyond ±1σ same side | Sustained drift toward limit |
| R4 | 8 consecutive on same side of mean | Mean shift, slow sustained drift |

Every violation is recorded with its timestamp, value, which rule
triggered, and which side of the mean it occurred on.

**Stage 4 — Capability analysis.** For every parameter with defined
engineering specification limits (LSL/USL), computes:
- `Cp` — potential capability (ignores centring)
- `Cpk` — actual capability (accounts for centring)
- `Cpu`, `Cpl` — one-sided capabilities
- `sigma_level` = Cpk × 3
- `ppm` — estimated defective parts per million

**Stage 5 — Stability classification.** Each parameter is classified as
`in_control`, `marginal`, or `out_of_control` based on violation rate
and whether R1 or R2 rules were triggered.

**Stage 6 — Save.** Writes 4 output files + generates `spc_report.json`
with ranked findings and recommendations.

---

## What was found in this dataset

| Finding | Value |
|---|---|
| Parameters monitored | 11 |
| Total WE violations | 314 |
| R1 violations (beyond 3σ) | **0** — no extreme outliers |
| R2 violations (2/3 beyond 2σ) | **0** — no sudden shifts |
| Dominant pattern | R3 (sustained 1σ drift) + R4 (mean drift) |
| Most violated parameter | Conversion_Rate (36 violations) |
| Best Cpk | Regenerator_Temperature — Cpk=1.14 (marginal) |
| Worst Cpk | Emissions_NOx — Cpk=0.55 (incapable) |
| Product_Yield Cpk | 0.574 → ~78,000 PPM defects |
| Average sigma level | 1.97σ (target ≥ 3σ for Six Sigma) |
| Parameters with Cpk ≥ 1.0 | 1 of 11 (Regenerator_Temperature only) |

**The key SPC finding:** All parameters are statistically *in control*
(zero 3σ breaches) yet nearly all are process-*incapable* (Cpk < 1.0).
This is the classic "stable but incapable" SPC finding. The process is
predictable and consistent — it consistently makes product outside spec.
The solution is not to look for special causes (there are none) but to
fundamentally reduce process variability through PID retuning, feed flow
control, and feedstock standardisation.

---

## How downstream modules use these outputs

```python
import pandas as pd, json
from config.settings import SPC_CAPABILITY_CSV, SPC_VIOLATIONS_CSV, SPC_REPORT_JSON

# Dashboard — read capability table for Cpk display
cap = pd.read_csv(SPC_CAPABILITY_CSV)

# Dashboard — show control chart violations
viols = pd.read_csv(SPC_VIOLATIONS_CSV)
yield_viols = viols[viols["parameter"] == "Product_Yield"]

# DMAIC module — read structured recommendations
with open(SPC_REPORT_JSON) as f:
    report = json.load(f)
print(report["recommendations"])
print(f"Overall sigma level: {report['overall_sigma_level']}")
```

---

## Next module

Module 6 — **DMAIC Dashboard**: the final integration layer. Reads the
output files from all 5 preceding modules (EDA, RCA, Bottleneck,
SPC) and renders them into a unified interactive dashboard using Plotly
Dash, with a DMAIC project tracker that ties all findings into structured
improvement actions.
