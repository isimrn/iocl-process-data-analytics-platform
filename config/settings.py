"""
config/settings.py  —  Single source of truth for the whole project.
Every module imports paths and constants from here instead of hardcoding.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent.parent
DATA_DIR      = ROOT / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
LOGS_DIR      = ROOT / "logs"

RAW_CSV_PATH        = RAW_DIR  / "catalytic_cracking_dataset.csv"
CLEANED_CSV_PATH    = PROCESSED_DIR / "cleaned_data.csv"
ENGINEERED_CSV_PATH = PROCESSED_DIR / "engineered_data.csv"
QUALITY_REPORT_PATH = PROCESSED_DIR / "data_quality_report.json"

EDA_OUTPUT_DIR        = PROCESSED_DIR / "eda_outputs"
EDA_SUMMARY_STATS_CSV = EDA_OUTPUT_DIR / "summary_statistics.csv"
EDA_SHIFT_STATS_CSV   = EDA_OUTPUT_DIR / "shift_wise_statistics.csv"
EDA_DISTURBANCE_CSV   = EDA_OUTPUT_DIR / "disturbance_impact.csv"
EDA_CORRELATION_CSV   = EDA_OUTPUT_DIR / "correlation_matrix.csv"
EDA_REPORT_JSON       = EDA_OUTPUT_DIR / "eda_report.json"
EDA_CHARTS_DIR        = EDA_OUTPUT_DIR / "charts"

RCA_OUTPUT_DIR       = PROCESSED_DIR / "rca_outputs"
RCA_CORRELATION_CSV  = RCA_OUTPUT_DIR / "rca_correlations.csv"
RCA_PARETO_CSV       = RCA_OUTPUT_DIR / "rca_pareto.csv"
RCA_CHANGEPOINTS_CSV = RCA_OUTPUT_DIR / "rca_changepoints.csv"
RCA_FISHBONE_JSON    = RCA_OUTPUT_DIR / "rca_fishbone.json"
RCA_REPORT_JSON      = RCA_OUTPUT_DIR / "rca_report.json"
RCA_CHARTS_DIR       = RCA_OUTPUT_DIR / "charts"

for _d in (PROCESSED_DIR, LOGS_DIR,
           EDA_OUTPUT_DIR, EDA_CHARTS_DIR,
           RCA_OUTPUT_DIR, RCA_CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── Column groups ──────────────────────────────────────────────────────
TIMESTAMP_COL = "Timestamp"

NUMERIC_COLUMNS = [
    "Reactor_Temperature","Regenerator_Temperature","Reactor_Pressure",
    "Feed_Flow_Rate","Catalyst_to_Oil_Ratio","Catalyst_Activity",
    "Air_Flow_Rate","Fractionator_Top_Temp","Fractionator_Bottom_Temp",
    "Feedstock_Quality_Index","Setpoint_Reactor_Temp",
    "Setpoint_Regenerator_Temp","PID_Kp","PID_Ki","PID_Kd",
    "Fuzzy_Adjustment_Factor","Product_Yield","Conversion_Rate",
    "Energy_Consumption","Emissions_NOx","Emissions_SOx",
    "Control_Stability_Index","Reward_Score",
]
BINARY_FLAG_COLUMNS  = ["Feed_Change_Event","Catalyst_Replacement"]
CATEGORICAL_COLUMNS  = ["External_Disturbance_Type"]
DISTURBANCE_FILL     = "Normal"
EXPECTED_INTERVAL_MIN = 5

VALID_RANGES = {
    "Reactor_Temperature":       (400, 650),
    "Regenerator_Temperature":   (550, 850),
    "Reactor_Pressure":          (50,  350),
    "Feed_Flow_Rate":            (20,  160),
    "Catalyst_to_Oil_Ratio":     (2,   10),
    "Catalyst_Activity":         (40,  100),
    "Air_Flow_Rate":             (30000, 100000),
    "Fractionator_Top_Temp":     (100, 250),
    "Fractionator_Bottom_Temp":  (250, 400),
    "Feedstock_Quality_Index":   (0,   1.2),
    "Setpoint_Reactor_Temp":     (450, 600),
    "Setpoint_Regenerator_Temp": (600, 800),
    "PID_Kp":                    (0,   3),
    "PID_Ki":                    (0,   1),
    "PID_Kd":                    (0,   0.2),
    "Fuzzy_Adjustment_Factor":   (0.5, 1.5),
    "Product_Yield":             (0,   100),
    "Conversion_Rate":           (0,   100),
    "Energy_Consumption":        (0,   400),
    "Emissions_NOx":             (0,   300),
    "Emissions_SOx":             (0,   150),
    "Control_Stability_Index":   (0,   1),
    "Reward_Score":              (0,   1),
}

# ── EDA settings ──────────────────────────────────────────────────────
TARGET_COLUMNS      = ["Product_Yield","Conversion_Rate"]
KEY_PROCESS_PARAMS  = [
    "Reactor_Temperature","Regenerator_Temperature","Reactor_Pressure",
    "Feed_Flow_Rate","Catalyst_to_Oil_Ratio","Catalyst_Activity",
    "Air_Flow_Rate","Fractionator_Top_Temp","Fractionator_Bottom_Temp",
    "Feedstock_Quality_Index","Energy_Consumption","Emissions_NOx","Emissions_SOx",
]
EDA_DISTURBANCE_COL = "External_Disturbance_Type"
EDA_SHIFT_COL       = "Shift"

# ── RCA settings ───────────────────────────────────────────────────────
RCA_TARGET = "Product_Yield"

RCA_CANDIDATE_COLUMNS = [
    "Reactor_Temperature","Regenerator_Temperature","Reactor_Pressure",
    "Feed_Flow_Rate","Catalyst_to_Oil_Ratio","Catalyst_Activity",
    "Air_Flow_Rate","Fractionator_Top_Temp","Fractionator_Bottom_Temp",
    "Feedstock_Quality_Index","Setpoint_Reactor_Temp","Setpoint_Regenerator_Temp",
    "PID_Kp","PID_Ki","PID_Kd","Fuzzy_Adjustment_Factor",
    "Energy_Consumption","Emissions_NOx","Emissions_SOx",
    "Control_Stability_Index","Reward_Score",
    "Reactor_Temp_Deviation","Regenerator_Temp_Deviation",
]

# PELT: penalty and smoothing window tuned to this 1300-row, 5-min dataset.
# window=24 (2 hrs) suppresses measurement noise; penalty=100 gives 3-6 breaks.
CHANGEPOINT_PENALTY       = 100
CHANGEPOINT_SMOOTH_WINDOW = 24

# Fishbone 6M mapping — which parameters belong to each cause category
FISHBONE_MAPPING = {
    "Machine": [
        "Reactor_Temperature","Reactor_Pressure",
        "Regenerator_Temperature","Fractionator_Top_Temp","Fractionator_Bottom_Temp",
    ],
    "Method": [
        "PID_Kp","PID_Ki","PID_Kd",
        "Fuzzy_Adjustment_Factor","Control_Stability_Index",
        "Reactor_Temp_Deviation","Regenerator_Temp_Deviation",
    ],
    "Material": [
        "Feedstock_Quality_Index","Catalyst_Activity",
        "Catalyst_to_Oil_Ratio","Feed_Flow_Rate",
    ],
    "Manpower": [
        "Feed_Change_Event","Catalyst_Replacement",
    ],
    "Measurement": [
        "Reward_Score","Control_Stability_Index","Air_Flow_Rate",
    ],
    "Mother Nature": [
        "External_Disturbance_Type",
    ],
}

# ── Module 4: Bottleneck Detection paths ──────────────────────────────
BOTTLENECK_OUTPUT_DIR     = PROCESSED_DIR / "bottleneck_outputs"
BOTTLENECK_CV_CSV         = BOTTLENECK_OUTPUT_DIR / "cv_ranking.csv"
BOTTLENECK_STAGE_CSV      = BOTTLENECK_OUTPUT_DIR / "stage_analysis.csv"
BOTTLENECK_WHATIF_CSV     = BOTTLENECK_OUTPUT_DIR / "whatif_scenarios.csv"
BOTTLENECK_REPORT_JSON    = BOTTLENECK_OUTPUT_DIR / "bottleneck_report.json"
BOTTLENECK_CHARTS_DIR     = BOTTLENECK_OUTPUT_DIR / "charts"

for _d in (BOTTLENECK_OUTPUT_DIR, BOTTLENECK_CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Process stages — used by bottleneck module to group parameters
PROCESS_STAGES = {
    "Stage 1 — Feed Preparation": [
        "Feed_Flow_Rate", "Catalyst_to_Oil_Ratio",
        "Feedstock_Quality_Index", "Catalyst_Activity",
    ],
    "Stage 2 — Reaction": [
        "Reactor_Temperature", "Reactor_Pressure",
        "Air_Flow_Rate", "Regenerator_Temperature",
    ],
    "Stage 3 — Separation & Recovery": [
        "Fractionator_Top_Temp", "Fractionator_Bottom_Temp",
        "Energy_Consumption",
    ],
    "Control System": [
        "PID_Kp", "PID_Ki", "PID_Kd",
        "Fuzzy_Adjustment_Factor", "Control_Stability_Index",
    ],
}

# Columns excluded from CV ranking because they oscillate around zero
# (deviation columns — their CV is meaningless as a bottleneck metric)
BOTTLENECK_EXCLUDE_FROM_CV = [
    "Reactor_Temp_Deviation", "Regenerator_Temp_Deviation",
    "Hour", "Day", "Is_Disturbed",
    "Feed_Change_Event", "Catalyst_Replacement",
]

# CV% threshold above which a parameter is classified as a bottleneck
BOTTLENECK_CV_THRESHOLD = 15.0

# What-if scenarios: parameter → (current_cv_pct, target_cv_pct)
WHATIF_SCENARIOS = {
    "Feed_Flow_Rate":       (23.56, 12.0),
    "Energy_Consumption":   (19.31, 10.0),
    "Catalyst_to_Oil_Ratio":(19.15, 10.0),
    "Reactor_Pressure":     (14.46,  8.0),
    "Catalyst_Activity":    (14.46,  8.0),
}

# ── Module 5: SPC paths ────────────────────────────────────────────────
SPC_OUTPUT_DIR       = PROCESSED_DIR / "spc_outputs"
SPC_LIMITS_CSV       = SPC_OUTPUT_DIR / "control_limits.csv"
SPC_VIOLATIONS_CSV   = SPC_OUTPUT_DIR / "we_violations.csv"
SPC_CAPABILITY_CSV   = SPC_OUTPUT_DIR / "capability_indices.csv"
SPC_REPORT_JSON      = SPC_OUTPUT_DIR / "spc_report.json"
SPC_CHARTS_DIR       = SPC_OUTPUT_DIR / "charts"

for _d in (SPC_OUTPUT_DIR, SPC_CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Parameters to build SPC charts for (priority order)
SPC_PARAMETERS = [
    "Product_Yield", "Conversion_Rate",
    "Reactor_Temperature", "Regenerator_Temperature",
    "Reactor_Pressure", "Feed_Flow_Rate",
    "Catalyst_to_Oil_Ratio", "Catalyst_Activity",
    "Energy_Consumption", "Air_Flow_Rate",
    "Fractionator_Top_Temp", "Fractionator_Bottom_Temp",
    "Feedstock_Quality_Index",
]

# Engineering specification limits (LSL, USL) per parameter
# These are the customer/process-design limits — distinct from statistical
# control limits (UCL/LCL) which are computed from the data itself.
SPC_SPEC_LIMITS = {
    "Product_Yield":           (40.0,   60.0),
    "Conversion_Rate":         (70.0,   90.0),
    "Reactor_Temperature":     (480.0,  560.0),
    "Regenerator_Temperature": (620.0,  760.0),
    "Reactor_Pressure":        (150.0,  250.0),
    "Feed_Flow_Rate":          (50.0,   120.0),
    "Catalyst_to_Oil_Ratio":   (4.0,    8.0),
    "Catalyst_Activity":       (60.0,   100.0),
    "Energy_Consumption":      (100.0,  200.0),
    "Air_Flow_Rate":           (45000,  85000),
    "Fractionator_Top_Temp":   (140.0,  210.0),
    "Fractionator_Bottom_Temp":(300.0,  375.0),
    "Feedstock_Quality_Index": (0.6,    1.0),
}

# Cpk thresholds used to classify process capability
SPC_CPK_WORLD_CLASS = 1.67
SPC_CPK_TARGET      = 1.33
SPC_CPK_MINIMUM     = 1.00

# ── Module 5: SPC paths ────────────────────────────────────────────────
SPC_OUTPUT_DIR        = PROCESSED_DIR / "spc_outputs"
SPC_LIMITS_CSV        = SPC_OUTPUT_DIR / "control_limits.csv"
SPC_VIOLATIONS_CSV    = SPC_OUTPUT_DIR / "we_violations.csv"
SPC_CAPABILITY_CSV    = SPC_OUTPUT_DIR / "capability_indices.csv"
SPC_REPORT_JSON       = SPC_OUTPUT_DIR / "spc_report.json"
SPC_CHARTS_DIR        = SPC_OUTPUT_DIR / "charts"

for _d in (SPC_OUTPUT_DIR, SPC_CHARTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Parameters monitored by SPC (ordered by analytical priority)
SPC_PARAMETERS = [
    "Product_Yield", "Conversion_Rate",
    "Reactor_Temperature", "Reactor_Pressure",
    "Feed_Flow_Rate", "Catalyst_to_Oil_Ratio",
    "Catalyst_Activity", "Energy_Consumption",
    "Air_Flow_Rate", "Regenerator_Temperature",
    "Emissions_NOx",
]

# Engineering specification limits (LSL, USL) for capability study
SPC_SPEC_LIMITS = {
    "Product_Yield":           (40.0,  60.0),
    "Conversion_Rate":         (70.0,  90.0),
    "Reactor_Temperature":     (480.0, 560.0),
    "Reactor_Pressure":        (150.0, 250.0),
    "Feed_Flow_Rate":          (50.0,  120.0),
    "Catalyst_to_Oil_Ratio":   (3.0,   8.0),
    "Catalyst_Activity":       (60.0,  100.0),
    "Energy_Consumption":      (100.0, 200.0),
    "Air_Flow_Rate":           (40000, 90000),
    "Regenerator_Temperature": (600.0, 800.0),
    "Emissions_NOx":           (50.0,  150.0),
}

# Capability interpretation thresholds (industry standard)
# Cpk >= 1.67  → World class
# Cpk >= 1.33  → Capable (Six Sigma target)
# Cpk >= 1.00  → Marginally capable
# Cpk <  1.00  → Incapable (process cannot meet specs)
SPC_CPK_THRESHOLDS = {
    "world_class":  1.67,
    "capable":      1.33,
    "marginal":     1.00,
}
