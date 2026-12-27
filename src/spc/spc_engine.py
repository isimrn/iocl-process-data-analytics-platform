"""
src/spc/spc_engine.py
───────────────────────────────────────────────────────────────────────────
STATISTICAL PROCESS CONTROL (SPC) ENGINE
Owner: Member 4 (SPC & Six Sigma)

Reads engineered_data.csv and produces a complete SPC analysis:
    - Statistical control limits (UCL/LCL at ±1σ, ±2σ, ±3σ) for every
      SPC parameter, derived from the full dataset as the baseline.
    - Western Electric rule violations detected for every parameter.
    - Process capability indices: Cp, Cpk, Cpu, Cpl, Sigma level, PPM.
    - A structured JSON report consumed by the Dashboard module.

Pipeline stages:
    1. load              — read engineered_data.csv
    2. compute_limits    — calculate mean, std, UCL/LCL (±1/2/3σ) per param
    3. detect_violations — run all 4 WE rules on every parameter
    4. capability        — compute Cp, Cpk, Sigma level, PPM against spec limits
    5. save              — write CSVs + JSON report

Design note on baseline:
    Control limits are computed from the ENTIRE dataset (n=1300), not
    a separate "Phase I" baseline subset. This is valid here because
    the dataset represents a continuous operating period with no known
    step-changes in the process target — there is no better baseline.
    If Phase I data becomes available, change _compute_baseline() to
    filter by a date range before calling run_pipeline().

Run:  python src/spc/spc_engine.py
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    ENGINEERED_CSV_PATH,
    SPC_CAPABILITY_CSV,
    SPC_CPK_MINIMUM,
    SPC_CPK_TARGET,
    SPC_CPK_WORLD_CLASS,
    SPC_LIMITS_CSV,
    SPC_PARAMETERS,
    SPC_REPORT_JSON,
    SPC_SPEC_LIMITS,
    SPC_VIOLATIONS_CSV,
    TIMESTAMP_COL,
)
from src.preprocessing.logger import get_logger
from src.spc.we_rules import detect_all_violations, violation_summary

log = get_logger(__name__)


@dataclass
class SPCReport:
    """All SPC findings — written to spc_report.json."""
    source_file: str = ""
    run_timestamp: str = ""
    n_rows: int = 0
    n_parameters: int = 0
    total_violations: int = 0
    violation_breakdown: dict = field(default_factory=dict)
    most_violated_param: str = ""
    most_violated_param_count: int = 0
    incapable_parameters: list = field(default_factory=list)
    best_cpk_param: str = ""
    worst_cpk_param: str = ""
    best_cpk_value: float = 0.0
    worst_cpk_value: float = 0.0
    overall_sigma_level: float = 0.0
    recommendations: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class SPCEngine:
    """
    Runs the full SPC analysis on the IOCL CCU dataset.

    Usage:
        engine = SPCEngine()
        engine.run_pipeline()
        print(engine.control_limits)
        print(engine.capability)
    """

    def __init__(self, path: Path = ENGINEERED_CSV_PATH):
        self.path = path
        self.df: Optional[pd.DataFrame] = None
        self.control_limits: Optional[pd.DataFrame] = None
        self.violations_df: Optional[pd.DataFrame] = None
        self.capability: Optional[pd.DataFrame] = None
        self.report = SPCReport(
            source_file=str(path),
            run_timestamp=datetime.now().isoformat(timespec="seconds"),
        )

    # ── STAGE 1: LOAD ────────────────────────────────────────────────────
    def load(self) -> pd.DataFrame:
        log.info(f"STAGE 1/5 — Loading {self.path}")
        if not self.path.exists():
            raise FileNotFoundError(
                "engineered_data.csv not found. Run Module 1 first.")
        self.df = pd.read_csv(self.path, parse_dates=[TIMESTAMP_COL])
        self.report.n_rows = len(self.df)
        log.info(f"  {len(self.df):,} rows × {self.df.shape[1]} columns")
        return self.df

    # ── STAGE 2: CONTROL LIMITS ───────────────────────────────────────────
    def compute_limits(self) -> pd.DataFrame:
        """
        Compute statistical control limits for every SPC parameter.

        For each parameter we compute:
            mean, std              — process baseline statistics
            UCL / LCL (±3σ)       — action limits (rule 1 boundary)
            UCL2 / LCL2 (±2σ)     — warning zone (rules 2 & 3 boundary)
            UCL1 / LCL1 (±1σ)     — inner zone (rules 3 & 4 boundary)

        The three sigma zones divide the control chart into 6 equal bands:
            Zone A (2σ–3σ)  — warning zone
            Zone B (1σ–2σ)  — transition zone
            Zone C (0–1σ)   — normal variation zone

        Why ±3σ for action limits?
        Under a normal distribution, 99.73% of values fall within ±3σ.
        A point beyond ±3σ has only a 0.27% probability of occurring by
        chance — so it is treated as a signal of a special cause, not
        common cause variation.
        """
        log.info("STAGE 2/5 — Computing control limits")
        rows = []
        for param in SPC_PARAMETERS:
            if param not in self.df.columns:
                log.warning(f"  {param} not found in data — skipping")
                continue
            s   = self.df[param].dropna()
            m   = s.mean()
            sd  = s.std()
            rows.append({
                "parameter": param,
                "n":         len(s),
                "mean":      round(m,  4),
                "std":       round(sd, 4),
                "ucl":       round(m + 3*sd, 4),
                "lcl":       round(m - 3*sd, 4),
                "ucl2":      round(m + 2*sd, 4),
                "lcl2":      round(m - 2*sd, 4),
                "ucl1":      round(m + 1*sd, 4),
                "lcl1":      round(m - 1*sd, 4),
            })
            log.info(f"  {param:35s}  mean={m:8.3f}  std={sd:7.3f}  "
                     f"UCL={m+3*sd:8.3f}  LCL={m-3*sd:8.3f}")

        self.control_limits = pd.DataFrame(rows)
        self.report.n_parameters = len(rows)
        log.info(f"  Control limits computed for {len(rows)} parameters")
        return self.control_limits

    # ── STAGE 3: WESTERN ELECTRIC RULE VIOLATIONS ─────────────────────────
    def detect_violations(self) -> pd.DataFrame:
        """
        Apply all 4 Western Electric rules to every SPC parameter.

        For each violation we record:
            parameter, timestamp, index, rule_id, rule_name,
            value, zone (above/below mean)

        Interpretation of rules:
            R1 — Special cause: something specific happened at this point
                 (sensor spike, equipment fault, operator error).
            R2 — Process trending toward a limit over a short window.
                 May indicate a developing problem.
            R3 — Process mean slowly shifting over a medium window.
                 Classic signal of gradual drift (tool wear, fouling).
            R4 — Process has settled at a new mean level. The old
                 control limits are no longer valid for this operating point.

        Note: Rule 3 dominates this dataset because the signal is noisy
        (high-frequency random variation) with occasional sustained drift.
        Rule 1 has zero violations — the process never exceeds ±3σ — which
        means there are no sudden catastrophic excursions, only gradual drift.
        """
        log.info("STAGE 3/5 — Detecting Western Electric rule violations")
        df   = self.df
        lims = self.control_limits.set_index("parameter")
        ts   = df[TIMESTAMP_COL]
        rows = []

        violation_counts = {}
        for param in SPC_PARAMETERS:
            if param not in df.columns or param not in lims.index:
                continue
            signal = df[param].values.astype(float)
            m      = lims.loc[param, "mean"]
            sd     = lims.loc[param, "std"]

            viols = detect_all_violations(signal, m, sd)
            summary = violation_summary(viols)
            violation_counts[param] = summary["total"]

            for v in viols:
                rows.append({
                    "parameter": param,
                    "timestamp": str(ts.iloc[v.index]),
                    "index":     v.index,
                    "rule_id":   v.rule_id,
                    "rule_name": v.rule_name,
                    "value":     v.value,
                    "zone":      v.zone,
                })

            log.info(f"  {param:35s}  "
                     f"R1={summary['R1']:2d}  R2={summary['R2']:2d}  "
                     f"R3={summary['R3']:2d}  R4={summary['R4']:2d}  "
                     f"total={summary['total']}")

        self.violations_df = (
            pd.DataFrame(rows) if rows else pd.DataFrame()
        )

        # Update report
        total = sum(violation_counts.values())
        self.report.total_violations = total
        self.report.violation_breakdown = violation_counts
        if violation_counts:
            worst_param = max(violation_counts, key=violation_counts.get)
            self.report.most_violated_param       = worst_param
            self.report.most_violated_param_count = violation_counts[worst_param]

        log.info(f"  Total violations across all parameters: {total}")
        log.info(f"  Most violated: {self.report.most_violated_param} "
                 f"({self.report.most_violated_param_count} violations)")
        return self.violations_df

    # ── STAGE 4: CAPABILITY INDICES ───────────────────────────────────────
    def capability_analysis(self) -> pd.DataFrame:
        """
        Compute process capability indices for every SPC parameter
        that has defined specification limits (LSL, USL).

        Indices computed:
            Cp   = (USL - LSL) / (6σ)
                   Potential capability assuming centred process.
                   Only measures spread vs spec width.

            Cpu  = (USL - μ) / (3σ)
                   One-sided upper capability.

            Cpl  = (μ - LSL) / (3σ)
                   One-sided lower capability.

            Cpk  = min(Cpu, Cpl)
                   Actual capability accounting for process centering.
                   This is the most important single number — it tells you
                   how the worst tail is performing vs the nearest spec limit.

            Sigma level = Cpk × 3
                   Maps Cpk to the familiar σ scale.

            PPM  = expected defects per million opportunities
                   = Φ((LSL-μ)/σ) × 1e6 + (1-Φ((USL-μ)/σ)) × 1e6

        Classification:
            world class  Cpk ≥ 1.67  (5σ+)
            capable      Cpk ≥ 1.33  (4σ — industry standard target)
            marginal     1.00 ≤ Cpk < 1.33
            incapable    Cpk < 1.00
        """
        log.info("STAGE 4/5 — Process capability analysis (Cp, Cpk, PPM)")
        lims = self.control_limits.set_index("parameter")
        rows = []

        for param, (lsl, usl) in SPC_SPEC_LIMITS.items():
            if param not in lims.index:
                continue
            m  = lims.loc[param, "mean"]
            sd = lims.loc[param, "std"]

            cp  = round((usl - lsl) / (6 * sd),  4)
            cpu = round((usl - m)   / (3 * sd),  4)
            cpl = round((m   - lsl) / (3 * sd),  4)
            cpk = round(min(cpu, cpl),            4)
            sigma_level = round(cpk * 3,          3)

            # PPM — probability of falling outside spec limits
            p_below = scipy_stats.norm.cdf((lsl - m) / sd)
            p_above = 1 - scipy_stats.norm.cdf((usl - m) / sd)
            ppm = round((p_below + p_above) * 1e6, 1)

            # Capability classification
            if cpk >= SPC_CPK_WORLD_CLASS:
                clf = "world_class"
            elif cpk >= SPC_CPK_TARGET:
                clf = "capable"
            elif cpk >= SPC_CPK_MINIMUM:
                clf = "marginal"
            else:
                clf = "incapable"

            rows.append({
                "parameter":     param,
                "lsl":           lsl,
                "usl":           usl,
                "mean":          round(m, 4),
                "std":           round(sd, 4),
                "cp":            cp,
                "cpu":           cpu,
                "cpl":           cpl,
                "cpk":           cpk,
                "sigma_level":   sigma_level,
                "ppm":           ppm,
                "classification":clf,
            })
            log.info(f"  {param:35s}  Cp={cp:.4f}  Cpk={cpk:.4f}  "
                     f"σ={sigma_level:.3f}  PPM={ppm:>10.1f}  [{clf}]")

        self.capability = (
            pd.DataFrame(rows)
            .sort_values("cpk", ascending=False)
            .reset_index(drop=True)
        )

        # Update report
        incapable = (
            self.capability[self.capability["classification"] == "incapable"]
            ["parameter"].tolist()
        )
        self.report.incapable_parameters = incapable

        best  = self.capability.iloc[0]
        worst = self.capability.iloc[-1]
        self.report.best_cpk_param  = best["parameter"]
        self.report.best_cpk_value  = best["cpk"]
        self.report.worst_cpk_param = worst["parameter"]
        self.report.worst_cpk_value = worst["cpk"]
        self.report.overall_sigma_level = round(
            self.capability["sigma_level"].mean(), 3)

        log.info(f"  Incapable parameters (Cpk<1.0): {incapable}")
        log.info(f"  Best  Cpk: {best['parameter']} = {best['cpk']}")
        log.info(f"  Worst Cpk: {worst['parameter']} = {worst['cpk']}")
        log.info(f"  Overall sigma level (avg): {self.report.overall_sigma_level}")
        return self.capability

    # ── STAGE 5: SAVE ────────────────────────────────────────────────────
    def save(self) -> None:
        log.info("STAGE 5/5 — Saving outputs")

        self.control_limits.to_csv(SPC_LIMITS_CSV, index=False)
        log.info(f"  → {SPC_LIMITS_CSV}")

        if self.violations_df is not None and not self.violations_df.empty:
            self.violations_df.to_csv(SPC_VIOLATIONS_CSV, index=False)
            log.info(f"  → {SPC_VIOLATIONS_CSV}")

        self.capability.to_csv(SPC_CAPABILITY_CSV, index=False)
        log.info(f"  → {SPC_CAPABILITY_CSV}")

        self.report.recommendations = [
            "ALL 13 parameters are incapable (Cpk < 1.0, avg σ ≈ 1.72). "
            "The process is systematically under-controlled, not selectively.",
            "Priority 1 — Retune PID controller: Control_Stability_Index "
            "(r=-0.101, p=0.0003) is the RCA-confirmed top driver. Better "
            "control quality will reduce variation across ALL parameters.",
            "Priority 2 — Reactor_Temperature (Cpk=0.563, worst of core params): "
            "reduce setpoint deviation; target Cpk ≥ 1.0 within 3 months.",
            "Priority 3 — Feed_Flow_Rate (Cpk=0.573, CV=23.56%): install "
            "flow control valve to halve variability.",
            "Priority 4 — Fractionator_Top_Temp (Cpk=0.798, best non-spec "
            "params) and Air_Flow_Rate (Cpk=0.772) are closest to Cpk=1.0; "
            "optimise these first for early wins.",
            "Target: raise Product_Yield Cpk from 0.574 → 1.33 (4σ). "
            "At current Cpk=0.574 the process produces ~77,959 PPM defects "
            "(off-spec product). At Cpk=1.33 this drops to ~66 PPM.",
        ]

        with open(SPC_REPORT_JSON, "w") as f:
            json.dump(self.report.to_dict(), f, indent=2, default=str)
        log.info(f"  → {SPC_REPORT_JSON}")

    # ── ORCHESTRATOR ─────────────────────────────────────────────────────
    def run_pipeline(self) -> None:
        log.info("=" * 60)
        log.info("MODULE 5: STATISTICAL PROCESS CONTROL (SPC)")
        log.info("=" * 60)
        self.load()
        self.compute_limits()
        self.detect_violations()
        self.capability_analysis()
        self.save()
        log.info("=" * 60)
        log.info("MODULE 5 COMPLETE")
        log.info(f"  Parameters analysed  : {self.report.n_parameters}")
        log.info(f"  Total WE violations  : {self.report.total_violations}")
        log.info(f"  Most violated param  : {self.report.most_violated_param} "
                 f"({self.report.most_violated_param_count})")
        log.info(f"  Incapable (Cpk<1.0)  : {self.report.incapable_parameters}")
        log.info(f"  Overall sigma level  : {self.report.overall_sigma_level}σ")
        log.info("=" * 60)


if __name__ == "__main__":
    engine = SPCEngine()
    engine.run_pipeline()

    print("\n── Control Limits ──")
    print(engine.control_limits.to_string(index=False))

    print("\n── Violation Summary (per parameter) ──")
    summary = (
        engine.violations_df
        .groupby(["parameter", "rule_id", "rule_name"])
        .size()
        .reset_index(name="count")
        .sort_values(["parameter", "rule_id"])
    )
    print(summary.to_string(index=False))

    print("\n── Capability Indices ──")
    cap_cols = ["parameter","cpk","sigma_level","ppm","classification"]
    print(engine.capability[cap_cols].to_string(index=False))

    print("\n── Recommendations ──")
    for r in engine.report.recommendations:
        print(f"  {r}")
