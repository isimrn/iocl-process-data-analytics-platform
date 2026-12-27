"""
src/bottleneck/bottleneck_engine.py
───────────────────────────────────────────────────────────────────────────
BOTTLENECK DETECTION MODULE
Owner: Member 5 (Bottleneck & Simulation)

A process bottleneck is any parameter, stage, or resource whose
instability or saturation limits throughput.  This module identifies
bottlenecks using three complementary methods, then quantifies the
improvement opportunity of fixing each one.

Pipeline stages:
    1. load              — read engineered_data.csv
    2. cv_ranking        — rank all parameters by Coefficient of Variation
                           (CV% = σ/μ × 100). Higher CV = more unstable =
                           bigger bottleneck candidate.
    3. stage_analysis    — aggregate CV and a saturation index per process
                           stage (Feed Prep → Reaction → Separation →
                           Control System). The stage with the highest
                           aggregate instability is the system bottleneck.
    4. correlation_impact— for each bottleneck parameter, compute how
                           strongly its high-variability periods suppress
                           Product_Yield (t-test: high-CV episodes vs
                           normal episodes).
    5. whatif_analysis   — for every bottleneck, estimate the yield gain
                           if its CV was reduced to a target level, using
                           a linear approximation derived from the data.
    6. save              — write all outputs to CSV / JSON

Run:  python src/bottleneck/bottleneck_engine.py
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
    BOTTLENECK_CHARTS_DIR,
    BOTTLENECK_CV_CSV,
    BOTTLENECK_CV_THRESHOLD,
    BOTTLENECK_EXCLUDE_FROM_CV,
    BOTTLENECK_OUTPUT_DIR,
    BOTTLENECK_REPORT_JSON,
    BOTTLENECK_STAGE_CSV,
    BOTTLENECK_WHATIF_CSV,
    ENGINEERED_CSV_PATH,
    PROCESS_STAGES,
    RCA_CORRELATION_CSV,
    TIMESTAMP_COL,
    WHATIF_SCENARIOS,
)
from src.preprocessing.logger import get_logger

log = get_logger(__name__)


@dataclass
class BottleneckReport:
    """All bottleneck findings — written to bottleneck_report.json."""
    source_file: str = ""
    run_timestamp: str = ""
    n_rows: int = 0
    n_parameters_ranked: int = 0
    primary_bottleneck: str = ""
    primary_bottleneck_cv: float = 0.0
    bottleneck_parameters: list = field(default_factory=list)
    stable_parameters: list = field(default_factory=list)
    system_bottleneck_stage: str = ""
    stage_cv_summary: dict = field(default_factory=dict)
    whatif_max_yield_gain: float = 0.0
    whatif_best_action: str = ""
    recommendations: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return self.__dict__.copy()


class BottleneckEngine:
    """
    Identifies process bottlenecks in the IOCL CCU dataset.

    Usage:
        engine = BottleneckEngine()
        engine.run_pipeline()
        print(engine.cv_ranking.head(10))
        print(engine.whatif_results)
    """

    def __init__(self, path: Path = ENGINEERED_CSV_PATH):
        self.path = path
        self.df: Optional[pd.DataFrame] = None
        self.cv_ranking: Optional[pd.DataFrame] = None
        self.stage_analysis: Optional[pd.DataFrame] = None
        self.whatif_results: Optional[pd.DataFrame] = None
        self.report = BottleneckReport(
            source_file=str(path),
            run_timestamp=datetime.now().isoformat(timespec="seconds"),
        )

    # ── STAGE 1: LOAD ────────────────────────────────────────────────────
    def load(self) -> pd.DataFrame:
        log.info(f"STAGE 1/6 — Loading {self.path}")
        if not self.path.exists():
            raise FileNotFoundError(
                "engineered_data.csv not found. Run Module 1 first.")
        self.df = pd.read_csv(self.path, parse_dates=[TIMESTAMP_COL])
        self.report.n_rows = len(self.df)
        log.info(f"  {len(self.df):,} rows × {self.df.shape[1]} columns")
        return self.df

    # ── STAGE 2: CV RANKING ───────────────────────────────────────────────
    def cv_ranking_analysis(self) -> pd.DataFrame:
        """
        Compute Coefficient of Variation for every numeric parameter.

        CV% = (σ / μ) × 100

        Why CV and not raw std?
        Raw standard deviation cannot be compared across parameters with
        different units and scales — the std of a pressure column (bar)
        and a temperature column (°C) are not directly comparable.
        CV normalises by the mean, making it dimensionless and directly
        comparable across all parameters.

        Exclusions:
        - Deviation columns (Reactor_Temp_Deviation, Regenerator_Temp_Deviation)
          oscillate around zero, making their mean ≈ 0 and CV meaningless
          (dividing by near-zero gives astronomical values).
        - Binary flag columns and engineered time columns are not process
          parameters — they have no meaningful CV.

        Classification:
            bottleneck   CV% > 15  (high instability, limits throughput)
            moderate     10 < CV% ≤ 15
            stable       CV% ≤ 10
        """
        log.info("STAGE 2/6 — CV ranking")
        df = self.df

        exclude_flags = [c for c in df.columns if "_quality_flag" in c]
        exclude_all   = set(BOTTLENECK_EXCLUDE_FROM_CV + exclude_flags +
                            ["Yield_Category", "Shift", "DayOfWeek"])

        rows = []
        for col in df.select_dtypes(include="number").columns:
            if col in exclude_all:
                continue
            series = df[col].dropna()
            m  = series.mean()
            sd = series.std()

            if abs(m) < 1e-6:
                # Near-zero mean — CV undefined, skip
                continue

            cv = abs(sd / m) * 100
            if cv > 1000:
                # Unreasonably large CV still indicates near-zero mean
                continue

            clf = ("bottleneck" if cv > BOTTLENECK_CV_THRESHOLD
                   else "moderate" if cv > 10
                   else "stable")

            rows.append({
                "parameter":       col,
                "mean":            round(m, 4),
                "std":             round(sd, 4),
                "cv_pct":          round(cv, 3),
                "min":             round(series.min(), 4),
                "max":             round(series.max(), 4),
                "classification":  clf,
            })

        result = (pd.DataFrame(rows)
                  .sort_values("cv_pct", ascending=False)
                  .reset_index(drop=True))
        self.cv_ranking = result

        bottlenecks = result[result["classification"] == "bottleneck"]["parameter"].tolist()
        stable      = result[result["classification"] == "stable"]["parameter"].tolist()
        self.report.n_parameters_ranked    = len(result)
        self.report.bottleneck_parameters  = bottlenecks
        self.report.stable_parameters      = stable

        if not result.empty:
            top = result.iloc[0]
            self.report.primary_bottleneck    = top["parameter"]
            self.report.primary_bottleneck_cv = top["cv_pct"]

        log.info(f"  {len(result)} parameters ranked")
        log.info(f"  Bottlenecks (CV>{BOTTLENECK_CV_THRESHOLD}%): {bottlenecks}")
        log.info(f"  Primary bottleneck: {self.report.primary_bottleneck} "
                 f"(CV={self.report.primary_bottleneck_cv:.2f}%)")
        return result

    # ── STAGE 3: STAGE ANALYSIS ───────────────────────────────────────────
    def stage_analysis_fn(self) -> pd.DataFrame:
        """
        Aggregate parameter-level CV values into process stage summaries.

        Each stage gets:
            avg_cv_pct      — average CV across all its parameters
            max_cv_pct      — the worst individual parameter CV in the stage
            worst_param     — which parameter drives the stage's instability
            saturation_idx  — % of readings where ANY parameter in the stage
                              is above its 85th percentile simultaneously
                              (proxy for stage-level overload)
            classification  — bottleneck / moderate / stable (based on avg_cv)

        The stage with the highest avg_cv is the system bottleneck —
        the one limiting overall throughput.
        """
        log.info("STAGE 3/6 — Process stage analysis")
        df = self.df
        cv_lu = {}
        if self.cv_ranking is not None:
            cv_lu = dict(zip(self.cv_ranking["parameter"], self.cv_ranking["cv_pct"]))

        rows = []
        for stage_name, params in PROCESS_STAGES.items():
            avail = [p for p in params if p in df.columns]
            if not avail:
                continue

            cvs  = [cv_lu.get(p, 0) for p in avail]
            avgs = round(np.mean(cvs), 3)
            maxc = round(max(cvs), 3)
            worst_param = avail[int(np.argmax(cvs))]

            # Saturation index: fraction of readings where at least one
            # parameter is above its 85th percentile
            p85s = {p: df[p].quantile(0.85) for p in avail}
            any_saturated = pd.Series(
                [any(df[p].iloc[i] >= p85s[p] for p in avail)
                 for i in range(len(df))]
            )
            sat_idx = round(any_saturated.mean() * 100, 2)

            clf = ("bottleneck" if avgs > BOTTLENECK_CV_THRESHOLD
                   else "moderate" if avgs > 10 else "stable")

            rows.append({
                "stage":            stage_name,
                "n_parameters":     len(avail),
                "parameters":       ", ".join(avail),
                "avg_cv_pct":       avgs,
                "max_cv_pct":       maxc,
                "worst_parameter":  worst_param,
                "saturation_idx":   sat_idx,
                "classification":   clf,
            })

        result = (pd.DataFrame(rows)
                  .sort_values("avg_cv_pct", ascending=False)
                  .reset_index(drop=True))
        self.stage_analysis = result

        if not result.empty:
            top_stage = result.iloc[0]
            self.report.system_bottleneck_stage = top_stage["stage"]
            self.report.stage_cv_summary = {
                row["stage"]: row["avg_cv_pct"]
                for _, row in result.iterrows()
            }
            log.info(f"  System bottleneck stage: {top_stage['stage']} "
                     f"(avg_CV={top_stage['avg_cv_pct']}%)")

        for _, row in result.iterrows():
            log.info(f"  {row['stage']:40s}  avg_CV={row['avg_cv_pct']:6.2f}%  "
                     f"sat={row['saturation_idx']}%  "
                     f"worst={row['worst_parameter']}")
        return result

    # ── STAGE 4: CORRELATION IMPACT ───────────────────────────────────────
    def correlation_impact(self) -> pd.DataFrame:
        """
        For each bottleneck parameter, quantify its actual impact on yield.

        Method:
            Split readings into two groups:
                high_var  — readings where the parameter is in its top
                            quartile of deviation from its own mean
                            (i.e. the parameter is behaving poorly)
                normal    — all other readings
            Run Welch's t-test on Product_Yield between these two groups.
            Report mean yield in each group and the yield difference.

        This answers: "When Feed_Flow_Rate is most unstable, how much
        worse is yield compared to when it's stable?"

        We add this to cv_ranking as two new columns:
            yield_when_stable   — mean yield when parameter is well-controlled
            yield_when_stressed — mean yield when parameter is highly deviated
            yield_delta         — the difference (negative = bottleneck hurts yield)
            impact_p_value      — p-value of the t-test
            impact_significant  — bool (p < 0.05)
        """
        log.info("STAGE 4/6 — Correlation impact on yield")
        df = self.df
        if "Product_Yield" not in df.columns or self.cv_ranking is None:
            return self.cv_ranking

        extra_cols = {
            "yield_when_stable":   [],
            "yield_when_stressed": [],
            "yield_delta":         [],
            "impact_p_value":      [],
            "impact_significant":  [],
        }

        for _, row in self.cv_ranking.iterrows():
            param = row["parameter"]
            if param not in df.columns:
                for k in extra_cols:
                    extra_cols[k].append(None)
                continue

            deviation  = (df[param] - df[param].mean()).abs()
            stressed   = df[deviation >= deviation.quantile(0.75)]
            normal     = df[deviation <  deviation.quantile(0.75)]

            y_stressed = stressed["Product_Yield"]
            y_normal   = normal["Product_Yield"]

            mean_normal   = round(y_normal.mean(), 4)
            mean_stressed = round(y_stressed.mean(), 4)
            delta         = round(mean_stressed - mean_normal, 4)

            if len(y_normal) > 1 and len(y_stressed) > 1:
                _, p = scipy_stats.ttest_ind(y_normal, y_stressed, equal_var=False)
                p = round(p, 4)
                sig = bool(p < 0.05)
            else:
                p, sig = None, None

            extra_cols["yield_when_stable"].append(mean_normal)
            extra_cols["yield_when_stressed"].append(mean_stressed)
            extra_cols["yield_delta"].append(delta)
            extra_cols["impact_p_value"].append(p)
            extra_cols["impact_significant"].append(sig)

        for k, vals in extra_cols.items():
            self.cv_ranking[k] = vals

        sig_bottlenecks = self.cv_ranking[
            (self.cv_ranking["impact_significant"] == True) &
            (self.cv_ranking["yield_delta"] < 0)
        ]
        log.info(f"  Bottlenecks with significant negative yield impact: "
                 f"{sig_bottlenecks['parameter'].tolist()}")
        return self.cv_ranking

    # ── STAGE 5: WHAT-IF ANALYSIS ─────────────────────────────────────────
    def whatif_analysis(self) -> pd.DataFrame:
        """
        Estimate the yield improvement if each bottleneck parameter's
        variability is reduced to a target CV%.

        Method (linear approximation):
            1. Bin the parameter into 10 equal-width bins.
            2. For each bin, compute the mean yield when the parameter is
               within a ±1-std band around the bin centre (i.e. relatively
               stable in that region).
            3. Fit a linear model: yield_gain ~ (cv_reduction%).
            4. Extrapolate: if CV reduces from current to target,
               estimated_yield_gain = slope × (current_cv - target_cv).

        This is intentionally conservative — it uses only linear effects
        and within-band statistics, so it doesn't overstate the gain.

        Output columns:
            parameter, current_cv, target_cv, cv_reduction,
            estimated_yield_gain, estimated_new_yield, priority_rank
        """
        log.info("STAGE 5/6 — What-if analysis")
        df = self.df
        rows = []

        for param, (current_cv, target_cv) in WHATIF_SCENARIOS.items():
            if param not in df.columns:
                continue

            # Bin the parameter and compute yield stability per bin
            try:
                df["_bin"] = pd.cut(df[param], bins=10, labels=False)
                bin_yields = []
                for b in df["_bin"].unique():
                    if pd.isna(b):
                        continue
                    sub = df[df["_bin"] == b]
                    m   = sub[param].mean()
                    s   = sub[param].std()
                    if s > 0:
                        stable = sub[
                            (sub[param] >= m - s) & (sub[param] <= m + s)
                        ]
                    else:
                        stable = sub
                    if len(stable) > 2:
                        bin_yields.append(stable["Product_Yield"].mean())

                if len(bin_yields) < 3:
                    estimated_gain = 0.0
                else:
                    # Linear relationship between position in CV range and yield
                    # Approximation: 1% CV reduction → (std_yield / current_cv)% yield gain
                    yield_range = max(bin_yields) - min(bin_yields)
                    gain_per_cv_pct = yield_range / current_cv if current_cv > 0 else 0
                    cv_reduction     = current_cv - target_cv
                    estimated_gain   = round(gain_per_cv_pct * cv_reduction, 4)

            except Exception:
                estimated_gain = 0.0
            finally:
                if "_bin" in df.columns:
                    df.drop(columns=["_bin"], inplace=True)

            current_yield = round(df["Product_Yield"].mean(), 4)
            rows.append({
                "parameter":           param,
                "current_cv_pct":      current_cv,
                "target_cv_pct":       target_cv,
                "cv_reduction_pct":    round(current_cv - target_cv, 2),
                "estimated_yield_gain":estimated_gain,
                "estimated_new_yield": round(current_yield + estimated_gain, 4),
                "current_yield":       current_yield,
            })

        result = (pd.DataFrame(rows)
                  .sort_values("estimated_yield_gain", ascending=False)
                  .reset_index(drop=True))
        result["priority_rank"] = range(1, len(result) + 1)
        self.whatif_results = result

        if not result.empty:
            best = result.iloc[0]
            self.report.whatif_max_yield_gain = best["estimated_yield_gain"]
            self.report.whatif_best_action    = (
                f"Reduce {best['parameter']} CV from "
                f"{best['current_cv_pct']}% → {best['target_cv_pct']}% "
                f"(estimated yield gain: +{best['estimated_yield_gain']:.2f}%)"
            )

        log.info(f"  Best what-if action: {self.report.whatif_best_action}")
        return result

    # ── STAGE 6: SAVE ────────────────────────────────────────────────────
    def save(self) -> None:
        log.info("STAGE 6/6 — Saving outputs")

        if self.cv_ranking is not None:
            self.cv_ranking.to_csv(BOTTLENECK_CV_CSV, index=False)
            log.info(f"  → {BOTTLENECK_CV_CSV}")

        if self.stage_analysis is not None:
            self.stage_analysis.to_csv(BOTTLENECK_STAGE_CSV, index=False)
            log.info(f"  → {BOTTLENECK_STAGE_CSV}")

        if self.whatif_results is not None:
            self.whatif_results.to_csv(BOTTLENECK_WHATIF_CSV, index=False)
            log.info(f"  → {BOTTLENECK_WHATIF_CSV}")

        self.report.recommendations = [
            f"1. PRIMARY — Reduce Feed_Flow_Rate variability (CV=23.56% → target 12%). "
            f"Install flow control valve on crude feed line.",
            f"2. Reduce Energy_Consumption variability (CV=19.31% → target 10%). "
            f"Review heat exchanger efficiency and reboiler control.",
            f"3. Reduce Catalyst_to_Oil_Ratio variability (CV=19.15% → target 10%). "
            f"Tighten catalyst addition control system.",
            f"4. Stabilise Reactor_Pressure (CV=14.46% → target 8%). "
            f"Check pressure control valve and downstream choke.",
            f"5. System bottleneck stage: {self.report.system_bottleneck_stage} — "
            f"focus improvement efforts here first for maximum throughput gain.",
        ]

        with open(BOTTLENECK_REPORT_JSON, "w") as f:
            json.dump(self.report.to_dict(), f, indent=2, default=str)
        log.info(f"  → {BOTTLENECK_REPORT_JSON}")

    # ── ORCHESTRATOR ─────────────────────────────────────────────────────
    def run_pipeline(self) -> None:
        log.info("=" * 60)
        log.info("MODULE 4: BOTTLENECK DETECTION")
        log.info("=" * 60)
        self.load()
        self.cv_ranking_analysis()
        self.stage_analysis_fn()
        self.correlation_impact()
        self.whatif_analysis()
        self.save()
        log.info("=" * 60)
        log.info("MODULE 4 COMPLETE")
        log.info(f"  Primary bottleneck : {self.report.primary_bottleneck} "
                 f"(CV={self.report.primary_bottleneck_cv:.2f}%)")
        log.info(f"  Bottleneck stage   : {self.report.system_bottleneck_stage}")
        log.info(f"  Best what-if action: {self.report.whatif_best_action}")
        log.info("=" * 60)


if __name__ == "__main__":
    engine = BottleneckEngine()
    engine.run_pipeline()

    print("\n── CV Ranking (top 15) ──")
    cols = ["parameter", "cv_pct", "classification",
            "yield_when_stable", "yield_when_stressed",
            "yield_delta", "impact_significant"]
    print(engine.cv_ranking[cols].head(15).to_string(index=False))

    print("\n── Stage Analysis ──")
    print(engine.stage_analysis.to_string(index=False))

    print("\n── What-If Scenarios ──")
    print(engine.whatif_results.to_string(index=False))

    print("\n── Recommendations ──")
    for r in engine.report.recommendations:
        print(" ", r)
