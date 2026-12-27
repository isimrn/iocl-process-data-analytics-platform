"""
src/eda/explore_data.py  —  MODULE 2: Exploratory Data Analysis
Reads engineered_data.csv → produces summary statistics, shift/disturbance
comparisons, correlation matrix → writes to data/processed/eda_outputs/.

Run:  python src/eda/explore_data.py
"""
from __future__ import annotations
import json, sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    EDA_CHARTS_DIR, EDA_CORRELATION_CSV, EDA_DISTURBANCE_COL,
    EDA_DISTURBANCE_CSV, EDA_OUTPUT_DIR, EDA_REPORT_JSON,
    EDA_SHIFT_COL, EDA_SHIFT_STATS_CSV, EDA_SUMMARY_STATS_CSV,
    ENGINEERED_CSV_PATH, KEY_PROCESS_PARAMS, TARGET_COLUMNS, TIMESTAMP_COL,
)
from src.preprocessing.logger import get_logger
log = get_logger(__name__)


@dataclass
class EDAReport:
    source_file: str = ""
    run_timestamp: str = ""
    n_rows: int = 0
    date_range: dict = field(default_factory=dict)
    target_summary: dict = field(default_factory=dict)
    top_variable_params: list = field(default_factory=list)
    most_stable_params: list = field(default_factory=list)
    shift_anova_significant: bool = False
    significant_disturbances: list = field(default_factory=list)
    yield_category_breakdown: dict = field(default_factory=dict)
    disturbance_event_rate_pct: float = 0.0

    def to_dict(self): return self.__dict__.copy()


class EDAAnalyzer:
    def __init__(self, path: Path = ENGINEERED_CSV_PATH):
        self.path = path
        self.df: Optional[pd.DataFrame] = None
        self.summary_stats: Optional[pd.DataFrame] = None
        self.shift_stats: Optional[pd.DataFrame] = None
        self.disturbance_stats: Optional[pd.DataFrame] = None
        self.correlation_matrix: Optional[pd.DataFrame] = None
        self.report = EDAReport(
            source_file=str(path),
            run_timestamp=datetime.now().isoformat(timespec="seconds"),
        )

    def load(self):
        log.info(f"STAGE 1/7 — Loading {self.path}")
        if not self.path.exists():
            raise FileNotFoundError("Run Module 1 first.")
        self.df = pd.read_csv(self.path, parse_dates=[TIMESTAMP_COL])
        self.report.n_rows = len(self.df)
        self.report.date_range = {
            "start": str(self.df[TIMESTAMP_COL].min()),
            "end":   str(self.df[TIMESTAMP_COL].max()),
        }
        log.info(f"  {len(self.df):,} rows")

    def summary_statistics(self):
        log.info("STAGE 2/7 — Summary statistics")
        df = self.df
        cols = [c for c in KEY_PROCESS_PARAMS + TARGET_COLUMNS if c in df.columns]
        rows = []
        for col in cols:
            s = df[col]
            m = s.mean()
            sd = s.std()
            rows.append({"parameter": col, "mean": round(m,4), "std": round(sd,4),
                "min": round(s.min(),4), "q25": round(s.quantile(0.25),4),
                "median": round(s.median(),4), "q75": round(s.quantile(0.75),4),
                "max": round(s.max(),4), "cv_pct": round(sd/m*100,2) if m else None,
                "skewness": round(s.skew(),4)})
        self.summary_stats = pd.DataFrame(rows).sort_values("cv_pct", ascending=False)
        self.report.top_variable_params = self.summary_stats.nlargest(3,"cv_pct")["parameter"].tolist()
        self.report.most_stable_params  = self.summary_stats.nsmallest(3,"cv_pct")["parameter"].tolist()
        for c in TARGET_COLUMNS:
            if c in df.columns:
                self.report.target_summary[c] = {
                    "mean":round(df[c].mean(),3),"std":round(df[c].std(),3),
                    "min":round(df[c].min(),3),"max":round(df[c].max(),3)}
        log.info(f"  Most variable: {self.report.top_variable_params}")

    def shift_analysis(self):
        log.info("STAGE 3/7 — Shift analysis")
        df = self.df
        if EDA_SHIFT_COL not in df.columns:
            return
        kpis = [c for c in TARGET_COLUMNS+["Energy_Consumption","Emissions_NOx"] if c in df.columns]
        g = df.groupby(EDA_SHIFT_COL, observed=True)[kpis].agg(["mean","std","count"]).round(3)
        g.columns = ["_".join(c) for c in g.columns]
        self.shift_stats = g.reset_index()
        if "Product_Yield" in df.columns:
            groups = [grp["Product_Yield"].values
                      for _,grp in df.groupby(EDA_SHIFT_COL, observed=True)]
            if len(groups) >= 2:
                _, p = scipy_stats.f_oneway(*groups)
                self.report.shift_anova_significant = bool(p < 0.05)
                log.info(f"  ANOVA Product_Yield across shifts: p={p:.4f}")

    def disturbance_analysis(self):
        log.info("STAGE 4/7 — Disturbance analysis")
        df = self.df
        if EDA_DISTURBANCE_COL not in df.columns:
            return
        target = "Product_Yield" if "Product_Yield" in df.columns else TARGET_COLUMNS[0]
        normal = df[df[EDA_DISTURBANCE_COL]=="Normal"][target]
        rows = []
        for dtype, grp in df.groupby(EDA_DISTURBANCE_COL):
            vals = grp[target]
            row = {"disturbance_type":dtype,"n":len(grp),
                   "pct_of_data":round(100*len(grp)/len(df),2),
                   f"{target}_mean":round(vals.mean(),3),
                   f"{target}_std":round(vals.std(),3)}
            if dtype != "Normal" and len(vals)>1:
                t, p = scipy_stats.ttest_ind(normal, vals, equal_var=False)
                row.update({"t_statistic":round(t,4),"p_value":round(p,4),
                            "significant":bool(p<0.05)})
                if p<0.05: self.report.significant_disturbances.append(dtype)
            else:
                row.update({"t_statistic":None,"p_value":None,"significant":None})
            rows.append(row)
        self.disturbance_stats = pd.DataFrame(rows).sort_values("n",ascending=False)
        self.report.disturbance_event_rate_pct = round(
            100*(df[EDA_DISTURBANCE_COL]!="Normal").sum()/len(df),2)
        log.info(f"  Event rate: {self.report.disturbance_event_rate_pct}%")
        log.info(f"  Significant disturbances: {self.report.significant_disturbances or 'none'}")

    def correlation_analysis(self):
        log.info("STAGE 5/7 — Correlation matrix")
        cols = [c for c in KEY_PROCESS_PARAMS+TARGET_COLUMNS if c in self.df.columns]
        self.correlation_matrix = self.df[cols].corr(method="pearson").round(4)

    def distribution_summary(self):
        log.info("STAGE 6/7 — Distribution summary")
        df = self.df
        if "Yield_Category" in df.columns:
            counts = df["Yield_Category"].value_counts().to_dict()
            pcts   = (df["Yield_Category"].value_counts(normalize=True)*100).round(2).to_dict()
            self.report.yield_category_breakdown = {
                str(k):{"count":int(v),"pct":float(pcts.get(k,0))} for k,v in counts.items()}
            log.info(f"  Yield breakdown: {self.report.yield_category_breakdown}")

    def save(self):
        log.info("STAGE 7/7 — Saving")
        self.summary_stats.to_csv(EDA_SUMMARY_STATS_CSV, index=False)
        if self.shift_stats is not None:
            self.shift_stats.to_csv(EDA_SHIFT_STATS_CSV, index=False)
        if self.disturbance_stats is not None:
            self.disturbance_stats.to_csv(EDA_DISTURBANCE_CSV, index=False)
        self.correlation_matrix.to_csv(EDA_CORRELATION_CSV)
        with open(EDA_REPORT_JSON,"w") as f:
            json.dump(self.report.to_dict(), f, indent=2, default=str)
        log.info(f"  → {EDA_OUTPUT_DIR}")

    def run_pipeline(self) -> pd.DataFrame:
        log.info("="*60)
        log.info("MODULE 2: EXPLORATORY DATA ANALYSIS")
        log.info("="*60)
        self.load(); self.summary_statistics(); self.shift_analysis()
        self.disturbance_analysis(); self.correlation_analysis()
        self.distribution_summary(); self.save()
        log.info("MODULE 2 COMPLETE")
        return self.df


if __name__ == "__main__":
    EDAAnalyzer().run_pipeline()
