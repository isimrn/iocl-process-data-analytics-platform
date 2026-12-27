"""
src/preprocessing/clean_data.py  —  MODULE 1: Data Cleaning & Preprocessing
Reads raw CSV → cleans → engineers features → writes cleaned_data.csv
and engineered_data.csv to data/processed/.

Run:  python src/preprocessing/clean_data.py
"""
from __future__ import annotations
import json, sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    BINARY_FLAG_COLUMNS, CATEGORICAL_COLUMNS, CLEANED_CSV_PATH,
    DISTURBANCE_FILL, ENGINEERED_CSV_PATH, NUMERIC_COLUMNS,
    QUALITY_REPORT_PATH, RAW_CSV_PATH, TIMESTAMP_COL, VALID_RANGES,
)
from src.preprocessing.logger import get_logger
log = get_logger(__name__)


@dataclass
class QualityReport:
    source_file: str = ""
    run_timestamp: str = ""
    raw_shape: tuple = (0, 0)
    final_shape: tuple = (0, 0)
    duplicate_rows_removed: int = 0
    duplicate_timestamps_removed: int = 0
    timestamp_gaps_found: int = 0
    null_counts_raw: dict = field(default_factory=dict)
    nulls_filled: dict = field(default_factory=dict)
    out_of_range_flagged: dict = field(default_factory=dict)
    columns_engineered: list = field(default_factory=list)

    def to_dict(self):
        d = self.__dict__.copy()
        d["raw_shape"] = list(d["raw_shape"])
        d["final_shape"] = list(d["final_shape"])
        return d


class DataCleaner:
    def __init__(self, raw_path: Path = RAW_CSV_PATH):
        self.raw_path = raw_path
        self.raw_df: Optional[pd.DataFrame] = None
        self.clean_df: Optional[pd.DataFrame] = None
        self.engineered_df: Optional[pd.DataFrame] = None
        self.report = QualityReport(
            source_file=str(raw_path),
            run_timestamp=datetime.now().isoformat(timespec="seconds"),
        )

    def load(self):
        log.info(f"STAGE 1/5 — Loading {self.raw_path}")
        df = pd.read_csv(self.raw_path)
        df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
        self.raw_df = df
        self.report.raw_shape = df.shape
        log.info(f"  {df.shape[0]:,} rows × {df.shape[1]} columns")

    def audit(self):
        log.info("STAGE 2/5 — Auditing raw data")
        df = self.raw_df
        nulls = {c: int(n) for c, n in df.isnull().sum().items() if n > 0}
        self.report.null_counts_raw = nulls
        for c, n in nulls.items():
            log.info(f"  Nulls: {c} = {n} ({100*n/len(df):.1f}%)")
        dupes = int(df.duplicated().sum())
        self.report.duplicate_rows_removed = dupes
        log.info(f"  Duplicate rows: {dupes}")
        ts_dupes = int(df[TIMESTAMP_COL].duplicated().sum())
        self.report.duplicate_timestamps_removed = ts_dupes
        log.info(f"  Duplicate timestamps: {ts_dupes}")
        gaps = int((df[TIMESTAMP_COL].sort_values().diff().dropna()
                    > pd.Timedelta(minutes=5)).sum())
        self.report.timestamp_gaps_found = gaps
        log.info(f"  Timestamp gaps: {gaps}")
        oor = {}
        for col, (lo, hi) in VALID_RANGES.items():
            if col in df.columns:
                n = int(((df[col] < lo) | (df[col] > hi)).sum())
                if n: oor[col] = n
        self.report.out_of_range_flagged = oor
        log.info(f"  Out-of-range values: {oor or 'none'}")

    def clean(self):
        log.info("STAGE 3/5 — Cleaning")
        df = self.raw_df.copy()
        df = df.drop_duplicates().drop_duplicates(subset=[TIMESTAMP_COL], keep="first")
        df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)
        for col in CATEGORICAL_COLUMNS:
            if col in df.columns:
                n = df[col].isnull().sum()
                df[col] = df[col].fillna(DISTURBANCE_FILL)
                self.report.nulls_filled[col] = int(n)
                log.info(f"  Filled {n} NaNs in '{col}' → '{DISTURBANCE_FILL}'")
        for col in NUMERIC_COLUMNS:
            if col in df.columns:
                n = df[col].isnull().sum()
                if n:
                    df[col] = df[col].ffill().bfill()
                    self.report.nulls_filled[col] = int(n)
        for col, (lo, hi) in VALID_RANGES.items():
            if col in df.columns:
                df[f"{col}_quality_flag"] = np.where(
                    (df[col] < lo) | (df[col] > hi), "suspect", "good"
                )
        for col in BINARY_FLAG_COLUMNS:
            if col in df.columns:
                df[col] = df[col].fillna(0).astype(int)
        self.clean_df = df
        log.info(f"  Clean shape: {df.shape}")

    def engineer_features(self):
        log.info("STAGE 4/5 — Engineering features")
        df = self.clean_df.copy()
        new = []
        df["Hour"] = df[TIMESTAMP_COL].dt.hour
        df["Day"]  = df[TIMESTAMP_COL].dt.day
        df["Shift"] = pd.cut(df["Hour"], bins=[-1,7,15,23],
                             labels=["Night","Day","Evening"])
        new += ["Hour","Day","Shift"]
        if {"Reactor_Temperature","Setpoint_Reactor_Temp"}.issubset(df.columns):
            df["Reactor_Temp_Deviation"] = (
                df["Reactor_Temperature"] - df["Setpoint_Reactor_Temp"])
            new.append("Reactor_Temp_Deviation")
        if {"Regenerator_Temperature","Setpoint_Regenerator_Temp"}.issubset(df.columns):
            df["Regenerator_Temp_Deviation"] = (
                df["Regenerator_Temperature"] - df["Setpoint_Regenerator_Temp"])
            new.append("Regenerator_Temp_Deviation")
        if "External_Disturbance_Type" in df.columns:
            df["Is_Disturbed"] = (
                (df["External_Disturbance_Type"] != DISTURBANCE_FILL)
                | (df.get("Feed_Change_Event", 0) == 1)
                | (df.get("Catalyst_Replacement", 0) == 1)
            ).astype(int)
            new.append("Is_Disturbed")
        if "Product_Yield" in df.columns:
            df["Yield_Category"] = pd.cut(
                df["Product_Yield"], bins=[-np.inf,45,52,np.inf],
                labels=["Low","Normal","High"])
            new.append("Yield_Category")
        self.report.columns_engineered = new
        self.engineered_df = df
        log.info(f"  Added {len(new)} columns: {new}")

    def save(self):
        log.info("STAGE 5/5 — Saving")
        self.clean_df.to_csv(CLEANED_CSV_PATH, index=False)
        self.engineered_df.to_csv(ENGINEERED_CSV_PATH, index=False)
        self.report.final_shape = self.engineered_df.shape
        with open(QUALITY_REPORT_PATH,"w") as f:
            json.dump(self.report.to_dict(), f, indent=2, default=str)
        log.info(f"  → {CLEANED_CSV_PATH}")
        log.info(f"  → {ENGINEERED_CSV_PATH}")
        log.info(f"  → {QUALITY_REPORT_PATH}")

    def run_pipeline(self) -> pd.DataFrame:
        log.info("="*60)
        log.info("MODULE 1: DATA CLEANING & PREPROCESSING")
        log.info("="*60)
        self.load(); self.audit(); self.clean()
        self.engineer_features(); self.save()
        log.info("MODULE 1 COMPLETE")
        return self.engineered_df


if __name__ == "__main__":
    DataCleaner().run_pipeline()
