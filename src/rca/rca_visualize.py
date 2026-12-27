"""
src/rca/rca_visualize.py  —  RCA chart generation
Reads RCA engine output files → writes 4 PNG charts to rca_outputs/charts/.

Charts produced:
    1. correlation_ranking.png   — |r| bar chart coloured by significance
    2. pareto_chart.png          — bar + cumulative % line (classic Pareto)
    3. changepoint_yield.png     — Product_Yield time series with PELT breaks
    4. fishbone_summary.png      — 6M grid of causes with data stats

Run:  python src/rca/rca_visualize.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    ENGINEERED_CSV_PATH, RCA_CHARTS_DIR,
    RCA_CHANGEPOINTS_CSV, RCA_CORRELATION_CSV,
    RCA_FISHBONE_JSON, RCA_PARETO_CSV,
    RCA_TARGET, TIMESTAMP_COL,
)
from src.preprocessing.logger import get_logger
log = get_logger(__name__)

IOCL_RED  = "#C8102E"
IOCL_BLUE = "#003087"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


class RCAVisualizer:
    def __init__(self):
        self.correlations: Optional[pd.DataFrame] = None
        self.pareto: Optional[pd.DataFrame] = None
        self.changepoints: Optional[pd.DataFrame] = None
        self.fishbone: Optional[dict] = None
        self.df: Optional[pd.DataFrame] = None

    def load(self):
        if RCA_CORRELATION_CSV.exists():
            self.correlations = pd.read_csv(RCA_CORRELATION_CSV)
        if RCA_PARETO_CSV.exists():
            self.pareto = pd.read_csv(RCA_PARETO_CSV)
        if RCA_CHANGEPOINTS_CSV.exists():
            self.changepoints = pd.read_csv(RCA_CHANGEPOINTS_CSV)
        if RCA_FISHBONE_JSON.exists():
            with open(RCA_FISHBONE_JSON) as f:
                self.fishbone = json.load(f)
        if ENGINEERED_CSV_PATH.exists():
            self.df = pd.read_csv(ENGINEERED_CSV_PATH, parse_dates=[TIMESTAMP_COL])

    def _save(self, fig, name: str):
        p = RCA_CHARTS_DIR / name
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        log.info(f"  Saved → {p}")

    # ── 1. Correlation ranking ────────────────────────────────────────────
    def plot_correlation_ranking(self):
        if self.correlations is None or self.correlations.empty:
            return
        df = self.correlations.sort_values("abs_r", ascending=True)
        color_map = {"significant": IOCL_RED, "marginal": "#f59e0b", "noise": "#d1d5db"}
        colors = df["classification"].map(color_map).fillna("#d1d5db")

        fig, ax = plt.subplots(figsize=(9, max(5, len(df)*0.38)))
        bars = ax.barh(df["parameter"].str.replace("_"," "), df["abs_r"],
                       color=colors, height=0.68)
        ax.axvline(0.05, color="#6b7280", linestyle="--", linewidth=0.8)
        ax.set_xlabel(f"|Pearson r| — absolute correlation with {RCA_TARGET}")
        ax.set_title("RCA Correlation Ranking — All Candidate Parameters\n"
                     "Red = significant p<0.05 · Amber = marginal · Gray = noise")

        for bar, (_, row) in zip(bars, df.iterrows()):
            label = f"r={row['pearson_r']:+.3f} {row['significance']}"
            ax.text(bar.get_width()+0.001, bar.get_y()+bar.get_height()/2,
                    label, va="center", fontsize=7.5)

        patches = [
            mpatches.Patch(color=IOCL_RED,   label="Significant p<0.05"),
            mpatches.Patch(color="#f59e0b",   label="Marginal p<0.15"),
            mpatches.Patch(color="#d1d5db",   label="Noise p≥0.15"),
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=8)
        fig.tight_layout()
        self._save(fig, "correlation_ranking.png")

    # ── 2. Pareto chart ───────────────────────────────────────────────────
    def plot_pareto(self):
        if self.pareto is None or self.pareto.empty:
            return
        fig, ax1 = plt.subplots(figsize=(8, 4.5))
        ax2 = ax1.twinx()
        x = range(len(self.pareto))

        bars = ax1.bar(x, self.pareto["count"], color=IOCL_RED, width=0.6)
        ax2.plot(x, self.pareto["cumulative_pct"], color=IOCL_BLUE,
                 marker="o", linewidth=1.8)
        ax2.axhline(80, color="#f59e0b", linestyle="--", linewidth=1.0,
                    label="80% threshold")
        ax1.set_xticks(list(x))
        ax1.set_xticklabels(self.pareto["cause_name"].str.replace(" ","\n"), fontsize=8)
        ax1.set_ylabel("Event count")
        ax2.set_ylabel("Cumulative %")
        ax2.set_ylim(0, 115)
        ax1.set_title("RCA Pareto — Disturbance & Process Event Causes\n"
                      "Top causes accounting for ≥80% of events highlighted")

        for bar, (_, row) in zip(bars, self.pareto.iterrows()):
            ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                     str(int(bar.get_height())), ha="center", fontsize=9)
            impact = row.get("yield_impact")
            if impact is not None:
                col = "#ef4444" if impact < 0 else "#22c55e"
                ax1.text(bar.get_x()+bar.get_width()/2,
                         -max(self.pareto["count"])*0.09,
                         f"Δ{impact:+.2f}%", ha="center", fontsize=7.5, color=col)

        fig.tight_layout()
        self._save(fig, "pareto_chart.png")

    # ── 3. Change-point yield ─────────────────────────────────────────────
    def plot_changepoint_yield(self):
        if self.changepoints is None or self.df is None:
            return
        cp = self.changepoints[self.changepoints["parameter"]==RCA_TARGET]
        if cp.empty:
            return

        fig, ax = plt.subplots(figsize=(12, 4.5))
        ax.plot(self.df[TIMESTAMP_COL], self.df[RCA_TARGET],
                color="#9ca3af", linewidth=0.7, alpha=0.85, label=RCA_TARGET)
        ax.axhline(self.df[RCA_TARGET].mean(), color="#6b7280",
                   linestyle="--", linewidth=0.8, label="Overall mean")

        for _, seg in cp.iterrows():
            s = pd.to_datetime(seg["start_time"])
            e = pd.to_datetime(seg["end_time"])
            m = seg["mean"]
            ax.hlines(m, s, e, color=IOCL_RED, linewidth=2.2)
            ax.axvline(s, color=IOCL_BLUE, linewidth=0.8, linestyle=":", alpha=0.6)
            pct = seg.get("pct_change_from_prev")
            if pct is not None:
                ax.text(s, ax.get_ylim()[1]*0.97 if ax.get_ylim()[1]>0 else 60,
                        f"Δ{pct:+.1f}%", fontsize=7.5, color=IOCL_BLUE,
                        rotation=90, va="top")

        ax.axhline(60, color="#ef4444", linestyle="--", linewidth=0.6,
                   alpha=0.5, label="USL 60%")
        ax.axhline(40, color="#ef4444", linestyle="--", linewidth=0.6,
                   alpha=0.5, label="LSL 40%")
        ax.set_title(f"{RCA_TARGET} — PELT Change-Point Detection\n"
                     "Red = segment mean  ·  Blue dotted = structural break")
        ax.set_ylabel(f"{RCA_TARGET} (%)")
        ax.legend(fontsize=8)
        fig.autofmt_xdate()
        fig.tight_layout()
        self._save(fig, "changepoint_yield.png")

    # ── 4. Fishbone summary grid ──────────────────────────────────────────
    def plot_fishbone_summary(self):
        if self.fishbone is None:
            return
        cats = self.fishbone.get("categories", {})
        cat_colors = {
            "Machine":      IOCL_RED,
            "Method":       "#f59e0b",
            "Material":     IOCL_BLUE,
            "Manpower":     "#8b5cf6",
            "Measurement":  "#10b981",
            "Mother Nature":"#06b6d4",
        }
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        axes = axes.flatten()

        for i, (cat, causes) in enumerate(cats.items()):
            if i >= len(axes):
                break
            ax = axes[i]
            ax.axis("off")
            col = cat_colors.get(cat, "#6b7280")
            ax.set_facecolor(col + "12")
            ax.text(0.5, 0.97, cat, transform=ax.transAxes, fontsize=12,
                    fontweight="bold", color=col, ha="center", va="top")
            y = 0.87
            for cause in causes:
                param = cause.get("parameter","").replace("_"," ")
                obs   = cause.get("observation","")
                obs_short = obs[:70]+"…" if len(obs)>70 else obs
                ax.text(0.04, y, f"• {param}", transform=ax.transAxes,
                        fontsize=8.5, fontweight="bold", color="#111827")
                ax.text(0.04, y-0.065, obs_short, transform=ax.transAxes,
                        fontsize=7.2, color="#4b5563")
                y -= 0.16
                if y < 0.04:
                    break

        for j in range(i+1, len(axes)):
            axes[j].axis("off")

        fig.suptitle(
            f"Ishikawa (6M) Fishbone — Root Causes of Variable {RCA_TARGET}",
            fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        self._save(fig, "fishbone_summary.png")

    def generate_all(self):
        log.info("Generating all RCA charts...")
        self.load()
        self.plot_correlation_ranking()
        self.plot_pareto()
        self.plot_changepoint_yield()
        self.plot_fishbone_summary()
        log.info(f"All RCA charts saved to {RCA_CHARTS_DIR}")


if __name__ == "__main__":
    RCAVisualizer().generate_all()
