"""
src/bottleneck/bottleneck_visualize.py
───────────────────────────────────────────────────────────────────────────
BOTTLENECK VISUALIZATION MODULE
Owner: Member 5

Charts produced (data/processed/bottleneck_outputs/charts/):
    1. cv_ranking.png         — horizontal bar chart of all CV% values,
                                 colour-coded by classification
    2. stage_comparison.png   — grouped bar chart: avg CV% and saturation
                                 index per process stage
    3. whatif_scenarios.png   — grouped bar (current vs projected yield)
                                 for each what-if scenario
    4. yield_stability.png    — rolling 12-point yield mean with
                                 bottleneck parameter overlay

Run:  python src/bottleneck/bottleneck_visualize.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from config.settings import (
    BOTTLENECK_CHARTS_DIR, BOTTLENECK_CV_CSV,
    BOTTLENECK_STAGE_CSV, BOTTLENECK_WHATIF_CSV,
    ENGINEERED_CSV_PATH, TIMESTAMP_COL,
)
from src.preprocessing.logger import get_logger

log = get_logger(__name__)

IOCL_RED  = "#C8102E"
IOCL_BLUE = "#003087"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})


class BottleneckVisualizer:
    def __init__(self):
        self.cv_df: Optional[pd.DataFrame] = None
        self.stage_df: Optional[pd.DataFrame] = None
        self.whatif_df: Optional[pd.DataFrame] = None
        self.raw_df: Optional[pd.DataFrame] = None

    def load(self):
        if BOTTLENECK_CV_CSV.exists():
            self.cv_df = pd.read_csv(BOTTLENECK_CV_CSV)
        if BOTTLENECK_STAGE_CSV.exists():
            self.stage_df = pd.read_csv(BOTTLENECK_STAGE_CSV)
        if BOTTLENECK_WHATIF_CSV.exists():
            self.whatif_df = pd.read_csv(BOTTLENECK_WHATIF_CSV)
        if ENGINEERED_CSV_PATH.exists():
            self.raw_df = pd.read_csv(ENGINEERED_CSV_PATH,
                                      parse_dates=[TIMESTAMP_COL])

    def _save(self, fig, name: str):
        p = BOTTLENECK_CHARTS_DIR / name
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        log.info(f"  Saved → {p}")

    # ── 1. CV Ranking ─────────────────────────────────────────────────────
    def plot_cv_ranking(self):
        if self.cv_df is None or self.cv_df.empty:
            return
        df = self.cv_df.sort_values("cv_pct", ascending=True)
        color_map = {
            "bottleneck": IOCL_RED,
            "moderate":   "#f59e0b",
            "stable":     "#22c55e",
        }
        colors = df["classification"].map(color_map).fillna("#9ca3af")

        fig, ax = plt.subplots(figsize=(10, max(5, len(df) * 0.4)))
        bars = ax.barh(
            df["parameter"].str.replace("_", " "),
            df["cv_pct"], color=colors, height=0.7,
        )
        ax.axvline(15, color=IOCL_RED, linestyle="--",
                   linewidth=1.2, label="Bottleneck threshold (15%)")
        ax.axvline(10, color="#f59e0b", linestyle="--",
                   linewidth=1.0, label="Moderate threshold (10%)")

        for bar, (_, row) in zip(bars, df.iterrows()):
            ax.text(
                bar.get_width() + 0.2,
                bar.get_y() + bar.get_height() / 2,
                f"{row['cv_pct']:.1f}%",
                va="center", fontsize=8,
            )
        patches = [
            mpatches.Patch(color=IOCL_RED,   label="Bottleneck (CV>15%)"),
            mpatches.Patch(color="#f59e0b",   label="Moderate (10–15%)"),
            mpatches.Patch(color="#22c55e",   label="Stable (CV≤10%)"),
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=8)
        ax.set_xlabel("Coefficient of Variation (%)")
        ax.set_title("Bottleneck Detection — CV% Ranking\n"
                     "Higher CV% = more unstable = bigger process bottleneck")
        fig.tight_layout()
        self._save(fig, "cv_ranking.png")

    # ── 2. Stage Comparison ───────────────────────────────────────────────
    def plot_stage_comparison(self):
        if self.stage_df is None or self.stage_df.empty:
            return
        df = self.stage_df.sort_values("avg_cv_pct", ascending=False)

        x   = np.arange(len(df))
        w   = 0.35
        fig, ax1 = plt.subplots(figsize=(9, 5))
        ax2 = ax1.twinx()

        b1 = ax1.bar(x - w/2, df["avg_cv_pct"], width=w,
                     color=IOCL_RED, label="Avg CV%")
        b2 = ax2.bar(x + w/2, df["saturation_idx"], width=w,
                     color=IOCL_BLUE, alpha=0.8, label="Saturation index (%)")

        ax1.bar_label(b1, fmt="%.1f%%", fontsize=8)
        ax2.bar_label(b2, fmt="%.1f%%", fontsize=8)

        ax1.set_xticks(x)
        short_labels = [s.split("—")[-1].strip() for s in df["stage"]]
        ax1.set_xticklabels(short_labels, fontsize=9)
        ax1.set_ylabel("Average CV% (instability)", color=IOCL_RED)
        ax2.set_ylabel("Saturation index % (overload)", color=IOCL_BLUE)
        ax1.tick_params(axis="y", colors=IOCL_RED)
        ax2.tick_params(axis="y", colors=IOCL_BLUE)
        ax1.set_title("Process Stage Bottleneck Analysis\n"
                      "Left = parameter instability · Right = stage saturation")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2,
                   loc="upper right", fontsize=8)

        # Annotate worst parameter per stage
        for i, (_, row) in enumerate(df.iterrows()):
            ax1.text(i - w/2, -3.5,
                     f"Worst:\n{row['worst_parameter'].replace('_',' ')}",
                     ha="center", fontsize=7, color="#4b5563")

        fig.tight_layout()
        self._save(fig, "stage_comparison.png")

    # ── 3. What-If Scenarios ──────────────────────────────────────────────
    def plot_whatif_scenarios(self):
        if self.whatif_df is None or self.whatif_df.empty:
            return
        df = self.whatif_df.sort_values("estimated_yield_gain", ascending=False)

        x  = np.arange(len(df))
        w  = 0.35
        fig, ax = plt.subplots(figsize=(9, 5))

        b1 = ax.bar(x - w/2, df["current_yield"],
                    width=w, color="#9ca3af", label="Current yield (%)")
        b2 = ax.bar(x + w/2, df["estimated_new_yield"],
                    width=w, color=IOCL_BLUE, label="Projected yield (%)")

        # Draw the gain arrow
        for i, (_, row) in enumerate(df.iterrows()):
            gain = row["estimated_yield_gain"]
            if gain > 0:
                ax.annotate(
                    f"+{gain:.2f}%",
                    xy=(i + w/2, row["estimated_new_yield"]),
                    xytext=(i + w/2, row["estimated_new_yield"] + 0.3),
                    ha="center", fontsize=9, color="#22c55e", fontweight="bold",
                )

        ax.set_xticks(x)
        short_labels = [p.replace("_", "\n") for p in df["parameter"]]
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_ylabel("Product Yield (%)")
        ax.set_ylim(df["current_yield"].min() - 2, df["estimated_new_yield"].max() + 3)
        ax.set_title("What-If Scenarios — Projected Yield Gain\n"
                     "If each bottleneck's CV% is reduced to its target level")
        ax.legend(fontsize=9)

        # CV reduction annotation below x-axis
        for i, (_, row) in enumerate(df.iterrows()):
            ax.text(i, df["current_yield"].min() - 1.8,
                    f"CV: {row['current_cv_pct']:.0f}%→{row['target_cv_pct']:.0f}%",
                    ha="center", fontsize=7.5, color="#6b7280")

        fig.tight_layout()
        self._save(fig, "whatif_scenarios.png")

    # ── 4. Yield Stability with Bottleneck Overlay ────────────────────────
    def plot_yield_stability(self):
        if self.raw_df is None:
            return
        df = self.raw_df.sort_values(TIMESTAMP_COL)

        # Rolling mean yield (12-point = 1 hour)
        df["yield_roll"] = df["Product_Yield"].rolling(12, center=True,
                                                        min_periods=1).mean()

        # Primary bottleneck overlay: Feed_Flow_Rate normalised to yield scale
        btk = "Feed_Flow_Rate"
        if btk not in df.columns:
            return

        # Normalise Feed_Flow_Rate to the yield scale for overlay
        ff_norm = ((df[btk] - df[btk].min()) /
                   (df[btk].max() - df[btk].min()) *
                   (df["Product_Yield"].max() - df["Product_Yield"].min()) +
                   df["Product_Yield"].min())

        fig, ax1 = plt.subplots(figsize=(12, 4.5))
        ax2 = ax1.twinx()

        ax1.plot(df[TIMESTAMP_COL], df["yield_roll"],
                 color=IOCL_RED, linewidth=1.8,
                 label="Product Yield — 1-hr rolling mean")
        ax1.fill_between(df[TIMESTAMP_COL], df["Product_Yield"].min(),
                         df["yield_roll"], color=IOCL_RED, alpha=0.08)
        ax1.axhline(df["Product_Yield"].mean(), color="#6b7280",
                    linestyle="--", linewidth=0.8, label="Overall mean yield")
        ax1.axhline(60, color="#ef4444", linestyle=":", linewidth=0.7,
                    alpha=0.5, label="USL 60%")
        ax1.axhline(40, color="#ef4444", linestyle=":", linewidth=0.7,
                    alpha=0.5, label="LSL 40%")

        ax2.plot(df[TIMESTAMP_COL], df[btk],
                 color=IOCL_BLUE, linewidth=0.7, alpha=0.5,
                 label=f"{btk} (right axis)")

        ax1.set_ylabel("Product Yield (%)", color=IOCL_RED)
        ax2.set_ylabel(f"{btk} (kL/hr)", color=IOCL_BLUE)
        ax1.tick_params(axis="y", colors=IOCL_RED)
        ax2.tick_params(axis="y", colors=IOCL_BLUE)
        ax1.set_title("Yield Stability vs Primary Bottleneck Parameter\n"
                      f"Red = rolling yield · Blue = {btk} (CV=23.56%)")

        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2,
                   loc="upper right", fontsize=7.5)

        fig.autofmt_xdate()
        fig.tight_layout()
        self._save(fig, "yield_stability.png")

    def generate_all(self):
        log.info("Generating all bottleneck charts...")
        self.load()
        self.plot_cv_ranking()
        self.plot_stage_comparison()
        self.plot_whatif_scenarios()
        self.plot_yield_stability()
        log.info(f"All charts saved to {BOTTLENECK_CHARTS_DIR}")


if __name__ == "__main__":
    BottleneckVisualizer().generate_all()
