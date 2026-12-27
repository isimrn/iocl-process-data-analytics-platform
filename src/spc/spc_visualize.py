"""
src/spc/spc_visualize.py
───────────────────────────────────────────────────────────────────────────
SPC VISUALIZATION MODULE
Owner: Member 4 (SPC & Six Sigma)

Charts produced (data/processed/spc_outputs/charts/):
    1. control_chart_{param}.png  — Individual X chart with UCL/LCL/mean
                                    and WE violations highlighted, for each
                                    SPC parameter (13 charts total)
    2. capability_comparison.png  — Cpk bar chart across all 13 parameters
    3. violation_heatmap.png      — Heatmap of violation counts per
                                    parameter × rule
    4. ppm_comparison.png         — PPM defect rate per parameter

Run:  python src/spc/spc_visualize.py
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
    ENGINEERED_CSV_PATH,
    SPC_CAPABILITY_CSV,
    SPC_CHARTS_DIR,
    SPC_CPK_MINIMUM,
    SPC_CPK_TARGET,
    SPC_LIMITS_CSV,
    SPC_PARAMETERS,
    SPC_VIOLATIONS_CSV,
    TIMESTAMP_COL,
)
from src.preprocessing.logger import get_logger

log = get_logger(__name__)

IOCL_RED  = "#C8102E"
IOCL_BLUE = "#003087"
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.25})


class SPCVisualizer:
    def __init__(self):
        self.limits_df:     Optional[pd.DataFrame] = None
        self.violations_df: Optional[pd.DataFrame] = None
        self.capability_df: Optional[pd.DataFrame] = None
        self.raw_df:        Optional[pd.DataFrame] = None

    def load(self):
        if SPC_LIMITS_CSV.exists():
            self.limits_df = pd.read_csv(SPC_LIMITS_CSV)
        if SPC_VIOLATIONS_CSV.exists():
            self.violations_df = pd.read_csv(SPC_VIOLATIONS_CSV)
        if SPC_CAPABILITY_CSV.exists():
            self.capability_df = pd.read_csv(SPC_CAPABILITY_CSV)
        if ENGINEERED_CSV_PATH.exists():
            self.raw_df = pd.read_csv(
                ENGINEERED_CSV_PATH, parse_dates=[TIMESTAMP_COL])

    def _save(self, fig, name: str):
        p = SPC_CHARTS_DIR / name
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        log.info(f"  Saved → {p}")

    # ── 1. Individual X control charts (one per parameter) ────────────────
    def plot_control_charts(self):
        if self.limits_df is None or self.raw_df is None:
            return

        lims = self.limits_df.set_index("parameter")
        viols_idx = {}
        if self.violations_df is not None and not self.violations_df.empty:
            for param, grp in self.violations_df.groupby("parameter"):
                viols_idx[param] = set(grp["index"].tolist())

        df = self.raw_df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

        for param in SPC_PARAMETERS:
            if param not in df.columns or param not in lims.index:
                continue

            signal = df[param].values
            ts     = df[TIMESTAMP_COL]
            row    = lims.loc[param]
            m      = row["mean"]
            ucl    = row["ucl"];   lcl  = row["lcl"]
            ucl2   = row["ucl2"];  lcl2 = row["lcl2"]
            ucl1   = row["ucl1"];  lcl1 = row["lcl1"]

            # Violation mask for this parameter
            viol_set = viols_idx.get(param, set())
            viol_mask = np.array([i in viol_set for i in range(len(signal))])

            fig, ax = plt.subplots(figsize=(12, 4))

            # Sigma zone bands
            ax.fill_between(ts, ucl2, ucl,  alpha=0.08, color="red",    label="_")
            ax.fill_between(ts, lcl,  lcl2, alpha=0.08, color="red",    label="_")
            ax.fill_between(ts, ucl1, ucl2, alpha=0.06, color="orange", label="_")
            ax.fill_between(ts, lcl2, lcl1, alpha=0.06, color="orange", label="_")

            # Process line — normal points
            ax.plot(ts, signal, color="#6b7280", linewidth=0.7,
                    alpha=0.7, zorder=2, label=param.replace("_"," "))

            # Violation points
            if viol_mask.any():
                ax.scatter(ts[viol_mask], signal[viol_mask],
                           color=IOCL_RED, s=22, zorder=5,
                           label=f"WE violation ({viol_mask.sum()})")

            # Reference lines
            ax.axhline(ucl,  color="red",    lw=1.2, ls="--",
                       label=f"UCL {ucl:.2f}")
            ax.axhline(lcl,  color="red",    lw=1.2, ls="--",
                       label=f"LCL {lcl:.2f}")
            ax.axhline(ucl2, color="orange", lw=0.8, ls=":",  label="+2σ")
            ax.axhline(lcl2, color="orange", lw=0.8, ls=":",  label="-2σ")
            ax.axhline(m,    color="#374151", lw=1.0, ls="-",
                       label=f"Mean {m:.2f}")

            ax.set_title(f"SPC Control Chart — {param.replace('_',' ')}\n"
                         f"UCL={ucl:.2f}  Mean={m:.2f}  LCL={lcl:.2f}  "
                         f"WE violations={viol_mask.sum()}")
            ax.set_ylabel(param.replace("_"," "))
            ax.legend(loc="upper right", fontsize=7, ncol=3)
            fig.autofmt_xdate()
            fig.tight_layout()
            self._save(fig, f"control_chart_{param}.png")

    # ── 2. Cpk comparison bar chart ───────────────────────────────────────
    def plot_capability_comparison(self):
        if self.capability_df is None or self.capability_df.empty:
            return

        df = self.capability_df.sort_values("cpk", ascending=True)
        clf_colors = {
            "world_class": "#22c55e",
            "capable":     "#3b82f6",
            "marginal":    "#f59e0b",
            "incapable":   IOCL_RED,
        }
        colors = df["classification"].map(clf_colors).fillna("#9ca3af")

        fig, ax = plt.subplots(figsize=(9, max(5, len(df)*0.5)))
        bars = ax.barh(
            df["parameter"].str.replace("_"," "),
            df["cpk"], color=colors, height=0.7,
        )
        ax.axvline(SPC_CPK_MINIMUM, color="#f59e0b", lw=1.2, ls="--",
                   label=f"Minimum Cpk = {SPC_CPK_MINIMUM}")
        ax.axvline(SPC_CPK_TARGET,  color="#22c55e", lw=1.2, ls="--",
                   label=f"Target Cpk = {SPC_CPK_TARGET}")

        for bar, (_, row) in zip(bars, df.iterrows()):
            ax.text(bar.get_width() + 0.005,
                    bar.get_y() + bar.get_height()/2,
                    f"Cpk={row['cpk']:.4f}  σ={row['sigma_level']:.2f}",
                    va="center", fontsize=8)

        patches = [
            mpatches.Patch(color="#22c55e", label="World class (≥1.67)"),
            mpatches.Patch(color="#3b82f6", label="Capable (≥1.33)"),
            mpatches.Patch(color="#f59e0b", label="Marginal (≥1.0)"),
            mpatches.Patch(color=IOCL_RED,  label="Incapable (<1.0)"),
        ]
        ax.legend(handles=patches, loc="lower right", fontsize=8)
        ax.set_xlabel("Cpk (Process Capability Index)")
        ax.set_title("Process Capability — Cpk for All SPC Parameters\n"
                     "Target: Cpk ≥ 1.33 (4σ)  ·  Current average ≈ 0.62")
        ax.set_xlim(0, df["cpk"].max() * 1.25)
        fig.tight_layout()
        self._save(fig, "capability_comparison.png")

    # ── 3. WE violation heatmap ───────────────────────────────────────────
    def plot_violation_heatmap(self):
        if self.violations_df is None or self.violations_df.empty:
            return

        pivot = (
            self.violations_df
            .groupby(["parameter","rule_name"])
            .size()
            .unstack(fill_value=0)
        )
        rule_order = [c for c in [
            "R1: Point beyond 3σ",
            "R2: 2 of 3 beyond 2σ (same side)",
            "R3: 4 of 5 beyond 1σ (same side)",
            "R4: 8 consecutive same side of mean",
        ] if c in pivot.columns]
        pivot = pivot[rule_order]
        pivot.index = [p.replace("_"," ") for p in pivot.index]

        fig, ax = plt.subplots(figsize=(9, max(5, len(pivot)*0.55)))
        im = ax.imshow(pivot.values, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(
            [c.split(":")[0] for c in pivot.columns], fontsize=9)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=8)

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                col = "white" if val > pivot.values.max()*0.6 else "black"
                ax.text(j, i, str(val), ha="center", va="center",
                        fontsize=9, color=col, fontweight="bold")

        fig.colorbar(im, ax=ax, label="Violation count")
        ax.set_title("Western Electric Rule Violations — Heatmap\n"
                     "Darker = more violations  ·  R3 dominates (process drift)")
        ax.set_xlabel("Rule")
        fig.tight_layout()
        self._save(fig, "violation_heatmap.png")

    # ── 4. PPM comparison ─────────────────────────────────────────────────
    def plot_ppm_comparison(self):
        if self.capability_df is None or self.capability_df.empty:
            return

        df = self.capability_df.sort_values("ppm", ascending=False)
        clf_colors = {
            "world_class": "#22c55e",
            "capable":     "#3b82f6",
            "marginal":    "#f59e0b",
            "incapable":   IOCL_RED,
        }
        colors = df["classification"].map(clf_colors).fillna("#9ca3af")

        fig, ax = plt.subplots(figsize=(9, max(5, len(df)*0.5)))
        bars = ax.barh(
            df["parameter"].str.replace("_"," "),
            df["ppm"], color=colors, height=0.7,
        )
        ax.axvline(66,    color="#22c55e", lw=1.2, ls="--",
                   label="World class (66 PPM / Cpk≥1.67)")
        ax.axvline(6210,  color="#3b82f6", lw=1.2, ls="--",
                   label="Capable (6,210 PPM / Cpk≥1.33)")
        ax.axvline(66807, color="#f59e0b", lw=1.2, ls="--",
                   label="Minimum (66,807 PPM / Cpk=1.0)")

        for bar, (_, row) in zip(bars, df.iterrows()):
            ax.text(bar.get_width() + 200,
                    bar.get_y() + bar.get_height()/2,
                    f"{int(row['ppm']):,} PPM",
                    va="center", fontsize=8)

        ax.legend(loc="lower right", fontsize=7.5)
        ax.set_xlabel("Defective parts per million (PPM)")
        ax.set_title("Process Defect Rate — PPM for All SPC Parameters\n"
                     "Target: ≤66 PPM (6σ)  ·  Current: ~60,000–90,000 PPM")
        fig.tight_layout()
        self._save(fig, "ppm_comparison.png")

    def generate_all(self):
        log.info("Generating all SPC charts...")
        self.load()
        self.plot_control_charts()
        self.plot_capability_comparison()
        self.plot_violation_heatmap()
        self.plot_ppm_comparison()
        log.info(f"All SPC charts saved to {SPC_CHARTS_DIR}")


if __name__ == "__main__":
    SPCVisualizer().generate_all()
