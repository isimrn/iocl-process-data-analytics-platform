"""
tests/test_bottleneck_engine.py
Run:  python tests/test_bottleneck_engine.py
Requires: engineered_data.csv (run Module 1 first)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    BOTTLENECK_CV_CSV, BOTTLENECK_STAGE_CSV,
    BOTTLENECK_WHATIF_CSV, BOTTLENECK_REPORT_JSON,
    BOTTLENECK_CV_THRESHOLD, ENGINEERED_CSV_PATH,
    PROCESS_STAGES, WHATIF_SCENARIOS,
)
from src.bottleneck.bottleneck_engine import BottleneckEngine


def run_tests():
    results = []

    def check(name, expr):
        try:
            ok = bool(expr)
        except Exception as e:
            ok = False
            name = f"{name}  [ERR: {e}]"
        results.append((name, ok))

    if not ENGINEERED_CSV_PATH.exists():
        print("[SKIP] engineered_data.csv not found — run Module 1 first")
        return True

    engine = BottleneckEngine()
    engine.run_pipeline()

    # ── Load ──────────────────────────────────────────────────────────────
    check("DataFrame loaded", engine.df is not None and len(engine.df) > 0)
    check("Row count matches CSV",
          len(engine.df) == len(pd.read_csv(ENGINEERED_CSV_PATH)))

    # ── CV ranking ────────────────────────────────────────────────────────
    check("CV ranking not empty",
          engine.cv_ranking is not None and len(engine.cv_ranking) > 0)
    check("CV ranking has required columns",
          {"parameter","mean","std","cv_pct","classification"}
          .issubset(set(engine.cv_ranking.columns)))
    check("CV% values are non-negative",
          (engine.cv_ranking["cv_pct"] >= 0).all())
    check("CV% values are finite",
          np.isfinite(engine.cv_ranking["cv_pct"]).all())
    check("No near-zero mean columns in ranking",
          (engine.cv_ranking["cv_pct"] < 1000).all())
    check("Deviation columns excluded from ranking",
          "Reactor_Temp_Deviation" not in engine.cv_ranking["parameter"].values)
    valid_clf = {"bottleneck","moderate","stable"}
    check("Classification values valid",
          set(engine.cv_ranking["classification"].unique()).issubset(valid_clf))
    check("Sorted descending by CV%",
          engine.cv_ranking["cv_pct"].is_monotonic_decreasing)
    check("Bottleneck cols classified correctly",
          (engine.cv_ranking[engine.cv_ranking["cv_pct"] > BOTTLENECK_CV_THRESHOLD]
           ["classification"] == "bottleneck").all())
    check("Stable cols classified correctly",
          (engine.cv_ranking[engine.cv_ranking["cv_pct"] <= 10]
           ["classification"] == "stable").all())

    # ── Impact columns ────────────────────────────────────────────────────
    check("Yield impact columns present",
          {"yield_when_stable","yield_when_stressed","yield_delta","impact_p_value"}
          .issubset(set(engine.cv_ranking.columns)))
    check("Yield when stable not null (for numeric params)",
          engine.cv_ranking["yield_when_stable"].notna().all())
    check("P-values in [0,1] where present",
          engine.cv_ranking["impact_p_value"].dropna().between(0,1).all())

    # ── Stage analysis ────────────────────────────────────────────────────
    check("Stage analysis not empty",
          engine.stage_analysis is not None and len(engine.stage_analysis) > 0)
    check("Stage analysis columns present",
          {"stage","avg_cv_pct","max_cv_pct","worst_parameter","saturation_idx"}
          .issubset(set(engine.stage_analysis.columns)))
    check("All configured stages present",
          set(PROCESS_STAGES.keys()).issubset(
              set(engine.stage_analysis["stage"].tolist())))
    check("Avg CV pct non-negative",
          (engine.stage_analysis["avg_cv_pct"] >= 0).all())
    check("Saturation index in [0,100]",
          engine.stage_analysis["saturation_idx"].between(0,100).all())
    check("Stage sorted descending by avg_cv",
          engine.stage_analysis["avg_cv_pct"].is_monotonic_decreasing)
    check("System bottleneck stage identified",
          len(engine.report.system_bottleneck_stage) > 0)

    # ── What-if ───────────────────────────────────────────────────────────
    check("What-if results not empty",
          engine.whatif_results is not None and len(engine.whatif_results) > 0)
    check("What-if columns present",
          {"parameter","current_cv_pct","target_cv_pct",
           "cv_reduction_pct","estimated_yield_gain","estimated_new_yield"}
          .issubset(set(engine.whatif_results.columns)))
    check("All whatif scenario params present",
          set(WHATIF_SCENARIOS.keys()).issubset(
              set(engine.whatif_results["parameter"].tolist())))
    check("Estimated new yield > current yield (positive gain)",
          (engine.whatif_results["estimated_new_yield"] >=
           engine.whatif_results["current_yield"]).all())
    check("Priority ranks unique",
          engine.whatif_results["priority_rank"].nunique() == len(engine.whatif_results))

    # ── Report ────────────────────────────────────────────────────────────
    check("Primary bottleneck identified",
          len(engine.report.primary_bottleneck) > 0)
    check("Primary bottleneck CV > threshold",
          engine.report.primary_bottleneck_cv > BOTTLENECK_CV_THRESHOLD)
    check("Recommendations list non-empty",
          len(engine.report.recommendations) > 0)
    check("Whatif best action non-empty",
          len(engine.report.whatif_best_action) > 0)

    # ── Output files ──────────────────────────────────────────────────────
    check("CV ranking CSV exists",     BOTTLENECK_CV_CSV.exists())
    check("Stage analysis CSV exists", BOTTLENECK_STAGE_CSV.exists())
    check("What-if CSV exists",        BOTTLENECK_WHATIF_CSV.exists())
    check("Report JSON exists",        BOTTLENECK_REPORT_JSON.exists())

    with open(BOTTLENECK_REPORT_JSON) as f:
        rep = json.load(f)
    check("Report JSON has primary_bottleneck",   "primary_bottleneck"   in rep)
    check("Report JSON has recommendations",      "recommendations"      in rep)
    check("Report JSON has stage_cv_summary",     "stage_cv_summary"     in rep)
    check("Report JSON has whatif_best_action",   "whatif_best_action"   in rep)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("MODULE 4 (BOTTLENECK) — TEST RESULTS")
    print("="*60)
    for name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    n_pass = sum(1 for _, r in results if r)
    print("="*60)
    print(f"  {n_pass}/{len(results)} tests passed")
    print("  ALL TESTS PASSED" if n_pass == len(results) else "  SOME TESTS FAILED")
    print("="*60)
    return n_pass == len(results)


if __name__ == "__main__":
    run_tests()
