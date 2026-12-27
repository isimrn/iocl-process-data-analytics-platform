"""
tests/test_rca_engine.py  —  Unit tests for Module 3 (RCA)
Run:  python tests/test_rca_engine.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    ENGINEERED_CSV_PATH, RCA_CANDIDATE_COLUMNS, RCA_TARGET,
    RCA_CORRELATION_CSV, RCA_PARETO_CSV,
    RCA_FISHBONE_JSON, RCA_CHANGEPOINTS_CSV, RCA_REPORT_JSON,
)
from src.rca.changepoint import detect_changepoints, segment_stats
from src.rca.rca_engine import RCAEngine


def run_tests():
    results = []

    def check(name, expr):
        try:
            ok = bool(expr)
        except Exception as e:
            ok = False
            name = f"{name} [ERR: {e}]"
        results.append((name, ok))

    # ── changepoint.py tests (pure numpy, no data needed) ────────────────
    # Constant signal — no breaks
    sig = np.ones(100)
    bkps = detect_changepoints(sig, penalty=10, smooth_window=1)
    check("Constant signal → no interior breaks", bkps == [100])

    # Clear step change at midpoint
    sig2 = np.concatenate([np.zeros(60), np.ones(60)*10])
    bkps2 = detect_changepoints(sig2, penalty=5, smooth_window=1)
    interior = [b for b in bkps2 if b != len(sig2)]
    check("Step-change signal → at least 1 break detected", len(interior) >= 1)
    check("Step-change break near midpoint", any(50 <= b <= 70 for b in interior))

    # Output is sorted
    sig3 = np.random.randn(200)
    bkps3 = detect_changepoints(sig3, penalty=5, smooth_window=1)
    check("Breakpoints returned sorted", bkps3 == sorted(bkps3))

    # Last element is always n
    check("Last breakpoint == len(signal)", bkps3[-1] == len(sig3))

    # segment_stats returns correct keys
    signal = np.array([1.0]*30 + [5.0]*30)
    ts = pd.Series(pd.date_range("2025-01-01", periods=60, freq="5min"))
    segs = segment_stats(signal, ts, [30, 60])
    check("segment_stats returns 2 segments", len(segs) == 2)
    for key in ("segment_id","start_idx","end_idx","mean","std","n","pct_change_from_prev"):
        check(f"segment_stats has key '{key}'", key in segs[0])

    # ── RCAEngine tests (require engineered_data.csv) ─────────────────────
    if not ENGINEERED_CSV_PATH.exists():
        print("\n[SKIP] RCAEngine tests — run Module 1 first to create engineered_data.csv")
    else:
        engine = RCAEngine()
        engine.run_pipeline()

        # Load
        check("DataFrame loaded", engine.df is not None and len(engine.df) > 0)

        # Correlations
        check("Correlations not empty", engine.correlations is not None and len(engine.correlations) > 0)
        cols_needed = {"parameter","pearson_r","abs_r","p_value","significance","classification"}
        check("Correlation columns complete", cols_needed.issubset(set(engine.correlations.columns)))
        check("Pearson r in [-1,1]", engine.correlations["pearson_r"].between(-1,1).all())
        check("p_value in [0,1]",    engine.correlations["p_value"].between(0,1).all())
        check("abs_r == |r|",
              (engine.correlations["abs_r"] - engine.correlations["pearson_r"].abs()).abs().max() < 1e-6)
        valid_clf = {"significant","marginal","noise"}
        check("Classification values valid",
              set(engine.correlations["classification"].unique()).issubset(valid_clf))
        check("Target not in correlations",
              RCA_TARGET not in engine.correlations["parameter"].values)
        testable = [c for c in RCA_CANDIDATE_COLUMNS
                    if c in engine.df.columns and c != RCA_TARGET]
        check("All candidate columns tested",
              set(testable).issubset(set(engine.correlations["parameter"])))

        # Pareto
        check("Pareto not empty", engine.pareto is not None and len(engine.pareto) > 0)
        check("Pareto counts positive", (engine.pareto["count"] > 0).all())
        check("Cumulative % ends near 100",
              abs(engine.pareto["cumulative_pct"].iloc[-1] - 100.0) < 1.0)

        # Fishbone
        check("Fishbone has 6 categories", engine.fishbone is not None and
              len(engine.fishbone.get("categories",{})) == 6)
        expected_cats = {"Machine","Method","Material","Manpower","Measurement","Mother Nature"}
        check("Fishbone category names correct",
              set(engine.fishbone["categories"].keys()) == expected_cats)
        for cat, causes in engine.fishbone["categories"].items():
            for cause in causes:
                check(f"Fishbone {cat}→{cause['parameter']} has 'observation'",
                      "observation" in cause)

        # Change-points
        check("Change-point results not empty",
              engine.changepoint_results is not None and len(engine.changepoint_results) > 0)
        check("Product_Yield in changepoint results",
              RCA_TARGET in engine.changepoint_results["parameter"].unique())

        # Output files
        check("RCA correlation CSV exists",  RCA_CORRELATION_CSV.exists())
        check("RCA Pareto CSV exists",       RCA_PARETO_CSV.exists())
        check("RCA fishbone JSON exists",    RCA_FISHBONE_JSON.exists())
        check("RCA changepoints CSV exists", RCA_CHANGEPOINTS_CSV.exists())
        check("RCA report JSON exists",      RCA_REPORT_JSON.exists())

        # Report JSON structure
        with open(RCA_REPORT_JSON) as f:
            rep = json.load(f)
        for field in ("target_variable","significant_causes",
                      "primary_finding","recommendations"):
            check(f"Report has field '{field}'", field in rep)
        check("Significant causes is list", isinstance(rep["significant_causes"], list))
        check("Recommendations is list",    isinstance(rep["recommendations"], list))
        check("Primary finding non-empty",  len(rep["primary_finding"]) > 20)

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("MODULE 3 (RCA) — TEST RESULTS")
    print("="*60)
    for name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    n_pass = sum(1 for _,r in results if r)
    print("="*60)
    print(f"  {n_pass}/{len(results)} tests passed")
    if n_pass == len(results):
        print("  ALL TESTS PASSED")
    print("="*60)
    return n_pass == len(results)


if __name__ == "__main__":
    run_tests()
