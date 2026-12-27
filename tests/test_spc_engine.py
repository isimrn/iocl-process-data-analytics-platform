"""
tests/test_spc_engine.py
Run:  python tests/test_spc_engine.py
Requires: engineered_data.csv (run Module 1 first)
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    ENGINEERED_CSV_PATH, SPC_PARAMETERS, SPC_SPEC_LIMITS,
    SPC_LIMITS_CSV, SPC_VIOLATIONS_CSV,
    SPC_CAPABILITY_CSV, SPC_REPORT_JSON,
    SPC_CPK_MINIMUM, SPC_CPK_TARGET,
)
from src.spc.we_rules import (
    detect_all_violations, detect_rule1, detect_rule2,
    detect_rule3, detect_rule4, violation_summary,
)
from src.spc.spc_engine import SPCEngine


def run_tests():
    results = []

    def check(name, expr):
        try:
            ok = bool(expr)
        except Exception as e:
            ok = False
            name = f"{name}  [ERR: {e}]"
        results.append((name, ok))

    # ────────────────────────────────────────────────────────────────────
    # we_rules.py — pure numpy tests (no data file needed)
    # ────────────────────────────────────────────────────────────────────

    # Rule 1 — point beyond 3σ
    sig_r1 = np.zeros(20)
    sig_r1[10] = 10.0   # far above 3σ (mean=0, std≈0.47 → UCL≈1.4)
    viols_r1 = detect_rule1(sig_r1, ucl=1.5, lcl=-1.5)
    check("R1: spike detected",       len(viols_r1) >= 1)
    check("R1: correct index",        any(v.index == 10 for v in viols_r1))
    check("R1: zone is above",        viols_r1[0].zone == "above")
    check("R1: clean signal → 0",     len(detect_rule1(np.zeros(50), 1.5, -1.5)) == 0)

    # Rule 2 — 2/3 beyond 2σ
    sig_r2  = np.zeros(10)
    sig_r2[5] = 2.5; sig_r2[6] = 2.6   # two consecutive above 2σ
    viols_r2 = detect_rule2(sig_r2, ucl2=2.0, lcl2=-2.0)
    check("R2: 2-of-3 above 2σ detected", len(viols_r2) >= 1)
    check("R2: clean signal → 0",
          len(detect_rule2(np.zeros(50), 2.0, -2.0)) == 0)

    # Rule 3 — 4/5 beyond 1σ
    sig_r3    = np.zeros(10)
    sig_r3[3:8] = 1.5   # 5 consecutive above 1σ
    viols_r3 = detect_rule3(sig_r3, ucl1=1.0, lcl1=-1.0)
    check("R3: 4-of-5 above 1σ detected", len(viols_r3) >= 1)

    # Rule 4 — 8 consecutive same side
    sig_r4     = np.zeros(20)
    sig_r4[5:14] = 0.5   # 9 consecutive above mean (0)
    viols_r4 = detect_rule4(sig_r4, mean=0.0)
    check("R4: 8-consecutive above mean detected", len(viols_r4) >= 1)
    check("R4: clean oscillating signal → 0",
          len(detect_rule4(
              np.array([1,-1]*25, dtype=float), mean=0.0)) == 0)

    # detect_all_violations
    sig_all = np.concatenate([np.zeros(50), np.ones(10)*4.0, np.zeros(40)])
    all_viols = detect_all_violations(sig_all, mean=0.0, std=1.0)
    check("detect_all_violations returns list",   isinstance(all_viols, list))
    check("detect_all_violations finds R1 spike", any(v.rule_id == 1 for v in all_viols))
    check("violations sorted by index",
          all(all_viols[i].index <= all_viols[i+1].index
              for i in range(len(all_viols)-1)))

    # violation_summary
    summary = violation_summary(all_viols)
    check("violation_summary has R1–R4 keys",
          all(f"R{r}" in summary for r in range(1,5)))
    check("violation_summary total = sum of rules",
          summary["total"] == sum(summary[f"R{r}"] for r in range(1,5)))

    # Violation dataclass to_dict
    check("Violation.to_dict has correct keys",
          all(k in all_viols[0].to_dict()
              for k in ("index","rule_id","rule_name","value","zone")))

    # ────────────────────────────────────────────────────────────────────
    # SPCEngine tests (require engineered_data.csv)
    # ────────────────────────────────────────────────────────────────────
    if not ENGINEERED_CSV_PATH.exists():
        print("\n[SKIP] engineered_data.csv not found — run Module 1 first")
    else:
        engine = SPCEngine()
        engine.run_pipeline()

        # Load
        check("DataFrame loaded",
              engine.df is not None and len(engine.df) > 0)

        # Control limits
        check("Control limits not empty",
              engine.control_limits is not None and len(engine.control_limits) > 0)
        required_lim_cols = {"parameter","mean","std","ucl","lcl",
                             "ucl2","lcl2","ucl1","lcl1","n"}
        check("Control limit columns complete",
              required_lim_cols.issubset(set(engine.control_limits.columns)))
        check("UCL > mean > LCL for all params",
              ((engine.control_limits["ucl"] > engine.control_limits["mean"]) &
               (engine.control_limits["mean"] > engine.control_limits["lcl"])).all())
        check("UCL = mean + 3*std",
              ((engine.control_limits["ucl"] -
                engine.control_limits["mean"] -
                3*engine.control_limits["std"]).abs() < 1e-3).all())
        check("LCL = mean - 3*std",
              ((engine.control_limits["mean"] -
                engine.control_limits["lcl"] -
                3*engine.control_limits["std"]).abs() < 1e-3).all())
        check("UCL2 = mean + 2*std",
              ((engine.control_limits["ucl2"] -
                engine.control_limits["mean"] -
                2*engine.control_limits["std"]).abs() < 1e-3).all())
        check("All SPC params have limits",
              all(p in engine.control_limits["parameter"].values
                  for p in SPC_PARAMETERS
                  if p in engine.df.columns))

        # Violations
        check("Violations DataFrame not empty",
              engine.violations_df is not None and len(engine.violations_df) > 0)
        check("Violations has required columns",
              {"parameter","timestamp","index","rule_id","rule_name",
               "value","zone"}.issubset(set(engine.violations_df.columns)))
        check("Rule IDs are 1–4",
              engine.violations_df["rule_id"].isin([1,2,3,4]).all())
        check("Zone values are above/below",
              engine.violations_df["zone"].isin(["above","below"]).all())
        check("R1 violations = 0 (no 3σ breaches in this dataset)",
              (engine.violations_df["rule_id"] == 1).sum() == 0)
        check("R3 violations dominate (process drift)",
              (engine.violations_df["rule_id"] == 3).sum() >
              (engine.violations_df["rule_id"] == 4).sum())
        check("All violation timestamps are strings",
              isinstance(engine.violations_df["timestamp"].iloc[0], str))

        # Capability
        check("Capability DataFrame not empty",
              engine.capability is not None and len(engine.capability) > 0)
        check("Capability has required columns",
              {"parameter","cp","cpk","cpu","cpl","sigma_level",
               "ppm","classification"}.issubset(set(engine.capability.columns)))
        check("Cp values positive",     (engine.capability["cp"]  > 0).all())
        check("Cpk values positive",    (engine.capability["cpk"] > 0).all())
        check("Cpk ≤ Cp always",        (engine.capability["cpk"] <= engine.capability["cp"] + 1e-6).all())
        check("Sigma level = Cpk × 3",
              ((engine.capability["sigma_level"] -
                engine.capability["cpk"] * 3).abs() < 1e-2).all())
        check("PPM values positive",    (engine.capability["ppm"] > 0).all())
        check("PPM < 1,000,000",        (engine.capability["ppm"] < 1e6).all())
        valid_clf = {"world_class","capable","marginal","incapable"}
        check("Classification values valid",
              set(engine.capability["classification"].unique()).issubset(valid_clf))
        check("Most parameters incapable (Cpk<1.0) - expected >80%",
              (engine.capability["cpk"] < SPC_CPK_MINIMUM).mean() > 0.8)
        check("All spec-limit params in capability table",
              all(p in engine.capability["parameter"].values
                  for p in SPC_SPEC_LIMITS))
        check("Sorted descending by Cpk",
              engine.capability["cpk"].is_monotonic_decreasing)

        # Report
        check("Primary bottleneck identified",
              len(engine.report.most_violated_param) > 0)
        check("Incapable list non-empty",
              len(engine.report.incapable_parameters) > 0)
        check("Overall sigma level ~1.7",
              1.5 < engine.report.overall_sigma_level < 2.5)

        # Output files
        check("Control limits CSV exists",  SPC_LIMITS_CSV.exists())
        check("Violations CSV exists",      SPC_VIOLATIONS_CSV.exists())
        check("Capability CSV exists",      SPC_CAPABILITY_CSV.exists())
        check("SPC report JSON exists",     SPC_REPORT_JSON.exists())

        with open(SPC_REPORT_JSON) as f:
            rep = json.load(f)
        for field in ("total_violations","incapable_parameters",
                      "recommendations","overall_sigma_level"):
            check(f"Report JSON has '{field}'", field in rep)
        check("Recommendations non-empty",  len(rep["recommendations"]) > 0)

    # ────────────────────────────────────────────────────────────────────
    # Summary
    # ────────────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("MODULE 5 (SPC) — TEST RESULTS")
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
