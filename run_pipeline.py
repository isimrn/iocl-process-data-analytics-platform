"""
run_pipeline.py
───────────────────────────────────────────────────────────────────────
IOCL Process Data Analytics Platform — Full Pipeline Runner

Runs all 5 analysis modules in the correct dependency order:
    Module 1: Data Cleaning & Preprocessing
    Module 2: Exploratory Data Analysis
    Module 3: Root-Cause Analysis
    Module 4: Bottleneck Detection
    Module 5: Statistical Process Control

After this completes, open src/dashboard/dashboard.html in a browser.

Usage:
    python run_pipeline.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

STEPS = [
    ("Module 1 — Data Cleaning & Preprocessing",
     "src.preprocessing.clean_data", "DataCleaner"),
    ("Module 2 — Exploratory Data Analysis",
     "src.eda.explore_data", "EDAAnalyzer"),
    ("Module 3 — Root-Cause Analysis",
     "src.rca.rca_engine", "RCAEngine"),
    ("Module 4 — Bottleneck Detection",
     "src.bottleneck.bottleneck_engine", "BottleneckEngine"),
    ("Module 5 — Statistical Process Control",
     "src.spc.spc_engine", "SPCEngine"),
]


def run():
    print("=" * 60)
    print("IOCL PROCESS DATA ANALYTICS PLATFORM")
    print("Full pipeline run — Modules 1 through 5")
    print("=" * 60)

    total_start = time.time()
    failed = []

    for label, module_path, class_name in STEPS:
        print(f"\n▶  {label}")
        t0 = time.time()
        try:
            mod = __import__(module_path, fromlist=[class_name])
            engine_class = getattr(mod, class_name)
            engine_class().run_pipeline()
            elapsed = time.time() - t0
            print(f"   ✅  Complete ({elapsed:.1f}s)")
        except Exception as e:
            elapsed = time.time() - t0
            print(f"   ❌  FAILED ({elapsed:.1f}s): {e}")
            failed.append(label)

    total = time.time() - total_start
    print("\n" + "=" * 60)
    if not failed:
        print(f"ALL MODULES COMPLETE in {total:.1f}s")
        print("\nNext step: open the dashboard")
        print("  → src/dashboard/dashboard.html")
    else:
        print(f"PIPELINE FINISHED WITH ERRORS in {total:.1f}s")
        for f in failed:
            print(f"  ✗ {f}")
    print("=" * 60)


if __name__ == "__main__":
    run()
