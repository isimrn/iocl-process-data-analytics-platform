"""
src/spc/we_rules.py
───────────────────────────────────────────────────────────────────────────
WESTERN ELECTRIC RULES DETECTOR
Owner: Member 4 (SPC & Six Sigma)

Implements the 4 most widely used Western Electric rules as a standalone,
stateless module.  All rules operate on a 1-D numpy array of process
values and three pre-computed sigma zone boundaries.

Why separate from spc_engine.py?
    - Rules can be imported and unit-tested in isolation without any
      DataFrame, CSV, or file I/O dependency.
    - Module 6 (Dashboard) can call detect_all_violations() on a live
      rolling window without running the full engine.
    - Future modules (DMAIC, alerting) import just this file.

Western Electric Rules — what they detect:
    Rule 1  One point beyond 3σ         → sudden large shift / spike
    Rule 2  2 of 3 consecutive beyond 2σ on same side
                                        → sustained drift near limits
    Rule 3  4 of 5 consecutive beyond 1σ on same side
                                        → process mean slowly shifting
    Rule 4  8 consecutive on same side of mean
                                        → confirmed process mean shift

Reference: Western Electric Company (1956). Statistical Quality Control
Handbook. Indianapolis, IN: Western Electric Co.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class Violation:
    """A single Western Electric rule violation."""
    index:       int     # 0-based index into the signal array
    rule_id:     int     # 1, 2, 3, or 4
    rule_name:   str
    value:       float   # observed value at this index
    zone:        str     # "above" or "below"

    def to_dict(self) -> dict:
        return {
            "index":     self.index,
            "rule_id":   self.rule_id,
            "rule_name": self.rule_name,
            "value":     round(float(self.value), 4),
            "zone":      self.zone,
        }


RULE_NAMES = {
    1: "R1: Point beyond 3σ",
    2: "R2: 2 of 3 beyond 2σ (same side)",
    3: "R3: 4 of 5 beyond 1σ (same side)",
    4: "R4: 8 consecutive same side of mean",
}


def detect_rule1(signal: np.ndarray, ucl: float, lcl: float) -> list[Violation]:
    """One point beyond ±3σ (UCL or LCL)."""
    violations = []
    for i, v in enumerate(signal):
        if v > ucl:
            violations.append(Violation(i, 1, RULE_NAMES[1], v, "above"))
        elif v < lcl:
            violations.append(Violation(i, 1, RULE_NAMES[1], v, "below"))
    return violations


def detect_rule2(signal: np.ndarray,
                 ucl2: float, lcl2: float) -> list[Violation]:
    """2 of any 3 consecutive points beyond ±2σ on the same side."""
    violations = []
    for i in range(2, len(signal)):
        seg = signal[i - 2: i + 1]
        if sum(v > ucl2 for v in seg) >= 2:
            violations.append(Violation(i, 2, RULE_NAMES[2], signal[i], "above"))
        elif sum(v < lcl2 for v in seg) >= 2:
            violations.append(Violation(i, 2, RULE_NAMES[2], signal[i], "below"))
    return violations


def detect_rule3(signal: np.ndarray,
                 ucl1: float, lcl1: float) -> list[Violation]:
    """4 of any 5 consecutive points beyond ±1σ on the same side."""
    violations = []
    for i in range(4, len(signal)):
        seg = signal[i - 4: i + 1]
        if sum(v > ucl1 for v in seg) >= 4:
            violations.append(Violation(i, 3, RULE_NAMES[3], signal[i], "above"))
        elif sum(v < lcl1 for v in seg) >= 4:
            violations.append(Violation(i, 3, RULE_NAMES[3], signal[i], "below"))
    return violations


def detect_rule4(signal: np.ndarray, mean: float) -> list[Violation]:
    """8 or more consecutive points on the same side of the mean."""
    violations = []
    for i in range(7, len(signal)):
        seg = signal[i - 7: i + 1]
        if all(v > mean for v in seg):
            violations.append(Violation(i, 4, RULE_NAMES[4], signal[i], "above"))
        elif all(v < mean for v in seg):
            violations.append(Violation(i, 4, RULE_NAMES[4], signal[i], "below"))
    return violations


def detect_all_violations(
    signal: np.ndarray,
    mean:   float,
    std:    float,
) -> list[Violation]:
    """
    Run all 4 Western Electric rules on `signal`.

    Parameters
    ----------
    signal : 1-D numpy array of process measurements (chronological order)
    mean   : process mean (from baseline period)
    std    : process standard deviation (from baseline period)

    Returns
    -------
    Deduplicated list of Violation objects sorted by index.
    A single point may trigger multiple rules — each is recorded separately
    so the dashboard can show which rule(s) fired at each timestamp.
    """
    ucl  = mean + 3 * std;  lcl  = mean - 3 * std
    ucl2 = mean + 2 * std;  lcl2 = mean - 2 * std
    ucl1 = mean + 1 * std;  lcl1 = mean - 1 * std

    all_viols: list[Violation] = []
    all_viols.extend(detect_rule1(signal, ucl, lcl))
    all_viols.extend(detect_rule2(signal, ucl2, lcl2))
    all_viols.extend(detect_rule3(signal, ucl1, lcl1))
    all_viols.extend(detect_rule4(signal, mean))

    # Sort by index; keep all (do NOT dedupe by index — one point can
    # violate multiple rules and both are operationally meaningful)
    all_viols.sort(key=lambda v: (v.index, v.rule_id))
    return all_viols


def violation_summary(violations: list[Violation]) -> dict:
    """Count violations per rule for reporting."""
    summary = {f"R{r}": 0 for r in range(1, 5)}
    for v in violations:
        summary[f"R{v.rule_id}"] += 1
    summary["total"] = len(violations)
    return summary
