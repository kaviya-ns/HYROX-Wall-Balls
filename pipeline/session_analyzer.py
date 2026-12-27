"""
Session-level analysis and plain-language coaching takeaways for a HYROX Wall Balls set.

Produces:
  - Total reps, proper vs. no-rep vs. unreliable counts & pass rate
  - Most common fault
  - Rep tempo (average s/rep, reps/min) and tempo drift across the set (first half vs second half)
  - Squat depth drift across the set (fatigue indicator)
  - 1-2 actionable, plain-language coaching takeaways
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np

from pipeline.rule_engine import RepEvaluation


@dataclass
class SessionSummary:
    total_reps: int
    proper_reps: int
    no_reps: int
    unreliable_reps: int
    pass_rate_pct: float
    camera_view: str
    most_common_fault: str
    fault_counts: dict

    avg_rep_tempo_sec: float
    reps_per_min: float
    first_half_tempo_sec: float
    second_half_tempo_sec: float
    tempo_drift_pct: float  # Positive = slowed down in second half
    tempo_trend_label: str  # "Slowing down", "Steady", "Speeding up", "Too few reps"

    not_assessable_summary: List[str] = field(default_factory=list)
    coaching_takeaways: List[str] = field(default_factory=list)


def analyze_session(
    evaluations: List[RepEvaluation],
    camera_view: str,
) -> SessionSummary:
    """Compute end-of-clip session statistics and coaching takeaways."""
    total = len(evaluations)
    proper = sum(1 for e in evaluations if e.verdict == "PROPER")
    no_rep = sum(1 for e in evaluations if e.verdict == "NO-REP")
    unrel = sum(1 for e in evaluations if e.verdict == "UNRELIABLE")

    assessable_total = proper + no_rep
    pass_rate = (100.0 * proper / assessable_total) if assessable_total > 0 else 0.0

    # Fault frequency
    all_faults = [f for e in evaluations for f in e.failed_rules]
    fault_counts = dict(Counter(all_faults))
    most_common_fault = (
        Counter(all_faults).most_common(1)[0][0] if all_faults else "None (clean set)"
    )

    # Tempo & pacing drift
    durations = [e.rep.duration_sec for e in evaluations]
    if durations:
        avg_tempo = float(np.mean(durations))
        rpm = 60.0 / avg_tempo if avg_tempo > 0 else 0.0
    else:
        avg_tempo, rpm = 0.0, 0.0

    if len(durations) >= 4:
        mid = len(durations) // 2
        first_half = float(np.mean(durations[:mid]))
        second_half = float(np.mean(durations[mid:]))
        drift_pct = ((second_half - first_half) / first_half) * 100.0 if first_half > 0 else 0.0
        if drift_pct > 10.0:
            trend = f"Slowing down (+{drift_pct:.0f}% slower in 2nd half)"
        elif drift_pct < -10.0:
            trend = f"Speeding up ({drift_pct:.0f}% faster in 2nd half)"
        else:
            trend = f"Steady ({drift_pct:+.0f}% change)"
    else:
        first_half = avg_tempo
        second_half = avg_tempo
        drift_pct = 0.0
        trend = "Too few reps to measure drift"

    # Unique not-assessable rules across session
    na_set = []
    for e in evaluations:
        for r in e.not_assessable_rules:
            if r not in na_set:
                na_set.append(r)

    # Generate 1-2 concise, plain-language coaching takeaways
    takeaways: List[str] = []

    if total == 0:
        takeaways.append(
            "No complete Wall Ball repetitions were detected — check that one athlete is clearly visible from head to ankle."
        )
    else:
        # Takeaway 1: Primary form / fault insight
        if assessable_total == 0 and unrel > 0:
            takeaways.append(
                f"Verdicts withheld on all {unrel}/{total} reps (`UNRELIABLE`) because core lower-body landmarks "
                f"were cropped out of frame or occluded. Reframe the camera so head-to-ankle stays visible."
            )
        elif no_rep > 0:
            top_fault = most_common_fault
            top_count = fault_counts.get(top_fault, 0)
            if "Shallow Squat" in top_fault:
                # Check if shallow squats cluster in the second half (fatigue)
                shallow_indices = [
                    e.rep.rep_index
                    for e in evaluations
                    if any("Shallow Squat" in f for f in e.failed_rules)
                ]
                late_cluster = (
                    len(shallow_indices) >= 2 and np.mean(shallow_indices) > (total + 1) / 2.0 + 0.5
                )
                if late_cluster:
                    takeaways.append(
                        f"Depth faded under fatigue: {top_count}/{total} reps were flagged for shallow squats, "
                        f"mostly in the second half of the set (reps {shallow_indices}). Break into smaller, "
                        f"planned sets earlier so you don't donate extra no-rep squats to the judge."
                    )
                else:
                    takeaways.append(
                        f"Squat depth is the #1 no-rep risk ({top_count}/{total} reps shallow). "
                        f"Cue 'hips clearly below knees' at the bottom of every rep — HYROX judges give no warnings on Wall Balls."
                    )
            elif "Overhead Throw" in top_fault:
                takeaways.append(
                    f"Incomplete overhead extension on {top_count}/{total} reps — drive explosively through your legs "
                    f"and finish tall with hands above head so the ball reliably reaches the target."
                )
            elif "Lockout" in top_fault:
                takeaways.append(
                    f"Incomplete upright lockout on {top_count}/{total} reps — stand fully tall (hips and knees extended) "
                    f"through the throw rather than rushing straight back into the next squat."
                )
            else:
                takeaways.append(
                    f"Primary fault: {top_fault} ({top_count}/{total} reps). Clean this up before pushing set speed."
                )
        else:
            takeaways.append(
                f"Clean set: all {proper} assessable reps met HYROX movement standards for squat depth, lockout, and throw drive."
            )

        # Takeaway 2: Pacing / fatigue / posture / view honesty
        lean_warnings = sum(1 for e in evaluations if any("torso lean" in w.lower() for w in e.warnings))
        if len(durations) >= 4 and drift_pct > 12.0:
            takeaways.append(
                f"Tempo slowed from {first_half:.2f} s/rep to {second_half:.2f} s/rep (+{drift_pct:.0f}%). "
                f"Focus on catching the ball directly into the squat descent rather than pausing at the chest."
            )
        elif lean_warnings >= max(2, total // 3):
            takeaways.append(
                f"Chest dropped forward on {lean_warnings}/{total} reps. Keep your elbows under the ball and torso upright "
                f"so your lower back doesn't fatigue before rep 100."
            )
        elif camera_view == "front_or_rear":
            takeaways.append(
                "Note: This clip was filmed front/rear-on, so squat depth and hip lockout were marked 'not assessable from this view'. "
                "Re-film from a 45°–90° side angle for full depth judging."
            )
        elif unrel > 0:
            takeaways.append(
                f"{unrel}/{total} rep(s) had low pose-tracking confidence (occlusion/blur) and were withheld rather than guessed."
            )
        else:
            takeaways.append(
                f"Consistent pacing at {avg_tempo:.2f} s/rep ({rpm:.0f} reps/min) — a sustainable rhythm for 100 HYROX reps. "
                f"Note: target contact (2.70 m / 3.00 m) is not verifiable from pose alone."
            )

    return SessionSummary(
        total_reps=total,
        proper_reps=proper,
        no_reps=no_rep,
        unreliable_reps=unrel,
        pass_rate_pct=pass_rate,
        camera_view=camera_view,
        most_common_fault=most_common_fault,
        fault_counts=fault_counts,
        avg_rep_tempo_sec=avg_tempo,
        reps_per_min=rpm,
        first_half_tempo_sec=first_half,
        second_half_tempo_sec=second_half,
        tempo_drift_pct=drift_pct,
        tempo_trend_label=trend,
        not_assessable_summary=na_set,
        coaching_takeaways=takeaways[:2],
    )
