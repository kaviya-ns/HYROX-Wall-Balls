"""
Rule-based form evaluation engine for HYROX Wall Balls.

Applies the centralized rules in `config/wall_balls_rules.py` to each segmented rep.
Explicitly handles:
  - Tracking reliability guards (returns UNRELIABLE instead of guessing)
  - Camera-view assessability (marks view-blocked rules as "NOT ASSESSABLE FROM THIS VIEW")
  - Pose-only blind spots (Target Contact, Bounce-Catch) carried into Part 2
"""

from dataclasses import dataclass, field
from typing import Dict, List
import numpy as np

from config.wall_balls_rules import RULE_CATALOG, WallBallConfig
from pipeline.geometry import FrameMetrics
from pipeline.rep_segmenter import RepSegment


@dataclass
class RuleCheckResult:
    rule_id: str
    rule_name: str
    status: str  # "PASS", "FAIL", "NOT_ASSESSABLE", "UNRELIABLE"
    measured: str
    threshold: str
    detail: str


@dataclass
class RepEvaluation:
    rep: RepSegment
    verdict: str  # "PROPER", "NO-REP", "UNRELIABLE"
    failed_rules: List[str] = field(default_factory=list)
    not_assessable_rules: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    rule_results: List[RuleCheckResult] = field(default_factory=list)

    # Key summary measurements for display & session analytics
    min_knee_angle_deg: float = np.nan
    max_hip_below_knee_norm: float = np.nan
    max_lockout_knee_deg: float = np.nan
    max_lockout_hip_deg: float = np.nan
    max_wrist_above_nose_norm: float = np.nan
    max_throw_elbow_deg: float = np.nan
    max_torso_lean_deg: float = np.nan
    mean_visibility: float = 0.0


def evaluate_reps(
    reps: List[RepSegment],
    metrics: List[FrameMetrics],
    camera_view: str,
    cfg: WallBallConfig,
) -> List[RepEvaluation]:
    """Evaluate every segmented repetition against the centralized HYROX Wall Balls rules."""
    evaluations: List[RepEvaluation] = []

    for rep in reps:
        rep_frames = metrics[rep.start_frame : rep.end_frame + 1]
        # Window around squat bottom (+/- 3 frames) for robust depth measurement
        b_lo = max(rep.start_frame, rep.squat_bottom_frame - 3)
        b_hi = min(rep.end_frame, rep.squat_bottom_frame + 3)
        bottom_frames = metrics[b_lo : b_hi + 1]

        # Window around throw / extension (squat bottom to throw peak + 3 frames)
        t_hi = min(len(metrics) - 1, max(rep.end_frame, rep.throw_peak_frame) + 3)
        throw_frames = metrics[rep.squat_bottom_frame : t_hi + 1]

        # Standing / lockout windows (start and end of rep)
        lockout_frames = (
            metrics[rep.start_frame : min(rep.squat_bottom_frame, rep.start_frame + 5) + 1]
            + metrics[max(rep.squat_bottom_frame, rep.end_frame - 5) : t_hi + 1]
        )

        # Visibility check across critical frames
        vis_vals = [m.core_visibility for m in rep_frames if m.detected]
        mean_vis = float(np.mean(vis_vals)) if vis_vals else 0.0
        bottom_vis = float(np.mean([m.core_visibility for m in bottom_frames if m.detected])) if bottom_frames else 0.0

        # Extract aggregate biomechanical measurements
        def _safe_min(frames, attr):
            vals = [getattr(m, attr) for m in frames if not np.isnan(getattr(m, attr))]
            return float(np.min(vals)) if vals else np.nan

        def _safe_max(frames, attr):
            vals = [getattr(m, attr) for m in frames if not np.isnan(getattr(m, attr))]
            return float(np.max(vals)) if vals else np.nan

        min_knee = _safe_min(bottom_frames, "knee_angle_deg")
        max_hip_below_knee = _safe_max(bottom_frames, "hip_below_knee_norm")
        max_lock_knee = _safe_max(lockout_frames, "knee_angle_deg")
        max_lock_hip = _safe_max(lockout_frames, "hip_angle_deg")
        max_wrist_above = _safe_max(throw_frames, "wrist_above_nose_norm")
        max_throw_elbow = _safe_max(throw_frames, "elbow_angle_deg")
        max_torso_lean = _safe_max(bottom_frames, "torso_lean_deg")

        rule_results: List[RuleCheckResult] = []
        failed_rules: List[str] = []
        not_assessable: List[str] = []
        warnings: List[str] = []

        # ------------------------------------------------------------------
        # Guard: Unreliable tracking / occlusion
        # ------------------------------------------------------------------
        if mean_vis < cfg.min_landmark_visibility or bottom_vis < cfg.min_landmark_visibility or np.isnan(min_knee):
            rule_results.append(
                RuleCheckResult(
                    rule_id="TRACKING_QUALITY",
                    rule_name="Landmark Tracking Confidence",
                    status="UNRELIABLE",
                    measured=f"mean vis={mean_vis:.2f}, bottom vis={bottom_vis:.2f}",
                    threshold=f">= {cfg.min_landmark_visibility:.2f}",
                    detail="Key landmarks occluded or low confidence; refusing to guess verdict.",
                )
            )
            evaluations.append(
                RepEvaluation(
                    rep=rep,
                    verdict="UNRELIABLE",
                    failed_rules=[],
                    not_assessable_rules=["TARGET_CONTACT", "NO_BOUNCE_CATCH"],
                    warnings=["Low pose-tracking confidence during rep — verdict withheld."],
                    rule_results=rule_results,
                    min_knee_angle_deg=min_knee,
                    max_hip_below_knee_norm=max_hip_below_knee,
                    max_lockout_knee_deg=max_lock_knee,
                    max_lockout_hip_deg=max_lock_hip,
                    max_wrist_above_nose_norm=max_wrist_above,
                    max_throw_elbow_deg=max_throw_elbow,
                    max_torso_lean_deg=max_torso_lean,
                    mean_visibility=mean_vis,
                )
            )
            continue

        # ------------------------------------------------------------------
        # Rule 1: Squat Depth (Hips Below Knees)
        # ------------------------------------------------------------------
        r1 = RULE_CATALOG["SQUAT_DEPTH"]
        if camera_view == "front_or_rear":
            # Pure front/rear view suffers severe sagittal foreshortening of knee/hip depth
            rule_results.append(
                RuleCheckResult(
                    rule_id=r1.rule_id,
                    rule_name=r1.name,
                    status="NOT_ASSESSABLE",
                    measured=f"hip-knee={max_hip_below_knee:+.2f} femur, knee={min_knee:.0f}°",
                    threshold=f"hip-knee >= {cfg.squat_depth_hip_below_knee_min:+.2f} & knee <= {cfg.squat_depth_max_knee_angle_deg:.0f}°",
                    detail="Not assessable reliably from front/rear camera view (sagittal foreshortening).",
                )
            )
            not_assessable.append(r1.rule_id)
        else:
            depth_pos_ok = (not np.isnan(max_hip_below_knee)) and (
                max_hip_below_knee >= cfg.squat_depth_hip_below_knee_min
            )
            depth_ang_ok = min_knee <= cfg.squat_depth_max_knee_angle_deg
            passed = depth_pos_ok and depth_ang_ok
            rule_results.append(
                RuleCheckResult(
                    rule_id=r1.rule_id,
                    rule_name=r1.name,
                    status="PASS" if passed else "FAIL",
                    measured=f"hip-knee={max_hip_below_knee:+.2f} femur, knee={min_knee:.0f}°",
                    threshold=f"hip-knee >= {cfg.squat_depth_hip_below_knee_min:+.2f} & knee <= {cfg.squat_depth_max_knee_angle_deg:.0f}°",
                    detail="Hips broke parallel below knees." if passed else "Shallow squat: hips did not descend below knee line.",
                )
            )
            if not passed:
                failed_rules.append("Shallow Squat (Hips Above Knees)")

        # ------------------------------------------------------------------
        # Rule 2: Upright Extension / Lockout
        # ------------------------------------------------------------------
        r2 = RULE_CATALOG["UPRIGHT_LOCKOUT"]
        if camera_view == "front_or_rear":
            rule_results.append(
                RuleCheckResult(
                    rule_id=r2.rule_id,
                    rule_name=r2.name,
                    status="NOT_ASSESSABLE",
                    measured=f"knee={max_lock_knee:.0f}°, hip={max_lock_hip:.0f}°",
                    threshold=f"knee >= {cfg.lockout_min_knee_angle_deg:.0f}°, hip >= {cfg.lockout_min_hip_angle_deg:.0f}°",
                    detail="Not assessable reliably from front/rear camera view.",
                )
            )
            not_assessable.append(r2.rule_id)
        else:
            lock_ok = (
                (not np.isnan(max_lock_knee))
                and (not np.isnan(max_lock_hip))
                and (max_lock_knee >= cfg.lockout_min_knee_angle_deg)
                and (max_lock_hip >= cfg.lockout_min_hip_angle_deg)
            )
            rule_results.append(
                RuleCheckResult(
                    rule_id=r2.rule_id,
                    rule_name=r2.name,
                    status="PASS" if lock_ok else "FAIL",
                    measured=f"knee={max_lock_knee:.0f}°, hip={max_lock_hip:.0f}°",
                    threshold=f"knee >= {cfg.lockout_min_knee_angle_deg:.0f}°, hip >= {cfg.lockout_min_hip_angle_deg:.0f}°",
                    detail="Full upright extension achieved." if lock_ok else "Incomplete upright lockout (hips/knees stayed bent).",
                )
            )
            if not lock_ok:
                failed_rules.append("Incomplete Upright Lockout")

        # ------------------------------------------------------------------
        # Rule 3: Overhead Throw Extension (Pose Proxy)
        # ------------------------------------------------------------------
        r3 = RULE_CATALOG["OVERHEAD_THROW_EXTENSION"]
        throw_ok = (
            (not np.isnan(max_wrist_above))
            and (max_wrist_above >= cfg.throw_min_wrist_above_nose_norm)
            and (not np.isnan(max_throw_elbow))
            and (max_throw_elbow >= cfg.throw_min_elbow_angle_deg)
        )
        rule_results.append(
            RuleCheckResult(
                rule_id=r3.rule_id,
                rule_name=r3.name,
                status="PASS" if throw_ok else "FAIL",
                measured=f"wrist-nose={max_wrist_above:+.2f} torso, elbow={max_throw_elbow:.0f}°",
                threshold=f"wrist-nose >= {cfg.throw_min_wrist_above_nose_norm:+.2f} & elbow >= {cfg.throw_min_elbow_angle_deg:.0f}°",
                detail="Full overhead throw extension." if throw_ok else "Short-armed throw: wrists did not fully extend overhead.",
            )
        )
        if not throw_ok:
            failed_rules.append("Incomplete Overhead Throw")

        # ------------------------------------------------------------------
        # Rule 3b: Two-Handed Throw (View-dependent)
        # ------------------------------------------------------------------
        r3b = RULE_CATALOG["TWO_HAND_THROW"]
        peak_m = metrics[rep.throw_peak_frame]
        if camera_view == "side" or not peak_m.both_wrists_visible or np.isnan(peak_m.wrist_asymmetry_norm):
            rule_results.append(
                RuleCheckResult(
                    rule_id=r3b.rule_id,
                    rule_name=r3b.name,
                    status="NOT_ASSESSABLE",
                    measured="far wrist occluded",
                    threshold=f"wrist delta <= {cfg.two_hand_max_wrist_height_diff_norm:.2f} torso",
                    detail="Not assessable from this view (side-on camera occludes far arm).",
                )
            )
            not_assessable.append(r3b.rule_id)
        else:
            sym_ok = peak_m.wrist_asymmetry_norm <= cfg.two_hand_max_wrist_height_diff_norm
            rule_results.append(
                RuleCheckResult(
                    rule_id=r3b.rule_id,
                    rule_name=r3b.name,
                    status="PASS" if sym_ok else "FAIL",
                    measured=f"wrist delta={peak_m.wrist_asymmetry_norm:.2f} torso",
                    threshold=f"<= {cfg.two_hand_max_wrist_height_diff_norm:.2f} torso",
                    detail="Both hands elevated symmetrically." if sym_ok else "Asymmetric / single-hand throw detected.",
                )
            )
            if not sym_ok:
                failed_rules.append("Asymmetric / One-Handed Throw")

        # ------------------------------------------------------------------
        # Rules 4 & 5: Explicitly Not Assessable from Pose-Only Single Camera
        # ------------------------------------------------------------------
        for na_id in ("TARGET_CONTACT", "NO_BOUNCE_CATCH"):
            spec = RULE_CATALOG[na_id]
            rule_results.append(
                RuleCheckResult(
                    rule_id=spec.rule_id,
                    rule_name=spec.name,
                    status="NOT_ASSESSABLE",
                    measured="N/A (pose-only)",
                    threshold="Requires ball/target sensing",
                    detail="Not assessable from this view (pose keypoints do not track ball contact); carried into Part 2.",
                )
            )
            not_assessable.append(na_id)

        # ------------------------------------------------------------------
        # Coaching Warning (Non-No-Rep): Excessive Forward Torso Collapse
        # ------------------------------------------------------------------
        if camera_view != "front_or_rear" and not np.isnan(max_torso_lean) and max_torso_lean > cfg.excessive_torso_lean_deg:
            warnings.append(
                f"Excessive forward torso lean ({max_torso_lean:.0f}° > {cfg.excessive_torso_lean_deg:.0f}°) — fatigue/chest-drop risk."
            )

        verdict = "NO-REP" if failed_rules else "PROPER"
        evaluations.append(
            RepEvaluation(
                rep=rep,
                verdict=verdict,
                failed_rules=failed_rules,
                not_assessable_rules=not_assessable,
                warnings=warnings,
                rule_results=rule_results,
                min_knee_angle_deg=min_knee,
                max_hip_below_knee_norm=max_hip_below_knee,
                max_lockout_knee_deg=max_lock_knee,
                max_lockout_hip_deg=max_lock_hip,
                max_wrist_above_nose_norm=max_wrist_above,
                max_throw_elbow_deg=max_throw_elbow,
                max_torso_lean_deg=max_torso_lean,
                mean_visibility=mean_vis,
            )
        )

    return evaluations
