"""
Centralized, readable, and tunable rule configuration for HYROX Wall Balls (Station 8).

All thresholds, official HYROX rulebook citations, biomechanical rationales, and
camera-view assessability metadata live in this single module so nothing is scattered
across the pipeline.

Official Reference:
  HYROX Official Rulebook (2025/2026 Season) — Station 8: Wall Balls
  - Singles / Pro: 100 reps
  - Open Women: 4 kg ball, 2.70 m target | Pro Women: 6 kg ball, 2.70 m target
  - Open Men:   6 kg ball, 3.00 m target | Pro Men:   9 kg ball, 3.00 m target
  - No warnings are issued on Wall Balls; every fault is an immediate "No-Rep".
"""

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class WallBallRuleSpec:
    """Metadata describing a single HYROX movement-standard rule."""

    rule_id: str
    name: str
    hyrox_source: str
    assessable_from_pose: bool
    assessable_views: List[str]  # e.g. ["side", "three_quarter", "front"]
    rationale: str
    coaching_cue: str


@dataclass
class WallBallConfig:
    """
    Single source of truth for all segmentation, tracking-quality, and form-check
    thresholds. Every value can be tuned here or overridden live in the Streamlit sidebar.
    """

    # ------------------------------------------------------------------
    # 1. Tracking Quality & View-Angle Guards
    # ------------------------------------------------------------------
    # Minimum mean MediaPipe visibility for primary-side (hip, knee, ankle, shoulder)
    # during a rep's critical frames. Below this, the rep is flagged UNRELIABLE rather
    # than guessing a Proper / No-Rep verdict.
    min_landmark_visibility: float = 0.55

    # Ratio of horizontal shoulder span to torso length used to classify camera view:
    #   < side_view_max_ratio          -> "side"
    #   side_view_max_ratio..front_min -> "three_quarter"
    #   >= front_view_min_ratio        -> "front_or_rear"
    side_view_max_ratio: float = 0.35
    front_view_min_ratio: float = 0.54

    # ------------------------------------------------------------------
    # 2. Signal Smoothing & Rep Segmentation
    # ------------------------------------------------------------------
    # Savitzky-Golay / moving-average smoothing window in seconds (adaptive to FPS)
    smoothing_window_sec: float = 0.18

    # A rep is initiated when the athlete's knee angle drops below squat_entry_knee_deg
    # (descending into the squat) and completes when they rise back above
    # standing_knee_deg (or reach the next local standing peak).
    squat_entry_knee_deg: float = 138.0
    standing_knee_deg: float = 152.0

    # Minimum vertical hip drop (as fraction of femur length) to filter out tiny
    # standing fidgets / weight shifts from real rep attempts.
    min_rep_hip_drop_norm: float = 0.28

    # Minimum and maximum plausible duration (seconds) for one Wall Ball repetition.
    # Typical HYROX tempo is 2.0 - 4.0 s/rep; allow 0.8 - 10.0 s to include fast/fatigued reps.
    min_rep_duration_sec: float = 0.8
    max_rep_duration_sec: float = 10.0

    # ------------------------------------------------------------------
    # 3. Rule 1: Squat Depth (Breaking Parallel)
    # ------------------------------------------------------------------
    # HYROX Rulebook: "At the bottom of the squat, the hip crease must descend clearly
    # below the top of the knees."
    #
    # In normalized image-Y coordinates (Y increases downward):
    #   hip_below_knee_norm = (hip_y - knee_y) / femur_length
    #   - Positive value: hip joint center is strictly below knee joint center.
    #   - Threshold +0.02 femur lengths enforces HYROX's "clearly below knees" standard
    #     so parallel/borderline squats (<= 0.01) are flagged as Shallow Squat NO-REPs.
    squat_depth_hip_below_knee_min: float = 0.02
    # Secondary check: internal knee angle (hip-knee-ankle) at bottom of squat.
    # Parallel squat is typically ~85-95 deg depending on tibia length; > 102 deg is
    # reliably shallow in side / 3/4 views.
    squat_depth_max_knee_angle_deg: float = 98.0

    # ------------------------------------------------------------------
    # 4. Rule 2: Full Upright Lockout / Extension
    # ------------------------------------------------------------------
    # HYROX Rulebook: Athlete must start from and extend through a fully upright
    # standing position (hips and knees extended) — no scooping off the floor or
    # half-standing "bouncy" reps.
    lockout_min_knee_angle_deg: float = 155.0
    lockout_min_hip_angle_deg: float = 152.0

    # ------------------------------------------------------------------
    # 5. Rule 3: Overhead Throw Extension (Body-Keypoint Proxy)
    # ------------------------------------------------------------------
    # HYROX Rulebook: Athlete must throw the ball upward with both hands toward the
    # target (2.70 m W / 3.00 m M). From pose keypoints alone we cannot verify ball-to-
    # target contact (see Rule 4), but we CAN verify full overhead arm extension during
    # the throw phase:
    #   wrist_above_nose_norm = (nose_y - min_wrist_y) / torso_length
    #   Positive means wrists rise above the nose/eye line.
    throw_min_wrist_above_nose_norm: float = 0.08
    # Minimum elbow extension angle during throw release (deg).
    throw_min_elbow_angle_deg: float = 130.0

    # ------------------------------------------------------------------
    # 6. Rule 3b: Two-Handed Throw Symmetry (Front / 3/4 Views Only)
    # ------------------------------------------------------------------
    # HYROX Rulebook: Ball must be thrown with both hands.
    # Assessable only when both wrists have sufficient visibility (typically front or
    # 3/4 views; occluded far arm in pure side view -> "not assessable from this view").
    two_hand_max_wrist_height_diff_norm: float = 0.35

    # ------------------------------------------------------------------
    # 7. Coaching / Biomechanics Warning (Non-No-Rep Quality Indicator)
    # ------------------------------------------------------------------
    # Excessive forward torso collapse at the bottom of the squat (degrees from vertical).
    # Not an automatic HYROX no-rep by itself, but a major coaching indicator of fatigue
    # and incoming target misses / lower-back overload.
    excessive_torso_lean_deg: float = 50.0


# Canonical catalog of rules with HYROX rulebook provenance & assessability
RULE_CATALOG: Dict[str, WallBallRuleSpec] = {
    "SQUAT_DEPTH": WallBallRuleSpec(
        rule_id="SQUAT_DEPTH",
        name="Squat Depth (Hips Below Knees)",
        hyrox_source="HYROX Official Rulebook (2025/26), Station 8: Hip crease must clearly descend below the top of the knees.",
        assessable_from_pose=True,
        assessable_views=["side", "three_quarter"],
        rationale=(
            "Uses vertical hip-to-knee delta normalized by femur length (>= +0.02 femur lengths so hips "
            "descend clearly below knee center) plus internal knee angle (<= 98 deg). "
            "Marked 'not assessable from this view' in front/rear views due to sagittal foreshortening."
        ),
        coaching_cue="Drop your hips clearly below knee level on every rep; avoid cutting depth as legs fatigue.",
    ),
    "UPRIGHT_LOCKOUT": WallBallRuleSpec(
        rule_id="UPRIGHT_LOCKOUT",
        name="Full Upright Extension / Lockout",
        hyrox_source="HYROX Official Rulebook (2025/26), Station 8: Rep must start from and pass through full hip & knee extension.",
        assessable_from_pose=True,
        assessable_views=["side", "three_quarter"],
        rationale=(
            "Checks maximum knee (>=155 deg) and hip (>=152 deg) angles during the standing/drive phase of the rep. "
            "Catches athletes who stay hunched or short-stroke the stand-up before throwing."
        ),
        coaching_cue="Drive all the way tall through hips and knees before releasing the ball.",
    ),
    "OVERHEAD_THROW_EXTENSION": WallBallRuleSpec(
        rule_id="OVERHEAD_THROW_EXTENSION",
        name="Overhead Throw Drive (Arm Extension)",
        hyrox_source="HYROX Official Rulebook (2025/26), Station 8: Throw ball upward to target with full extension.",
        assessable_from_pose=True,
        assessable_views=["side", "three_quarter", "front"],
        rationale=(
            "Pose-keypoint proxy for an active upward throw: wrists must rise above nose/eye level "
            "(>= 0.08 torso lengths above nose) with elbow extension >= 130 deg during the throw window."
        ),
        coaching_cue="Finish the throw by pushing your hands fully overhead rather than short-arming the ball.",
    ),
    "TWO_HAND_THROW": WallBallRuleSpec(
        rule_id="TWO_HAND_THROW",
        name="Two-Handed Throw",
        hyrox_source="HYROX Official Rulebook (2025/26), Station 8: Ball must be held and thrown with both hands.",
        assessable_from_pose=True,
        assessable_views=["three_quarter", "front"],
        rationale=(
            "Compares left and right wrist elevation at peak throw when both wrists are clearly visible. "
            "In pure side-on views where the far arm is occluded, this rule is explicitly marked "
            "'not assessable from this view'."
        ),
        coaching_cue="Keep both hands evenly behind/under the ball through the release.",
    ),
    "TARGET_CONTACT": WallBallRuleSpec(
        rule_id="TARGET_CONTACT",
        name="Target Contact & Height (2.70 m W / 3.00 m M)",
        hyrox_source="HYROX Official Rulebook (2025/26), Station 8: Center of ball must cleanly strike the division target.",
        assessable_from_pose=False,
        assessable_views=[],
        rationale=(
            "NOT ASSESSABLE FROM POSE-ONLY SINGLE CAMERA: Body keypoints do not track the ball's apex "
            "or physical contact with the 2.70 m / 3.00 m rig target (which is frequently out of frame or "
            "lacks depth calibration). Carried directly into Part 2 (ball/target IMU fusion)."
        ),
        coaching_cue="Track the center of the target visually; add a target/ball sensor for automated hit verification.",
    ),
    "NO_BOUNCE_CATCH": WallBallRuleSpec(
        rule_id="NO_BOUNCE_CATCH",
        name="No Floor-Bounce Catch into Squat",
        hyrox_source="HYROX Official Rulebook (2025/26), Station 8: If dropped, athlete must stand upright before starting next rep.",
        assessable_from_pose=False,
        assessable_views=[],
        rationale=(
            "NOT ASSESSABLE FROM POSE-ONLY SINGLE CAMERA: Pose keypoints cannot detect whether the ball "
            "touched the floor before being caught. Carried into Part 2 (ball IMU impact detection)."
        ),
        coaching_cue="If the ball drops, reset to a full stand before starting the next squat.",
    ),
}
