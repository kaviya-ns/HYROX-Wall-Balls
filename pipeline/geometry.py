"""
Biomechanical geometry, angle computation, camera-view classification,
and tracking-confidence utilities for MediaPipe Pose landmarks.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

# MediaPipe Pose 33-landmark indices (consistent across legacy solutions & Tasks API)
LM = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}


@dataclass
class FrameMetrics:
    """Per-frame biomechanical signals extracted from 2D normalized pose landmarks."""

    frame_idx: int
    timestamp_sec: float
    detected: bool
    primary_side: str  # "left", "right", or "none"
    core_visibility: float  # Mean visibility of shoulder, hip, knee, ankle on primary side
    both_wrists_visible: bool

    # Joint angles (degrees) on primary side
    knee_angle_deg: float = np.nan
    hip_angle_deg: float = np.nan
    elbow_angle_deg: float = np.nan
    torso_lean_deg: float = np.nan  # Angle of shoulder-hip vector from vertical (0 = upright)

    # Normalized positional metrics (image Y increases downward)
    # Positive hip_below_knee_norm => hip joint center is BELOW knee joint center
    hip_below_knee_norm: float = np.nan
    # Vertical hip height relative to ankle (in femur lengths); drops during squat
    hip_height_norm: float = np.nan
    # Positive wrist_above_nose_norm => highest visible wrist is ABOVE nose
    wrist_above_nose_norm: float = np.nan
    # Absolute height difference between left & right wrists (in torso lengths)
    wrist_asymmetry_norm: float = np.nan

    # View classification helper: shoulder_width / torso_length
    shoulder_to_torso_ratio: float = np.nan


def _angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC in degrees for 2D points a, b, c."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return np.nan
    cos_val = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def _torso_lean_from_vertical(shoulder: np.ndarray, hip: np.ndarray) -> float:
    """Angle (deg) of the torso (hip -> shoulder) relative to straight up (0, -1)."""
    vec = shoulder - hip
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return np.nan
    # Upward vertical vector in image coordinates is (0, -1)
    cos_val = np.clip(np.dot(vec, np.array([0.0, -1.0])) / norm, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def compute_frame_metrics(
    landmarks: Optional[np.ndarray],
    frame_idx: int,
    timestamp_sec: float,
    aspect_ratio: float = 16.0 / 9.0,
) -> FrameMetrics:
    """
    Compute biomechanical metrics from a (33, 4) landmark array [x, y, z, visibility].

    Note: MediaPipe x and y are normalized to [0, 1] by image width and height
    respectively. We scale x by `aspect_ratio` (width / height) before computing
    Euclidean distances and angles so non-square frames do not distort angles!
    """
    if landmarks is None or landmarks.shape[0] < 29:
        return FrameMetrics(
            frame_idx=frame_idx,
            timestamp_sec=timestamp_sec,
            detected=False,
            primary_side="none",
            core_visibility=0.0,
            both_wrists_visible=False,
        )

    def pt(name: str) -> np.ndarray:
        idx = LM[name]
        return np.array([landmarks[idx, 0] * aspect_ratio, landmarks[idx, 1]], dtype=np.float64)

    def vis(name: str) -> float:
        idx = LM[name]
        x, y, v = float(landmarks[idx, 0]), float(landmarks[idx, 1]), float(landmarks[idx, 3])
        # Guard against MediaPipe hallucinating landmarks cropped outside the frame
        if x < 0.01 or x > 0.99 or y < 0.01 or y > 0.985:
            return 0.0
        return v

    left_core_vis = float(np.mean([vis("left_shoulder"), vis("left_hip"), vis("left_knee"), vis("left_ankle")]))
    right_core_vis = float(np.mean([vis("right_shoulder"), vis("right_hip"), vis("right_knee"), vis("right_ankle")]))

    if left_core_vis >= right_core_vis:
        side = "left"
        core_vis = left_core_vis
    else:
        side = "right"
        core_vis = right_core_vis

    sh = pt(f"{side}_shoulder")
    el = pt(f"{side}_elbow")
    wr = pt(f"{side}_wrist")
    hip = pt(f"{side}_hip")
    knee = pt(f"{side}_knee")
    ankle = pt(f"{side}_ankle")
    nose = pt("nose")

    femur_len = float(np.linalg.norm(hip - knee))
    torso_len = float(np.linalg.norm(sh - hip))

    knee_angle = _angle_deg(hip, knee, ankle)
    hip_angle = _angle_deg(sh, hip, knee)
    elbow_angle = _angle_deg(sh, el, wr)
    torso_lean = _torso_lean_from_vertical(sh, hip)

    # Image Y increases downward: hip_y > knee_y => hip is below knee
    hip_below_knee_norm = (hip[1] - knee[1]) / femur_len if femur_len > 1e-4 else np.nan
    hip_height_norm = (ankle[1] - hip[1]) / femur_len if femur_len > 1e-4 else np.nan

    # Highest visible wrist relative to nose
    l_wr_vis = vis("left_wrist")
    r_wr_vis = vis("right_wrist")
    both_wrists_vis = (l_wr_vis >= 0.5) and (r_wr_vis >= 0.5)

    l_wr = pt("left_wrist")
    r_wr = pt("right_wrist")
    if both_wrists_vis:
        top_wrist_y = min(l_wr[1], r_wr[1])
        wrist_asym = abs(l_wr[1] - r_wr[1]) / torso_len if torso_len > 1e-4 else np.nan
    else:
        top_wrist_y = wr[1]
        wrist_asym = np.nan

    wrist_above_nose_norm = (nose[1] - top_wrist_y) / torso_len if torso_len > 1e-4 else np.nan

    # View angle indicator: horizontal shoulder span / torso length
    l_sh = pt("left_shoulder")
    r_sh = pt("right_shoulder")
    shoulder_span = abs(l_sh[0] - r_sh[0])
    shoulder_to_torso = shoulder_span / torso_len if torso_len > 1e-4 else np.nan

    return FrameMetrics(
        frame_idx=frame_idx,
        timestamp_sec=timestamp_sec,
        detected=True,
        primary_side=side,
        core_visibility=core_vis,
        both_wrists_visible=both_wrists_vis,
        knee_angle_deg=knee_angle,
        hip_angle_deg=hip_angle,
        elbow_angle_deg=elbow_angle,
        torso_lean_deg=torso_lean,
        hip_below_knee_norm=hip_below_knee_norm,
        hip_height_norm=hip_height_norm,
        wrist_above_nose_norm=wrist_above_nose_norm,
        wrist_asymmetry_norm=wrist_asym,
        shoulder_to_torso_ratio=shoulder_to_torso,
    )


def classify_camera_view(
    metrics_list: list,
    side_max: float = 0.35,
    front_min: float = 0.62,
) -> Tuple[str, float]:
    """
    Classify the predominant camera angle across the clip from shoulder-width / torso-height ratio.
    Returns (view_label, median_ratio) where view_label in {"side", "three_quarter", "front", "unknown"}.
    """
    ratios = [
        m.shoulder_to_torso_ratio
        for m in metrics_list
        if m.detected and m.core_visibility >= 0.5 and not np.isnan(m.shoulder_to_torso_ratio)
    ]
    if not ratios:
        return "unknown", float("nan")

    med = float(np.median(ratios))
    if med < side_max:
        return "side", med
    if med >= front_min:
        return "front_or_rear", med
    return "three_quarter", med
