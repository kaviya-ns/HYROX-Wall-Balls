"""
Repetition segmentation for HYROX Wall Balls from smoothed pose keypoint signals.

How segmentation works:
  1. Interpolate brief tracking dropouts and smooth the knee-angle and hip-height
     trajectories using a Savitzky-Golay filter (fallback to rolling median/mean).
  2. Detect squat troughs (local minima in knee angle) that drop below
     `cfg.squat_entry_knee_deg` with sufficient prominence and minimum spacing.
  3. For each squat trough, find the preceding standing peak (rep start) and
     following standing / throw-release peak (rep end).
  4. Filter out non-rep standing fidgets using `cfg.min_rep_hip_drop_norm` and
     plausible rep duration bounds (`min_rep_duration_sec` .. `max_rep_duration_sec`).
"""

from dataclasses import dataclass
from typing import List
import numpy as np
from scipy.signal import find_peaks, savgol_filter

from config.wall_balls_rules import WallBallConfig
from pipeline.geometry import FrameMetrics


@dataclass
class RepSegment:
    """Frame boundaries and key phase indices for one detected Wall Ball repetition."""

    rep_index: int  # 1-based index
    start_frame: int
    squat_bottom_frame: int
    throw_peak_frame: int
    end_frame: int

    start_sec: float
    squat_bottom_sec: float
    throw_peak_sec: float
    end_sec: float
    duration_sec: float


def _interpolate_and_smooth(series: np.ndarray, window_frames: int) -> np.ndarray:
    """Linearly fill NaNs and apply Savitzky-Golay smoothing."""
    s = series.astype(np.float64).copy()
    n = len(s)
    if n == 0:
        return s
    valid = ~np.isnan(s)
    if not np.any(valid):
        return np.zeros_like(s)
    idx = np.arange(n)
    s[~valid] = np.interp(idx[~valid], idx[valid], s[valid])

    win = max(5, window_frames | 1)  # odd >= 5
    if win >= n:
        win = n if n % 2 == 1 else max(3, n - 1)
    if win >= 5:
        try:
            s = savgol_filter(s, window_length=win, polyorder=2)
        except Exception:
            pass
    return s


def segment_reps(
    metrics: List[FrameMetrics],
    fps: float,
    cfg: WallBallConfig,
) -> tuple[List[RepSegment], dict]:
    """
    Segment a Wall Balls clip into individual repetitions.
    Returns (reps, debug_signals) where debug_signals contains smoothed arrays
    for plotting in the Streamlit app.
    """
    n = len(metrics)
    if n < 10 or fps <= 0:
        return [], {}

    raw_knee = np.array([m.knee_angle_deg for m in metrics], dtype=np.float64)
    raw_hip_h = np.array([m.hip_height_norm for m in metrics], dtype=np.float64)
    raw_wrist = np.array([m.wrist_above_nose_norm for m in metrics], dtype=np.float64)
    times = np.array([m.timestamp_sec for m in metrics], dtype=np.float64)

    win_frames = max(5, int(round(cfg.smoothing_window_sec * fps)))
    smooth_knee = _interpolate_and_smooth(raw_knee, win_frames)
    smooth_hip_h = _interpolate_and_smooth(raw_hip_h, win_frames)
    smooth_wrist = _interpolate_and_smooth(raw_wrist, win_frames)

    # Squat troughs = local peaks of (-smooth_knee)
    min_distance_frames = max(5, int(round(cfg.min_rep_duration_sec * fps)))
    troughs, _ = find_peaks(
        -smooth_knee,
        distance=min_distance_frames,
        prominence=12.0,  # At least 12 deg knee bend prominence
    )

    # Standing peaks = local maxima of smooth_knee
    stand_peaks, _ = find_peaks(
        smooth_knee,
        distance=max(3, int(round(0.4 * fps))),
        prominence=8.0,
    )

    # Keep only troughs where the athlete actually entered a squat-like bend
    candidate_troughs = [int(t) for t in troughs if smooth_knee[t] <= cfg.squat_entry_knee_deg]

    reps: List[RepSegment] = []
    rep_counter = 0

    for i, trough in enumerate(candidate_troughs):
        # Rep start: nearest standing peak before trough (bounded by previous trough)
        prev_bound = candidate_troughs[i - 1] if i > 0 else 0
        prior_peaks = [int(p) for p in stand_peaks if prev_bound < p < trough]
        if prior_peaks:
            start_f = prior_peaks[-1]
        else:
            # Fallback: max knee angle between prev_bound and trough
            start_f = prev_bound + int(np.argmax(smooth_knee[prev_bound : trough + 1]))

        # Rep end: nearest standing peak after trough (bounded by next trough)
        next_bound = candidate_troughs[i + 1] if i + 1 < len(candidate_troughs) else n - 1
        post_peaks = [int(p) for p in stand_peaks if trough < p < next_bound]
        if post_peaks:
            end_f = post_peaks[0]
        else:
            end_f = trough + int(np.argmax(smooth_knee[trough : next_bound + 1]))

        # Validate hip drop and duration to filter out fidgets or truncated partial reps
        stand_hip_h = max(smooth_hip_h[start_f], smooth_hip_h[end_f])
        hip_drop = stand_hip_h - smooth_hip_h[trough]
        duration = float(times[end_f] - times[start_f])

        if hip_drop < cfg.min_rep_hip_drop_norm:
            continue
        if duration < cfg.min_rep_duration_sec or duration > cfg.max_rep_duration_sec:
            continue

        # Throw peak: frame of highest wrist elevation between squat bottom and a slight
        # margin past end_f (ball release often peaks right around or just after stand-up)
        throw_search_end = min(next_bound, end_f + int(round(0.35 * fps)))
        throw_slice = smooth_wrist[trough : throw_search_end + 1]
        if len(throw_slice) > 0:
            throw_f = trough + int(np.argmax(throw_slice))
        else:
            throw_f = end_f

        rep_counter += 1
        reps.append(
            RepSegment(
                rep_index=rep_counter,
                start_frame=start_f,
                squat_bottom_frame=trough,
                throw_peak_frame=throw_f,
                end_frame=end_f,
                start_sec=float(times[start_f]),
                squat_bottom_sec=float(times[trough]),
                throw_peak_sec=float(times[throw_f]),
                end_sec=float(times[end_f]),
                duration_sec=duration,
            )
        )

    debug_signals = {
        "times": times,
        "raw_knee_deg": raw_knee,
        "smooth_knee_deg": smooth_knee,
        "smooth_hip_height": smooth_hip_h,
        "smooth_wrist_above_nose": smooth_wrist,
    }
    return reps, debug_signals
