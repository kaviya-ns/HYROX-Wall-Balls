"""
Annotated video renderer for HYROX Wall Balls form-check playback.

Overlays on every frame:
  - Full pose skeleton (color-coded by live verdict / tracking confidence)
  - Squat-depth reference line at knee height when in the squat phase
  - Top-left HUD: live rep counter (Proper / No-Rep / Unreliable), camera view badge, live knee angle
  - Bottom verdict banner: real-time per-rep verdict ("REP #4: PROPER" or "REP #4: NO-REP — Shallow Squat")
    held visibly as each rep completes.

Encodes output to browser-compatible H.264 MP4 using `imageio-ffmpeg` so Streamlit's
`st.video()` plays it reliably on Windows, macOS, and Linux.
"""

from pathlib import Path
from typing import List, Optional
import subprocess
import cv2
import numpy as np

from pipeline.geometry import LM
from pipeline.pose_tracker import TrackingResult
from pipeline.rule_engine import RepEvaluation

# Standard upper & lower body skeleton edges (MediaPipe 33-landmark indices)
SKELETON_EDGES = [
    (11, 12), (11, 23), (12, 24), (23, 24),  # Torso
    (11, 13), (13, 15),                      # Left arm
    (12, 14), (14, 16),                      # Right arm
    (23, 25), (25, 27), (27, 29), (27, 31),  # Left leg
    (24, 26), (26, 28), (28, 30), (28, 32),  # Right leg
]

COLOR_PROPER = (60, 200, 90)       # BGR green
COLOR_NOREP = (60, 70, 235)        # BGR red
COLOR_UNREL = (40, 185, 245)       # BGR amber
COLOR_NEUTRAL = (230, 195, 70)     # BGR cyan-gold
COLOR_WHITE = (255, 255, 255)
COLOR_BG = (22, 24, 30)


def _draw_rounded_panel(img, pt1, pt2, color, alpha=0.72):
    overlay = img.copy()
    cv2.rectangle(overlay, pt1, pt2, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1.0 - alpha, 0, img)


def render_annotated_video(
    tracking: TrackingResult,
    evaluations: List[RepEvaluation],
    camera_view: str,
    output_path: str,
) -> str:
    """Render skeleton + live rep counter + live verdict HUD to an H.264 MP4."""
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    raw_tmp = out_p.with_suffix(".raw.mp4")

    cap = cv2.VideoCapture(tracking.video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not reopen video: {tracking.video_path}")

    w, h, fps = tracking.width, tracking.height, tracking.fps
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_tmp), fourcc, fps, (w, h))

    # Scale typography proportionally to frame height
    font_scale = max(0.5, h / 720.0 * 0.72)
    thickness = max(1, int(round(font_scale * 2.2)))

    # Pre-index active rep and most recently completed rep per frame
    n_frames = tracking.frame_count
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame_idx >= n_frames:
            break

        lm = tracking.landmarks_per_frame[frame_idx]
        m = tracking.metrics[frame_idx]

        # Determine completed reps up to this frame (a rep is scored at its end_frame)
        completed = [e for e in evaluations if e.rep.end_frame <= frame_idx]
        proper_so_far = sum(1 for e in completed if e.verdict == "PROPER")
        norep_so_far = sum(1 for e in completed if e.verdict == "NO-REP")
        unrel_so_far = sum(1 for e in completed if e.verdict == "UNRELIABLE")

        # Active rep currently in progress
        active_rep: Optional[RepEvaluation] = None
        for e in evaluations:
            if e.rep.start_frame <= frame_idx <= e.rep.end_frame:
                active_rep = e
                break

        # Recently completed rep (show verdict banner for 1.6 s after end_frame)
        recent_rep: Optional[RepEvaluation] = None
        if completed:
            last_e = completed[-1]
            if (frame_idx - last_e.rep.end_frame) <= int(round(1.6 * fps)):
                recent_rep = last_e

        # Choose skeleton color
        if not m.detected or m.core_visibility < 0.55:
            skel_color = COLOR_UNREL
        elif recent_rep is not None:
            skel_color = (
                COLOR_PROPER
                if recent_rep.verdict == "PROPER"
                else (COLOR_NOREP if recent_rep.verdict == "NO-REP" else COLOR_UNREL)
            )
        else:
            skel_color = COLOR_NEUTRAL

        # 1. Draw pose skeleton & squat depth reference line
        if lm is not None:
            pts = {}
            for idx in range(len(lm)):
                if lm[idx, 3] >= 0.35:
                    pts[idx] = (int(lm[idx, 0] * w), int(lm[idx, 1] * h))

            for a, b in SKELETON_EDGES:
                if a in pts and b in pts:
                    cv2.line(frame, pts[a], pts[b], skel_color, max(2, thickness), cv2.LINE_AA)

            for idx, pt in pts.items():
                if idx in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28):
                    cv2.circle(frame, pt, max(3, thickness + 2), COLOR_WHITE, -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, max(2, thickness + 1), skel_color, -1, cv2.LINE_AA)

            # Draw knee-height depth line during squat phase (when knee_angle < 135 deg)
            if (
                camera_view != "front_or_rear"
                and m.detected
                and not np.isnan(m.knee_angle_deg)
                and m.knee_angle_deg < 135.0
            ):
                side = m.primary_side
                knee_idx = LM[f"{side}_knee"]
                hip_idx = LM[f"{side}_hip"]
                if knee_idx in pts and hip_idx in pts:
                    kx, ky = pts[knee_idx]
                    hx, hy = pts[hip_idx]
                    line_color = COLOR_PROPER if hy >= ky else COLOR_NOREP
                    cv2.line(frame, (max(0, kx - 70), ky), (min(w - 1, kx + 70), ky), line_color, 2, cv2.LINE_AA)
                    cv2.circle(frame, (hx, hy), 7, line_color, -1, cv2.LINE_AA)

        # 2. Top-left HUD panel: live rep counter & telemetry
        hud_w = int(min(w - 20, max(260, w * 0.34)))
        hud_h = int(max(105, h * 0.17))
        _draw_rounded_panel(frame, (12, 12), (12 + hud_w, 12 + hud_h), COLOR_BG, alpha=0.78)

        y_cursor = 12 + int(hud_h * 0.27)
        cv2.putText(
            frame,
            f"REPS: {len(completed)}  (OK: {proper_so_far} | NO-REP: {norep_so_far})",
            (22, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.78,
            COLOR_WHITE,
            thickness,
            cv2.LINE_AA,
        )
        y_cursor += int(hud_h * 0.28)
        knee_txt = f"{m.knee_angle_deg:.0f} deg" if not np.isnan(m.knee_angle_deg) else "--"
        vis_txt = f"{m.core_visibility:.2f}" if m.detected else "0.00"
        cv2.putText(
            frame,
            f"Knee: {knee_txt} | Vis: {vis_txt} | View: {camera_view}",
            (22, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.62,
            (200, 210, 225),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )
        y_cursor += int(hud_h * 0.28)
        phase_txt = (
            f"In Rep #{active_rep.rep.rep_index}..."
            if active_rep is not None
            else (f"Unreliable: {unrel_so_far}" if unrel_so_far else "Target contact: N/A (pose-only)")
        )
        cv2.putText(
            frame,
            phase_txt,
            (22, y_cursor),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 0.58,
            COLOR_UNREL if unrel_so_far else (160, 175, 195),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

        # 3. Bottom Verdict Banner when a rep finishes
        if recent_rep is not None:
            banner_h = int(max(54, h * 0.10))
            _draw_rounded_panel(frame, (12, h - banner_h - 12), (w - 12, h - 12), COLOR_BG, alpha=0.84)
            if recent_rep.verdict == "PROPER":
                b_col = COLOR_PROPER
                msg = f"REP #{recent_rep.rep.rep_index}: PROPER  (knee {recent_rep.min_knee_angle_deg:.0f} deg, {recent_rep.rep.duration_sec:.2f}s)"
            elif recent_rep.verdict == "NO-REP":
                b_col = COLOR_NOREP
                fault_str = " + ".join(recent_rep.failed_rules)
                msg = f"REP #{recent_rep.rep.rep_index}: NO-REP — {fault_str}"
            else:
                b_col = COLOR_UNREL
                msg = f"REP #{recent_rep.rep.rep_index}: UNRELIABLE TRACKING (verdict withheld)"

            # Left accent bar
            cv2.rectangle(frame, (12, h - banner_h - 12), (22, h - 12), b_col, -1)
            cv2.putText(
                frame,
                msg,
                (34, h - 12 - int(banner_h * 0.34)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.72,
                b_col,
                thickness,
                cv2.LINE_AA,
            )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    # Re-encode to H.264 (yuv420p) via imageio-ffmpeg for universal HTML5 / Streamlit playback
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(raw_tmp),
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-movflags",
            "+faststart",
            str(out_p),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        raw_tmp.unlink(missing_ok=True)
    except Exception:
        # Fallback: keep OpenCV mp4v file if ffmpeg re-encode fails
        if raw_tmp.exists():
            raw_tmp.replace(out_p)

    return str(out_p)
