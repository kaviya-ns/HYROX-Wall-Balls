"""
MediaPipe Pose tracking wrapper for frame-by-frame body keypoint extraction.

Supports both:
  1. Legacy `mediapipe.solutions.pose.Pose` (MediaPipe <= 0.10.21)
  2. Modern `mediapipe.tasks.vision.PoseLandmarker` (MediaPipe >= 0.10.30),
     automatically caching the official `pose_landmarker_full.task` model in `models/`.

Returns standardized (33, 4) float32 landmark arrays [x, y, z, visibility] per frame,
plus video metadata (fps, width, height, frame_count).
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import urllib.request
import cv2
import numpy as np

from pipeline.geometry import FrameMetrics, compute_frame_metrics

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


@dataclass
class TrackingResult:
    video_path: str
    fps: float
    width: int
    height: int
    frame_count: int
    landmarks_per_frame: List[Optional[np.ndarray]]  # each (33, 4) or None
    metrics: List[FrameMetrics]


def _ensure_pose_task_model(models_dir: Path) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "pose_landmarker_full.task"
    if not model_path.exists() or model_path.stat().st_size < 100_000:
        import ssl
        try:
            urllib.request.urlretrieve(MODEL_URL, str(model_path))
        except Exception:
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(MODEL_URL, context=ctx) as resp:
                model_path.write_bytes(resp.read())
    return model_path


def track_video(
    video_path: str,
    model_complexity: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    progress_callback=None,
) -> TrackingResult:
    """Run MediaPipe Pose on every frame of `video_path`."""
    import mediapipe as mp

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    aspect_ratio = (width / height) if height > 0 else (16.0 / 9.0)

    landmarks_list: List[Optional[np.ndarray]] = []
    metrics_list: List[FrameMetrics] = []

    use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")

    if use_solutions:
        pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        try:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = pose.process(rgb)
                lm_arr: Optional[np.ndarray] = None
                if res.pose_landmarks is not None:
                    lm_arr = np.array(
                        [[lm.x, lm.y, lm.z, lm.visibility] for lm in res.pose_landmarks.landmark],
                        dtype=np.float32,
                    )
                t_sec = frame_idx / fps
                landmarks_list.append(lm_arr)
                metrics_list.append(compute_frame_metrics(lm_arr, frame_idx, t_sec, aspect_ratio))
                frame_idx += 1
                if progress_callback and total_frames > 0 and (frame_idx % 10 == 0 or frame_idx == total_frames):
                    progress_callback(min(1.0, frame_idx / total_frames))
        finally:
            pose.close()
            cap.release()
    else:
        # MediaPipe Tasks API (0.10.30+)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        models_dir = Path(__file__).resolve().parent.parent / "models"
        model_path = _ensure_pose_task_model(models_dir)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        with mp_vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(round((frame_idx / fps) * 1000.0))
                res = landmarker.detect_for_video(mp_img, ts_ms)
                lm_arr = None
                if res.pose_landmarks and len(res.pose_landmarks) > 0:
                    lm_arr = np.array(
                        [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in res.pose_landmarks[0]],
                        dtype=np.float32,
                    )
                t_sec = frame_idx / fps
                landmarks_list.append(lm_arr)
                metrics_list.append(compute_frame_metrics(lm_arr, frame_idx, t_sec, aspect_ratio))
                frame_idx += 1
                if progress_callback and total_frames > 0 and (frame_idx % 10 == 0 or frame_idx == total_frames):
                    progress_callback(min(1.0, frame_idx / total_frames))
        cap.release()

    return TrackingResult(
        video_path=video_path,
        fps=fps,
        width=width,
        height=height,
        frame_count=len(landmarks_list),
        landmarks_per_frame=landmarks_list,
        metrics=metrics_list,
    )
