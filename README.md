# HYROX Wall Balls — Rule-Based Form-Check Prototype

A transparent, rule-based computer-vision form-checking prototype for **HYROX Station 8 (Wall Balls)**, paired with a multi-sensor **IMU + EMG fusion research note** ([Part2_IMU_EMG_Research_Note.pdf](https://github.com/kaviya-ns/HYROX-Wall-Balls/blob/main/Part%202/Part2_IMU_EMG_Research_Note.pdf)).

Built with **Python, MediaPipe Pose, OpenCV, SciPy, Plotly, and Streamlit**. No ML form classifier is used — every verdict is driven by explicit, tunable biomechanical thresholds grounded in the official HYROX rulebook, and the system explicitly flags unreliable tracking or unassessable camera views instead of guessing.

---

## Quick Start

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Launch the Interactive Visual App
```powershell
streamlit run app.py
```
- Select any of the 4 pre-trimmed clips in `clips/` (or upload your own `.mp4`/`.mov` Wall Balls video).
- Tune rule thresholds live in the sidebar (maps directly to `config/wall_balls_rules.py`).
- Inspect the annotated skeleton playback, live rep counter, real-time per-rep verdict banners, rule-by-rule breakdown, knee-angle trajectory, rep tempo drift, and coaching takeaways.

### 3. Run Batch Evaluation (CLI)
```powershell
python scripts/run_batch.py
```
Processes all clips in `clips/`, renders H.264 annotated videos into `outputs/`, and writes `outputs/batch_summary.json`.

---

## Project Structure

```text
├── app.py                              # Interactive Streamlit visual app
├── config/
│   └── wall_balls_rules.py             # SINGLE centralized rules & thresholds config
├── pipeline/
│   ├── pose_tracker.py                 # MediaPipe Pose wrapper (Tasks API + legacy solutions fallback)
│   ├── geometry.py                     # Aspect-ratio-corrected joint angles, view classifier, out-of-frame guard
│   ├── rep_segmenter.py                # Savitzky-Golay smoothing & peak/trough rep segmentation
│   ├── rule_engine.py                  # Rule evaluation, UNRELIABLE & NOT_ASSESSABLE handling
│   ├── session_analyzer.py             # Session KPIs, tempo drift, plain-language coaching takeaways
│   └── video_renderer.py               # H.264 skeleton overlay + live HUD & verdict banner renderer
├── clips/
│   ├── sources.json                    # Exact YouTube URLs, timestamps, and descriptions
│   └── clip1..clip4_*.mp4              # 4 trimmed Wall Balls clips (clean, shallow no-reps, rear view, cropped)
├── docs/
│   ├── Part2_IMU_EMG_Research_Note.pdf # Part 2 deliverable (2-page PDF with fusion diagram)
│   ├── Part2_IMU_EMG_Research_Note.md  # Markdown source for Part 2
│   └── fusion_architecture.png         # Multi-stream CV + IMU + EMG fusion diagram
└── scripts/
    ├── source_clips.py                 # Reproducible ffmpeg clip trimmer
    ├── run_batch.py                    # CLI batch evaluator
    └── generate_part2_pdf.py           # Reproducible Part 2 PDF generator
```

---

## Official HYROX Wall Balls Rules & Thresholds (`config/wall_balls_rules.py`)

Grounded in the **HYROX Official Rulebook (2025/2026 Season), Station 8 — Wall Balls** (100 reps; 2.70 m Women / 3.00 m Men target; *no warnings — every fault is an immediate No-Rep*):

| Rule ID | Official HYROX Standard | Pose-Only Assessable? | Valid Views | Threshold (`config/wall_balls_rules.py`) |
|---|---|---|---|---|
| `SQUAT_DEPTH` | Hip crease must clearly descend below the top of the knees | **Yes** | `side`, `three_quarter` | `hip_below_knee_norm >= +0.02` femur lengths **AND** `min_knee_angle <= 98°` |
| `UPRIGHT_LOCKOUT` | Must start from & pass through full upright extension (hips & knees extended) | **Yes** | `side`, `three_quarter` | `max_lockout_knee >= 155°` **AND** `max_lockout_hip >= 152°` |
| `OVERHEAD_THROW_EXTENSION` | Active upward throw toward target (body-keypoint proxy) | **Yes** | `side`, `three_quarter`, `front_or_rear` | `wrist_above_nose_norm >= +0.08` torso lengths **AND** `elbow_angle >= 130°` |
| `TWO_HAND_THROW` | Ball must be held and thrown with both hands | **Conditional** | `three_quarter`, `front_or_rear` | `abs(left_wrist_y - right_wrist_y) / torso_len <= 0.35` *(marked `NOT_ASSESSABLE` in pure side view where far arm is occluded)* |
| `TARGET_CONTACT` | Center of ball must strike 2.70 m (W) or 3.00 m (M) physical target | **No → Part 2** | None (pose-only) | Explicitly reported as **`NOT ASSESSABLE FROM THIS VIEW`** (skeleton does not track ball impact) |
| `NO_BOUNCE_CATCH` | Cannot catch a floor-bounced ball directly into a squat | **No → Part 2** | None (pose-only) | Explicitly reported as **`NOT ASSESSABLE FROM THIS VIEW`** (skeleton does not detect ball-floor impact) |
| `TRACKING_QUALITY` | Reliability guard against occlusion / out-of-frame cropping | **Guard** | All | `core_visibility >= 0.55` on primary side & landmarks inside `[0.01, 0.99] × [0.01, 0.985]`; otherwise rep verdict is **`UNRELIABLE`** (withheld) |

---

## Curated Test Clips (`clips/sources.json`)

| Clip | Source | Purpose | Batch Result |
|---|---|---|---|
| `clip1_side_clean_reps.mp4` | YouTube (`DwSvaybkLQE`, 0:18–0:42) | Pure 90° side-on view, clean unbroken reps | `side` · 13 reps: **13 Proper, 0 No-Rep** (1.77 s/rep steady) |
| `clip2_mixed_shallow_squat_noreps.mp4` | YouTube (`WCCB9MNy-3I`, 0:05–0:37, cropped to single athlete) | 3/4-view set with **visibly shallow/parallel squats** alongside deeper reps | `three_quarter` · 16 reps: **11 Proper, 5 No-Rep** (`Shallow Squat`) |
| `clip3_rear_view_honest_limit.mp4` | YouTube (`Xe8aU1I0VdQ`, 0:52–1:12) | Pure rear-on view — tests automatic `front_or_rear` view guard | `front_or_rear` · Sagittal depth & lockout marked **`NOT ASSESSABLE`** |
| `clip4_cropped_lower_body_unreliable.mp4` | YouTube (`HZVv-FyJLjs`, 1:00–1:22) | Real HYROX clip with ankles/knees cropped below frame edge | `three_quarter` · **9/9 `UNRELIABLE`** (verdicts withheld, not guessed) |

---

## Key Design Decisions & Known Limitations

1. **Aspect-ratio correction before angle math:** MediaPipe returns `x, y` normalized to `[0, 1]` by frame width and height independently. Scaling `x` by `width / height` in `pipeline/geometry.py` prevents 15–25° knee/hip angle distortion on 16:9 and 9:16 videos.
2. **Out-of-frame landmark guard:** MediaPipe Pose frequently hallucinates ankle/knee coordinates with high visibility (`>0.80`) even when the athlete's lower legs are cropped below the bottom of the video. Zeroing visibility for landmarks outside `[0.01, 0.99] × [0.01, 0.985]` caught this cleanly on `clip4` (`9/9 UNRELIABLE` instead of false `PROPER` calls).
3. **Known limitations:**
   - Single-athlete assumption (`num_poses=1`); crowded HYROX race lanes require multi-person tracking (e.g., ByteTrack + athlete ID lock) before pose estimation.
   - No ball or target detector: target hit height (2.70 m / 3.00 m) and floor-bounce catches are intentionally marked `NOT_ASSESSABLE` rather than guessed.
   - Camera tilt sensitivity: an elevated or low-angle camera slightly shifts apparent 2D hip-vs-knee Y alignment; a thigh IMU eliminates this completely.

---

## What I'd Do Next

1. **Ball + Target Detection (CV) or Target-Rig Accelerometer (Hardware):** Close the #1 HYROX Wall Balls blind spot by pairing pose tracking with either a lightweight ball/target-box detector or a rig-mounted target IMU (detailed in [Part2_IMU_EMG_Research_Note.pdf](docs/Part2_IMU_EMG_Research_Note.pdf)).
2. **Multi-Athlete Race Tracking:** Add person detection + ByteTrack ID persistence so the pipeline tracks one target athlete cleanly even when judges or neighboring racers cross the frame.
3. **Human-Labeled Calibration Set:** Score 100+ reps across 10 athletes (varied heights, camera tilts, and divisions) with a certified HYROX judge to report precision/recall per rule and lock thresholds empirically.
4. **IMU + sEMG Pilot:** Follow the 2-week roadmap in Part 2 (thigh + pelvis + target-rig IMUs + 2-channel quad/deltoid sEMG) to make squat depth view-invariant and add early neuromuscular fatigue warnings.
