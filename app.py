"""
HYROX Wall Balls Form-Check Prototype — Interactive Streamlit Visual App.

Run with:
    streamlit run app.py
"""

from pathlib import Path
import hashlib
import json
import tempfile
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.wall_balls_rules import RULE_CATALOG, WallBallConfig
from pipeline.geometry import classify_camera_view
from pipeline.pose_tracker import track_video
from pipeline.rep_segmenter import segment_reps
from pipeline.rule_engine import evaluate_reps
from pipeline.session_analyzer import analyze_session
from pipeline.video_renderer import render_annotated_video

ROOT = Path(__file__).resolve().parent
CLIPS_DIR = ROOT / "clips"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(
    page_title="HYROX Wall Balls Form-Check",
    page_icon="🏋️",
    layout="wide",
)

st.title("🏋️ HYROX Wall Balls — Rule-Based Form-Check Prototype")
st.caption(
    "Station 8 (Wall Balls) · MediaPipe Pose + Centralized HYROX Rulebook Engine · "
    "No ML classifier — transparent thresholds & honest view/tracking limits."
)


@st.cache_data(show_spinner=False)
def cached_track_video(video_path: str, file_sig: str):
    """Cache MediaPipe tracking per video so live threshold tuning is instant."""
    return track_video(video_path)


def _file_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}"


def _config_hash(cfg: WallBallConfig) -> str:
    return hashlib.md5(json.dumps(cfg.__dict__, sort_keys=True).encode()).hexdigest()[:8]


# ------------------------------------------------------------------
# Sidebar: Clip Selection & Live Rule Threshold Tuning
# ------------------------------------------------------------------
st.sidebar.header("1. Video Input")
available_clips = sorted(CLIPS_DIR.glob("*.mp4")) if CLIPS_DIR.exists() else []
clip_options = [p.name for p in available_clips]

sources_meta = {}
sources_file = CLIPS_DIR / "sources.json"
if sources_file.exists():
    try:
        for item in json.loads(sources_file.read_text(encoding="utf-8")):
            sources_meta[item["filename"]] = item
    except Exception:
        pass

input_mode = st.sidebar.radio(
    "Source",
    ["Sample Clips (clips/)", "Upload Video"],
    index=0 if clip_options else 1,
)

selected_video_path: Path | None = None
clip_description = ""

if input_mode == "Sample Clips (clips/)" and clip_options:
    chosen = st.sidebar.selectbox("Choose Wall Balls clip", clip_options)
    selected_video_path = CLIPS_DIR / chosen
    meta = sources_meta.get(chosen, {})
    if meta:
        clip_description = meta.get("description", "")
        st.sidebar.info(f"**Clip note:** {clip_description}")
else:
    uploaded = st.sidebar.file_uploader("Upload MP4 / MOV / AVI", type=["mp4", "mov", "avi"])
    if uploaded is not None:
        tmp_path = Path(tempfile.gettempdir()) / f"hyrox_upload_{uploaded.name}"
        tmp_path.write_bytes(uploaded.read())
        selected_video_path = tmp_path

st.sidebar.divider()
st.sidebar.header("2. Tunable Rules (`config/wall_balls_rules.py`)")
defaults = WallBallConfig()

with st.sidebar.expander("Squat Depth & Lockout", expanded=True):
    hip_below_min = st.slider(
        "Min Hip-Below-Knee (femur norm)",
        -0.20,
        0.15,
        float(defaults.squat_depth_hip_below_knee_min),
        0.01,
        help="Positive = hip center strictly below knee center. -0.04 accounts for trochanter-to-crease offset.",
    )
    max_squat_knee = st.slider(
        "Max Knee Angle at Bottom (°)",
        75.0,
        120.0,
        float(defaults.squat_depth_max_knee_angle_deg),
        1.0,
    )
    min_lock_knee = st.slider(
        "Min Lockout Knee Angle (°)",
        140.0,
        175.0,
        float(defaults.lockout_min_knee_angle_deg),
        1.0,
    )
    min_lock_hip = st.slider(
        "Min Lockout Hip Angle (°)",
        135.0,
        175.0,
        float(defaults.lockout_min_hip_angle_deg),
        1.0,
    )

with st.sidebar.expander("Overhead Throw & Quality Guards", expanded=False):
    min_wrist_above = st.slider(
        "Min Wrist Above Nose (torso norm)",
        -0.10,
        0.40,
        float(defaults.throw_min_wrist_above_nose_norm),
        0.02,
    )
    min_throw_elbow = st.slider(
        "Min Throw Elbow Angle (°)",
        100.0,
        170.0,
        float(defaults.throw_min_elbow_angle_deg),
        2.0,
    )
    min_vis = st.slider(
        "Min Landmark Visibility",
        0.30,
        0.85,
        float(defaults.min_landmark_visibility),
        0.05,
    )
    squat_entry_deg = st.slider(
        "Rep Segmentation Knee Entry (°)",
        115.0,
        155.0,
        float(defaults.squat_entry_knee_deg),
        1.0,
    )

cfg = WallBallConfig(
    squat_depth_hip_below_knee_min=hip_below_min,
    squat_depth_max_knee_angle_deg=max_squat_knee,
    lockout_min_knee_angle_deg=min_lock_knee,
    lockout_min_hip_angle_deg=min_lock_hip,
    throw_min_wrist_above_nose_norm=min_wrist_above,
    throw_min_elbow_angle_deg=min_throw_elbow,
    min_landmark_visibility=min_vis,
    squat_entry_knee_deg=squat_entry_deg,
)

# ------------------------------------------------------------------
# Main Pipeline Execution
# ------------------------------------------------------------------
if selected_video_path is None or not selected_video_path.exists():
    st.warning("Select a sample clip from `clips/` or upload a Wall Balls video in the sidebar to begin.")
    st.stop()

with st.spinner("Running MediaPipe Pose tracking on video frames..."):
    tracking = cached_track_video(str(selected_video_path), _file_signature(selected_video_path))

camera_view, view_ratio = classify_camera_view(
    tracking.metrics, cfg.side_view_max_ratio, cfg.front_view_min_ratio
)
reps, signals = segment_reps(tracking.metrics, tracking.fps, cfg)
evaluations = evaluate_reps(reps, tracking.metrics, camera_view, cfg)
summary = analyze_session(evaluations, camera_view)

out_video_name = f"annotated_{selected_video_path.stem}_{_config_hash(cfg)}.mp4"
out_video_path = OUTPUT_DIR / out_video_name
if not out_video_path.exists():
    with st.spinner("Rendering annotated video with skeleton overlay & live verdicts..."):
        render_annotated_video(tracking, evaluations, camera_view, str(out_video_path))

# ------------------------------------------------------------------
# Tabs
# ------------------------------------------------------------------
tab_video, tab_analysis, tab_rules = st.tabs(
    ["🎬 Video & Live Verdicts", "📊 Session Analysis & Signals", "📋 HYROX Rules & Provenance"]
)

with tab_video:
    col_vid, col_side = st.columns([1.35, 1.0], gap="large")

    with col_vid:
        st.subheader("Annotated Playback (Skeleton + Live Rep Counter)")
        st.video(str(out_video_path))
        st.caption(
            f"Source: `{selected_video_path.name}` · {tracking.width}×{tracking.height} @ "
            f"{tracking.fps:.1f} FPS · {tracking.frame_count} frames · Detected View: **{camera_view}** "
            f"(shoulder/torso ratio = {view_ratio:.2f})"
        )

    with col_side:
        st.subheader("Quick Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("Total Reps", summary.total_reps)
        m2.metric("Proper", summary.proper_reps)
        m3.metric("No-Rep", summary.no_reps)

        if summary.unreliable_reps > 0:
            st.warning(
                f"**{summary.unreliable_reps} rep(s) withheld (`UNRELIABLE`)** due to low landmark visibility / occlusion."
            )

        st.info(
            "**Not Assessable From This View (Honest CV Limits):**\n"
            + "\n".join(
                f"- **{RULE_CATALOG[r].name}** — {RULE_CATALOG[r].rationale.split('.')[0]}."
                for r in summary.not_assessable_summary
                if r in RULE_CATALOG
            )
        )

        st.markdown("**Coaching Takeaways**")
        for tip in summary.coaching_takeaways:
            st.markdown(f"- {tip}")

    st.divider()
    st.subheader("Per-Rep Verdicts")
    if evaluations:
        rows = []
        for e in evaluations:
            rows.append(
                {
                    "Rep #": e.rep.rep_index,
                    "Window (s)": f"{e.rep.start_sec:.1f}–{e.rep.end_sec:.1f}",
                    "Tempo (s)": round(e.rep.duration_sec, 2),
                    "Verdict": e.verdict,
                    "Failed Rule(s)": ", ".join(e.failed_rules) if e.failed_rules else "—",
                    "Min Knee (°)": round(e.min_knee_angle_deg, 1) if pd.notna(e.min_knee_angle_deg) else None,
                    "Hip-Knee (femur)": round(e.max_hip_below_knee_norm, 2)
                    if pd.notna(e.max_hip_below_knee_norm)
                    else None,
                    "Lockout Knee (°)": round(e.max_lockout_knee_deg, 1)
                    if pd.notna(e.max_lockout_knee_deg)
                    else None,
                    "Wrist > Nose": round(e.max_wrist_above_nose_norm, 2)
                    if pd.notna(e.max_wrist_above_nose_norm)
                    else None,
                    "Track Vis": round(e.mean_visibility, 2),
                }
            )
        df_reps = pd.DataFrame(rows)

        def _highlight_verdict(val):
            if val == "PROPER":
                return "background-color: #163d24; color: #8ff0a4; font-weight: bold;"
            if val == "NO-REP":
                return "background-color: #4a1919; color: #ff8a8a; font-weight: bold;"
            if val == "UNRELIABLE":
                return "background-color: #4a3a14; color: #ffd97d; font-weight: bold;"
            return ""

        st.dataframe(
            df_reps.style.map(_highlight_verdict, subset=["Verdict"]),
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("Inspect Detailed Rule-by-Rule Breakdown per Rep"):
            chosen_rep_idx = st.selectbox(
                "Select Rep",
                [e.rep.rep_index for e in evaluations],
                format_func=lambda idx: f"Rep #{idx} ({evaluations[idx - 1].verdict})",
            )
            ev = evaluations[chosen_rep_idx - 1]
            detail_rows = [
                {
                    "Rule": rr.rule_name,
                    "Status": rr.status,
                    "Measured": rr.measured,
                    "Threshold": rr.threshold,
                    "Note": rr.detail,
                }
                for rr in ev.rule_results
            ]
            st.table(pd.DataFrame(detail_rows))
            if ev.warnings:
                for w in ev.warnings:
                    st.warning(w)
    else:
        st.info("No complete repetitions detected in this clip with the current thresholds.")

with tab_analysis:
    st.subheader("End-of-Session Analysis")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Reps", summary.total_reps)
    k2.metric("Pass Rate", f"{summary.pass_rate_pct:.0f}%")
    k3.metric("Most Common Fault", summary.most_common_fault)
    k4.metric("Avg Tempo", f"{summary.avg_rep_tempo_sec:.2f} s/rep" if summary.total_reps else "—")
    k5.metric("Pace", f"{summary.reps_per_min:.1f} reps/min" if summary.total_reps else "—")

    st.markdown(f"**Tempo Trend Across Set:** {summary.tempo_trend_label}")
    for tip in summary.coaching_takeaways:
        st.success(tip)

    if signals and len(signals.get("times", [])) > 0:
        # 1. Knee Angle Trajectory + Squat Bottom Markers
        fig_knee = go.Figure()
        fig_knee.add_trace(
            go.Scatter(
                x=signals["times"],
                y=signals["smooth_knee_deg"],
                mode="lines",
                name="Smoothed Knee Angle (°)",
                line=dict(color="#4ea8de", width=2),
            )
        )
        fig_knee.add_hline(
            y=cfg.squat_depth_max_knee_angle_deg,
            line_dash="dash",
            line_color="#f4a261",
            annotation_text=f"Depth Max Knee Angle ({cfg.squat_depth_max_knee_angle_deg:.0f}°)",
        )
        for e in evaluations:
            color = "#2ecc71" if e.verdict == "PROPER" else ("#e74c3c" if e.verdict == "NO-REP" else "#f1c40f")
            fig_knee.add_trace(
                go.Scatter(
                    x=[e.rep.squat_bottom_sec],
                    y=[signals["smooth_knee_deg"][e.rep.squat_bottom_frame]],
                    mode="markers+text",
                    text=[f"#{e.rep.rep_index}"],
                    textposition="bottom center",
                    marker=dict(size=10, color=color),
                    name=f"Rep #{e.rep.rep_index} ({e.verdict})",
                    showlegend=False,
                )
            )
        fig_knee.update_layout(
            title="Knee Angle Trajectory & Segmented Squat Bottoms",
            xaxis_title="Time (s)",
            yaxis_title="Knee Angle (°)",
            height=340,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        st.plotly_chart(fig_knee, use_container_width=True)

    if evaluations:
        # 2. Rep Tempo & Squat Depth Across the Set
        c_left, c_right = st.columns(2)
        rep_nums = [e.rep.rep_index for e in evaluations]
        tempos = [e.rep.duration_sec for e in evaluations]
        colors = [
            "#2ecc71" if e.verdict == "PROPER" else ("#e74c3c" if e.verdict == "NO-REP" else "#f1c40f")
            for e in evaluations
        ]

        fig_tempo = go.Figure(
            go.Bar(x=rep_nums, y=tempos, marker_color=colors, text=[f"{t:.2f}s" for t in tempos], textposition="auto")
        )
        fig_tempo.update_layout(
            title="Rep Tempo Across the Set (seconds / rep)",
            xaxis_title="Rep #",
            yaxis_title="Duration (s)",
            height=300,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        c_left.plotly_chart(fig_tempo, use_container_width=True)

        depths = [e.max_hip_below_knee_norm for e in evaluations]
        fig_depth = go.Figure(
            go.Bar(
                x=rep_nums,
                y=depths,
                marker_color=colors,
                text=[f"{d:+.2f}" if pd.notna(d) else "N/A" for d in depths],
                textposition="auto",
            )
        )
        fig_depth.add_hline(
            y=cfg.squat_depth_hip_below_knee_min,
            line_dash="dash",
            line_color="#f4a261",
            annotation_text="Depth Threshold",
        )
        fig_depth.update_layout(
            title="Squat Depth Across the Set (Hip Below Knee, femur norm)",
            xaxis_title="Rep #",
            yaxis_title="Hip-Knee Delta (+ = deeper)",
            height=300,
            margin=dict(l=20, r=20, t=45, b=20),
        )
        c_right.plotly_chart(fig_depth, use_container_width=True)

with tab_rules:
    st.subheader("Centralized HYROX Wall Balls Rules (`config/wall_balls_rules.py`)")
    rule_rows = []
    for spec in RULE_CATALOG.values():
        rule_rows.append(
            {
                "Rule ID": spec.rule_id,
                "Rule Name": spec.name,
                "Assessable (Pose)?": "Yes" if spec.assessable_from_pose else "No (→ Part 2)",
                "Valid Views": ", ".join(spec.assessable_views) if spec.assessable_views else "None (pose-only)",
                "Official HYROX Source": spec.hyrox_source,
                "Detection Logic & Rationale": spec.rationale,
            }
        )
    st.table(pd.DataFrame(rule_rows))
