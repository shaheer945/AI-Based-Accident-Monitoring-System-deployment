"""
AI Based Accident and Traffic Management System — Streamlit web app.

Upload a traffic video, YOLOv8 finds the vehicles, tracks them,
works out their speed, and flags a possible accident when two
vehicles overlap AND slow down suddenly. You get back an annotated
video, an accident report (CSV), and an alert sound file.

Deploy: Streamlit Community Cloud — New app -> pick this repo ->
main file app.py. See README.md.
"""
import os
import tempfile

import streamlit as st

from detector import DEFAULTS, load_model, process_video, write_buzzer_wav

st.set_page_config(
    page_title="AI Based Accident and Traffic Management System",
    layout="wide",
)
st.title("🚦 AI Based Accident and Traffic Management System")
st.write(
    "Upload a traffic video. YOLOv8 detects cars, bikes, buses and trucks, "
    "tracks each one, works out its speed, and flags a possible accident "
    "when two vehicles overlap and slow down suddenly."
)

st.sidebar.header("Settings")
confidence = st.sidebar.slider(
    "Detection confidence", 0.1, 0.9, DEFAULTS["confidence"], 0.05)
iou_threshold = st.sidebar.slider(
    "Overlap (IoU) threshold", 0.05, 0.5, DEFAULTS["iou_threshold"], 0.05)
deceleration_threshold = st.sidebar.slider(
    "Sudden slow-down (km/h drop)", 5, 40, DEFAULTS["deceleration_threshold"], 1)
st.sidebar.caption(
    "Accident = boxes overlap more than the IoU threshold "
    "AND one vehicle slows down by more than the threshold in 3 frames."
)

uploaded = st.file_uploader(
    "Traffic video (MP4, AVI or MOV)", type=["mp4", "avi", "mov"])

if uploaded is not None:
    st.video(uploaded)
    st.write(f"File: {uploaded.name} — {uploaded.size / 1_000_000:.1f} MB")

if st.button("▶ Run accident detection", disabled=uploaded is None):
    if uploaded is None:
        st.warning("Upload a video first.")
        st.stop()

    with st.spinner("Loading YOLOv8 model (first run downloads yolov8n.pt, ~6 MB)..."):
        model = load_model()

    tmpdir = tempfile.mkdtemp()
    video_path = os.path.join(tmpdir, uploaded.name)
    with open(video_path, "wb") as f:
        f.write(uploaded.getbuffer())
    output_path = os.path.join(tmpdir, "accident_detection_output.mp4")
    csv_path = os.path.join(tmpdir, "accident_report.csv")

    progress = st.progress(0, text="Processing video...")
    status = st.empty()

    def _progress(frac):
        progress.progress(min(frac, 1.0), text=f"Processing video... {frac:.0%}")

    with st.spinner("Detecting vehicles and checking for accidents..."):
        summary = process_video(
            video_path, output_path, csv_path, model=model,
            confidence=confidence, iou_threshold=iou_threshold,
            deceleration_threshold=deceleration_threshold,
            progress_callback=_progress,
        )
    progress.progress(1.0, text="Done")
    status.success("Processing finished.")

    col1, col2, col3 = st.columns(3)
    col1.metric("Frames processed", summary["total_frames"])
    col2.metric("Unique vehicles", summary["unique_vehicles"])
    col3.metric("Possible accidents", summary["accident_count"])

    if summary["accident_count"]:
        st.error(f"🚨 {summary['accident_count']} possible accident(s) detected!")
        buzzer_path = os.path.join(tmpdir, "buzzer.wav")
        write_buzzer_wav(buzzer_path)
        with open(buzzer_path, "rb") as f:
            st.audio(f.read(), format="audio/wav")
            st.download_button("Download alert sound (buzzer.wav)", f,
                               file_name="buzzer.wav")
    else:
        st.success("No possible accident detected in this video.")

    st.subheader("Accident report")
    if summary["accident_log"]:
        st.table(summary["accident_log"])
    else:
        st.write("No accidents logged — the report CSV will be empty except for the header.")

    st.subheader("Annotated video")
    with open(output_path, "rb") as f:
        video_bytes = f.read()
    st.video(video_bytes)
    st.download_button("Download annotated video",
                       video_bytes, file_name="accident_detection_output.mp4",
                       mime="video/mp4")

    with open(csv_path, "rb") as f:
        st.download_button("Download accident report (CSV)",
                           f, file_name="accident_report.csv",
                           mime="text/csv")

st.divider()
st.subheader("How it works — in simple words")
st.write(
    "1. **YOLOv8** looks at every frame and finds vehicles (car, bike, bus, "
    "truck, bicycle) with a box around each one.\n"
    "2. **ByteTrack** gives each vehicle an ID and follows it from frame to frame.\n"
    "3. **Speed** is worked out from how far the centre of the box moves "
    "between frames (10 pixels = 1 metre, by default).\n"
    "4. **Accident rule:** if two boxes overlap a lot (IoU > threshold) "
    "AND one of them slows down suddenly, it is flagged as a possible accident, "
    "with a red banner on the video and a buzzer alert.\n"
    "5. Every flagged accident is saved to `accident_report.csv` with its "
    "frame number and video time."
)
st.write(
    "Limit: speed from pixels is only an estimate — it depends on the camera "
    "angle and distance. The IoU rule can also flag vehicles that are just "
    "close together in traffic, not crashing. Say both points in your viva."
)
