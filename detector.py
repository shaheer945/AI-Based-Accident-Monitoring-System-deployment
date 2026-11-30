"""
AI Based Accident and Traffic Management System
Video accident detector — YOLOv8 version.

This is Shaheer's code, cleaned up for deployment:
- No Google Colab code (no google.colab, no IPython display).
- No hard-coded /content/video.mp4 path — the video comes in as an argument.
- One bug fixed in calculate_iou() — see the note there.
- The buzzer is written to a .wav file instead of played inside Colab,
  so the web app can offer it as a download.

Run it directly:
    python3 detector.py video.mp4

Or use it from the Streamlit app (app.py).
"""
import csv
import math
import os
import wave
from collections import defaultdict

import cv2
import numpy as np

VEHICLE_CLASSES = [1, 2, 3, 5, 7]

VEHICLE_NAMES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

DEFAULTS = {
    "confidence": 0.35,
    "pixels_per_meter": 10,
    "iou_threshold": 0.15,
    "deceleration_threshold": 15,
    "alert_cooldown_frames": 30,
    "buzzer_duration": 1.5,
    "buzzer_frequency": 850,
    "buzzer_volume": 0.5,
}


def generate_buzzer(duration=1.5, frequency=850, volume=0.5):
    """Return the buzzer sound as float32 samples (22050 Hz)."""
    sample_rate = 22050
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    sound = np.sin(2 * np.pi * frequency * t)
    pulse = (np.sin(2 * np.pi * 4 * t) > 0).astype(float)
    sound = sound * pulse * volume
    return sound.astype(np.float32)


def write_buzzer_wav(path, duration=1.5, frequency=850, volume=0.5):
    """Write the buzzer sound to a .wav file, so the app can download it."""
    samples = generate_buzzer(duration, frequency, volume)
    pcm = (samples * 32767).astype(np.int16)
    with wave.open(path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(22050)
        wav.writeframes(pcm.tobytes())
    return path


def calculate_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area1 = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    # BUG FIX (was: box2[3] - box1[1] — mixed the two boxes up):
    area2 = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = area1 + area2 - intersection
    if union <= 0:
        return 0
    return intersection / union


def calculate_speed(previous, current, fps, pixels_per_meter=10):
    dx = current[0] - previous[0]
    dy = current[1] - previous[1]
    pixel_distance = math.sqrt(dx ** 2 + dy ** 2)
    distance_meters = pixel_distance / pixels_per_meter
    speed_ms = distance_meters * fps
    speed_kmh = speed_ms * 3.6
    return min(speed_kmh, 250)


def load_model(model_path="yolov8n.pt"):
    """Load YOLOv8. Downloads yolov8n.pt (~6 MB) on first run."""
    from ultralytics import YOLO

    return YOLO(model_path)


def process_video(video_path, output_path, csv_path,
                  model=None, model_path="yolov8n.pt",
                  confidence=0.35, iou_threshold=0.15,
                  deceleration_threshold=15, alert_cooldown_frames=30,
                  pixels_per_meter=10, progress_callback=None):
    """Run the full detection on one video file.

    Returns a summary dict with total_frames, unique_vehicles,
    accident_count and accident_log (a list of dicts).
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    if model is None:
        model = load_model(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Unable to open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    previous_positions = {}
    vehicle_history = defaultdict(list)
    unique_vehicle_ids = set()
    accident_count = 0
    frame_number = 0
    last_alert_frame = -alert_cooldown_frames
    accident_log = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_number += 1

            results = model.track(
                frame, persist=True, tracker="bytetrack.yaml",
                classes=VEHICLE_CLASSES, conf=confidence, verbose=False,
            )
            annotated = frame.copy()
            boxes = []
            track_ids = []
            result = results[0]

            if result.boxes is not None and result.boxes.id is not None:
                detected_boxes = result.boxes.xyxy.cpu().numpy()
                detected_ids = result.boxes.id.int().cpu().tolist()
                detected_classes = result.boxes.cls.int().cpu().tolist()

                for box, track_id, class_id in zip(
                        detected_boxes, detected_ids, detected_classes):
                    x1, y1, x2, y2 = map(int, box)
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    unique_vehicle_ids.add(track_id)
                    vehicle_name = VEHICLE_NAMES.get(class_id, "Vehicle")

                    if track_id in previous_positions:
                        speed = calculate_speed(
                            previous_positions[track_id], center, fps,
                            pixels_per_meter)
                    else:
                        speed = 0
                    previous_positions[track_id] = center
                    vehicle_history[track_id].append(speed)

                    boxes.append([x1, y1, x2, y2])
                    track_ids.append(track_id)

                    cv2.rectangle(annotated, (x1, y1), (x2, y2),
                                  (0, 255, 0), 2)
                    label = (f"{vehicle_name} | ID: {track_id} | "
                             f"{speed:.1f} km/h")
                    cv2.putText(annotated, label, (x1, max(y1 - 10, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                                (0, 255, 0), 2)

            possible_accident = False
            accident_reason = ""
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    id1, id2 = track_ids[i], track_ids[j]
                    overlap = calculate_iou(boxes[i], boxes[j])
                    history1 = vehicle_history[id1]
                    history2 = vehicle_history[id2]
                    if len(history1) >= 3 and len(history2) >= 3:
                        deceleration1 = history1[-3] - history1[-1]
                        deceleration2 = history2[-3] - history2[-1]
                        sudden = (deceleration1 > deceleration_threshold
                                  or deceleration2 > deceleration_threshold)
                        if overlap > iou_threshold and sudden:
                            possible_accident = True
                            accident_reason = (
                                f"Vehicles {id1} and {id2}: "
                                "Bounding-box overlap and sudden deceleration")
                            break
                if possible_accident:
                    break

            if (possible_accident
                    and frame_number - last_alert_frame
                    >= alert_cooldown_frames):
                accident_count += 1
                last_alert_frame = frame_number
                timestamp = frame_number / fps
                accident_log.append({
                    "Accident_Number": accident_count,
                    "Frame": frame_number,
                    "Timestamp": round(timestamp, 2),
                    "Reason": accident_reason,
                })
                print(f"🚨 POSSIBLE ACCIDENT at {timestamp:.2f}s — "
                      f"{accident_reason}")

            if possible_accident and frame_number - last_alert_frame < 10:
                cv2.rectangle(annotated, (10, 10), (width - 10, 80),
                              (0, 0, 255), -1)
                cv2.putText(annotated, "POSSIBLE ACCIDENT DETECTED!",
                            (25, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2)

            cv2.putText(annotated, f"Vehicles: {len(unique_vehicle_ids)}",
                        (20, height - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 0), 2)
            cv2.putText(annotated,
                        f"Possible Accidents: {accident_count}",
                        (20, height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)
            out.write(annotated)

            if progress_callback and total_frames:
                progress_callback(frame_number / total_frames)
            if frame_number % 100 == 0:
                print(f"Processed {frame_number}/{total_frames} frames")
    finally:
        cap.release()
        out.release()

    with open(csv_path, "w", newline="") as csvfile:
        fieldnames = ["Accident_Number", "Frame", "Timestamp", "Reason"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(accident_log)

    return {
        "total_frames": frame_number,
        "fps": fps,
        "width": width,
        "height": height,
        "unique_vehicles": len(unique_vehicle_ids),
        "accident_count": accident_count,
        "accident_log": accident_log,
        "output_video": output_path,
        "csv_path": csv_path,
    }


if __name__ == "__main__":
    import sys

    video = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    summary = process_video(
        video, "accident_detection_output.mp4", "accident_report.csv")
    print("\nTRAFFIC ANALYSIS COMPLETED")
    print("Total Frames:", summary["total_frames"])
    print("Unique Vehicles:", summary["unique_vehicles"])
    print("Possible Accidents:", summary["accident_count"])
    print("Output Video:", summary["output_video"])
    print("Accident Report:", summary["csv_path"])
