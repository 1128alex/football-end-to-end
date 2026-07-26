import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

from src.calibration import PitchCalibrator, image_to_pitch
from src.visualization.minimap import draw_minimap

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


RAW_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

video_path = RAW_DIR / "test_match.mp4"
model_path = BASE_DIR / "models/yolo11m.pt"
output_path = OUTPUT_DIR / f"{video_path.stem}_annotated.mp4"

PERSON_CLASS_ID = 0
H_UPDATE_EVERY = 5
TRACK_HISTORY_LEN = 10
SPEED_WINDOW = 5

cap = cv2.VideoCapture(str(video_path))
model = YOLO(str(model_path))
calibrator = PitchCalibrator()

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {video_path}\n")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

print(f"Input Video: {video_path}")
print(f"Output Video: {output_path}")
# print(f"Size: {width}x{height}, FPS: {fps}")

tracker = sv.ByteTrack()

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

image_pos_his = {}
pitch_pos_his = {}
frame_idx = 0

# Main loop
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Done")
        break

    # Get homography H
    if frame_idx % H_UPDATE_EVERY == 0:
        calibrator.estimate_homography(frame)
    H = calibrator.last_homography

    frame_idx += 1
    results = model(frame)
    detections = sv.Detections.from_ultralytics(results[0])
    detections = detections[detections.class_id == PERSON_CLASS_ID]
    detections = tracker.update_with_detections(detections)

    pitch_positions = {}

    # Add players to tracking list(pitch_positions)
    for xyxy, tracker_id in zip(detections.xyxy, detections.tracker_id):
        x1, y1, x2, y2 = xyxy
        foot_u = int((x1 + x2) / 2)
        foot_v = int(y2)
        image_pos_his.setdefault(tracker_id, []).append((foot_u, foot_v))
        if len(image_pos_his[tracker_id]) >= TRACK_HISTORY_LEN:
            image_pos_his[tracker_id].pop(0)
        if H is not None:
            pitch_xy = image_to_pitch(H, foot_u, foot_v)
            pitch_positions[int(tracker_id)] = pitch_xy
            pitch_pos_his.setdefault(tracker_id, []).append(pitch_xy)
            if len(pitch_pos_his[tracker_id]) >= TRACK_HISTORY_LEN:
                pitch_pos_his[tracker_id].pop(0)

    # Add labels
    labels = []
    for track_id in detections.tracker_id:
        if track_id in pitch_positions:
            px, py = pitch_positions[track_id]
            label = f"ID:{track_id}\n({px:.1f},{py:.1f})"
            history = pitch_pos_his.get(track_id, [])

            # Speed calculation
            if len(history) >= SPEED_WINDOW:
                dist_m = np.linalg.norm(
                    np.array(history[-1]) - np.array(history[-SPEED_WINDOW])
                )
                speed_kmh = dist_m / (SPEED_WINDOW - 1) * fps * 3.6
                label += f"\n{speed_kmh:.1f}km/h"
            labels.append(label)
        else:
            labels.append(f"ID:{track_id}")

    annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
    annotated_frame = label_annotator.annotate(
        scene=annotated_frame, detections=detections, labels=labels
    )

    for track_id in detections.tracker_id:
        points = image_pos_his.get(track_id, [])
        for p in points:
            cv2.circle(annotated_frame, p, 4, (0, 255, 0), -1)
        if points:
            cv2.circle(annotated_frame, points[0], 4, (255, 0, 0), -1)
            cv2.circle(annotated_frame, points[-1], 4, (0, 0, 255), -1)
    if H is not None:
        annotated_frame = draw_minimap(annotated_frame, pitch_positions, pitch_pos_his)
    else:
        cv2.putText(
            annotated_frame,
            "Calibrating...",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2,
        )

    out.write(annotated_frame)
    cv2.imshow("Football Analysis", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
