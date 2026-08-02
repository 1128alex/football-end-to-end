import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
import supervision as sv

from src.visualization.minimap import draw_minimap

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))


RAW_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

video_path = RAW_DIR / "test2.mp4"
model_path = BASE_DIR / "models/yolo11m.pt"
output_path = OUTPUT_DIR / f"{video_path.stem}_annotated.mp4"

H_UPDATE_EVERY = 1
TRACK_HISTORY_LEN = 61
BALL_REID_RADIUS = 500

cap = cv2.VideoCapture(str(video_path))
model = YOLO(str(model_path))

if not cap.isOpened():
    raise FileNotFoundError(f"Cannot open video: {video_path}\n")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

print(f"Input Video: {video_path}")
print(f"Output Video: {output_path}")

tracker = sv.ByteTrack()

box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

ball_his = {}
image_pos_his = {}
pitch_pos_his = {}
ball_id_map = {}
last_seen = {}
last_seen_frame = {}
lost_ball_last_pos = {}
frame_idx = 0


def _dist(a, b):
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def resolve_ball_id(raw_id, pos, frame_i, radius=BALL_REID_RADIUS):
    """Reuse a lost ball's stable id if this detection is nearby and recent."""
    raw_id = int(raw_id)
    if raw_id in ball_id_map:
        return ball_id_map[raw_id]

    best_id, best_d = None, radius
    for sid, last_pos in list(lost_ball_last_pos.items()):
        if last_pos is None:
            continue
        lost_at = last_seen_frame.get(sid, -(10**9))
        if sid in ball_his and ball_his[sid][frame_i] is not None:
            continue
        d = _dist(pos, last_pos)
        if d <= best_d:
            best_id, best_d = sid, d

    stable_id = best_id if best_id is not None else raw_id
    if best_id is not None:
        lost_ball_last_pos.pop(best_id, None)

    ball_id_map[raw_id] = stable_id
    return stable_id


def fill_ball_trajectory(frame_list):
    """Fill None gaps between detections only.

    Trailing Nones after the last detection stay None.
    Leading Nones before the first detection stay None.
    """
    known = [(i, p) for i, p in enumerate(frame_list) if p is not None]
    if not known:
        return frame_list

    for (i0, p0), (i1, p1) in zip(known, known[1:]):
        if i1 <= i0 + 1:
            continue
        span = i1 - i0
        for t in range(i0 + 1, i1):
            a = (t - i0) / span
            frame_list[t] = (
                (1 - a) * p0[0] + a * p1[0],
                (1 - a) * p0[1] + a * p1[1],
            )

    return frame_list


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Done")
        break
    frame_idx += 1
    fi = frame_idx - 1

    BALL_CLASS_ID = 32
    results = model(
        frame,
        conf=0.15,
        imgsz=1280,
        classes=[BALL_CLASS_ID],
        verbose=False,
    )
    detections = sv.Detections.from_ultralytics(results[0])
    detections = tracker.update_with_detections(detections)

    seen_stable = set()
    if len(detections) > 0 and detections.tracker_id is not None:
        for xyxy, tracker_id, class_id in zip(
            detections.xyxy, detections.tracker_id, detections.class_id
        ):
            if class_id != BALL_CLASS_ID:
                continue
            x1, y1, x2, y2 = xyxy
            foot_u = int((x1 + x2) / 2)
            foot_v = int(y2)
            pos = (foot_u, foot_v)
            stable_id = resolve_ball_id(tracker_id, pos, fi)
            seen_stable.add(stable_id)
            lost_ball_last_pos.pop(stable_id, None)
            last_seen[stable_id] = pos
            last_seen_frame[stable_id] = fi
            if stable_id not in ball_his:
                ball_his[stable_id] = [None] * total_frames
            ball_his[stable_id][fi] = pos

    for sid in list(ball_his.keys()):
        if sid not in seen_stable and sid in last_seen:
            lost_ball_last_pos[sid] = last_seen[sid]

for sid in list(ball_his.keys()):
    fill_ball_trajectory(ball_his[sid])

print(f"Stable ball ids: {sorted(ball_his.keys())}")

cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
frame_idx = 0
tracker = sv.ByteTrack()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Done")
        break
    frame_idx += 1
    fi = frame_idx - 1

    PERSON_CLASS_ID = 0
    BALL_CLASS_ID = 32
    results = model(
        frame,
        conf=0.15,
        imgsz=1280,
        classes=[PERSON_CLASS_ID, BALL_CLASS_ID],
        verbose=False,
    )
    detections = sv.Detections.from_ultralytics(results[0])
    detections = tracker.update_with_detections(detections)

    pitch_positions = {}

    if len(detections) > 0:
        person_mask = detections.class_id == PERSON_CLASS_ID
        for xyxy, tracker_id in zip(
            detections.xyxy[person_mask], detections.tracker_id[person_mask]
        ):
            x1, y1, x2, y2 = xyxy
            foot_u = int((x1 + x2) / 2)
            foot_v = int(y2)
            image_pos_his.setdefault(tracker_id, []).append((foot_u, foot_v))
            if len(image_pos_his[tracker_id]) >= TRACK_HISTORY_LEN:
                image_pos_his[tracker_id].pop(0)
        detections = detections[person_mask]

    labels = []
    if len(detections) > 0:
        for track_id in detections.tracker_id:
            tid = int(track_id)
            if tid in pitch_positions:
                px, py = pitch_positions[tid]
                labels.append(f"ID:{tid}\n({px:.1f},{py:.1f})")
            else:
                labels.append(f"ID:{tid}")

    annotated_frame = box_annotator.annotate(scene=frame, detections=detections)
    if len(detections) > 0 and labels:
        annotated_frame = label_annotator.annotate(
            scene=annotated_frame, detections=detections, labels=labels
        )

    if len(detections) > 0:
        for track_id in detections.tracker_id:
            points = image_pos_his.get(track_id, [])
            for p in points:
                cv2.circle(annotated_frame, p, 4, (0, 255, 0), -1)

    for sid, pts in ball_his.items():
        trail = []
        start = max(0, fi - TRACK_HISTORY_LEN + 1)
        for p in pts[start : fi + 1]:
            if p is not None:
                trail.append((int(p[0]), int(p[1])))
        if len(trail) >= 2:
            cv2.polylines(
                annotated_frame,
                [np.array(trail, dtype=np.int32)],
                False,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        pos = pts[fi]
        if pos is not None:
            cv2.circle(
                annotated_frame, (int(pos[0]), int(pos[1])), 5, (0, 255, 255), -1
            )
            cv2.putText(
                annotated_frame,
                f"Ball:{sid}",
                (int(pos[0]) + 8, int(pos[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    out.write(annotated_frame)
    cv2.imshow("Football Analysis", annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
