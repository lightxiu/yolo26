from ultralytics import YOLO
import cv2, warnings, torchreid
warnings.filterwarnings("ignore")
from deep_sort_realtime.deepsort_tracker import DeepSort
import os
import sys

model = YOLO("/home/lxw/yolov11/runs/detect/yolov11_eel_detection/weights/best.pt")

tracker = DeepSort(
    max_age=200,
    n_init=5,
    nms_max_overlap=0.1,
    max_iou_distance=0.3,
    max_cosine_distance=0.2,
    nn_budget=300,
    embedder='torchreid',
    embedder_model_name='osnet_ain_x1_0',
    embedder_gpu=True
)

cap = cv2.VideoCapture('3.mp4')
if not cap.isOpened():
    print("ERROR: can't open input video", file=sys.stderr)
    sys.exit(1)

# Get properties with safe fallbacks
fps = cap.get(cv2.CAP_PROP_FPS)
if fps is None or fps <= 0 or fps != fps:  # check NaN also
    fps = 25.0
else:
    fps = float(fps)

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
frame_size = (frame_width, frame_height)

# Try mp4v first; if it fails, fall back to XVID+avi
out_path = 'output.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
output = cv2.VideoWriter(out_path, fourcc, fps, frame_size)
if not output.isOpened():
    print("Warning: mp4v failed — trying XVID/AVI fallback", file=sys.stderr)
    out_path = 'output.avi'
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    output = cv2.VideoWriter(out_path, fourcc, fps, frame_size)
    if not output.isOpened():
        print("ERROR: cannot create VideoWriter with both mp4v and XVID.", file=sys.stderr)
        cap.release()
        sys.exit(1)

print(f"Saving output to {os.path.abspath(out_path)}, fps={fps}, size={frame_size}")

track_class_map = {}

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # ensure frame has expected size (avoid size mismatch)
    if (frame.shape[1], frame.shape[0]) != frame_size:
        frame = cv2.resize(frame, frame_size)

    # Run detection
    results = model(frame)[0]
    detections = []

    # Extract detections
    for det in results.boxes.data.tolist():
        x1, y1, x2, y2, conf, cls_id = det
        cls_id = int(cls_id)

        # Use 'person' class (YOLO typically uses 'person'), accept either name or numeric class 0
        cls_name = results.names.get(cls_id, str(cls_id))
        if conf < 0.6 or (x2 - x1 < 10 or y2 - y1 < 10):
            continue

        # Accept person class (or 'player' if your custom model uses that)
        if cls_name not in ('person', 'player'):
            continue

        bbox = [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]  # tlwh
        detections.append((bbox, float(conf), cls_name))

    # Update tracker (works even if detections is empty)
    tracks = tracker.update_tracks(detections, frame=frame)

    # Draw tracks
    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        # deep_sort_realtime sometimes stores det_class as .det_class or in .det_confidence; handle robustly
        det_class = getattr(track, 'det_class', None) or getattr(track, 'det_class_name', None) or 'person'

        if track_id not in track_class_map:
            track_class_map[track_id] = det_class

        if track_class_map.get(track_id, 'person') != 'person':
            continue

        # to_ltrb returns floats -> make ints
        l, t, r, b = track.to_ltrb()
        x1, y1, x2, y2 = map(int, (l, t, r, b))
        color = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'Player {track_id}', (x1, max(15, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Always write the frame (even if no detections) — prevents corrupted/empty files
    output.write(frame)

    # show window if possible
    try:
        cv2.imshow('Player Re-Identification', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    except Exception:
        # headless envs may raise; ignore
        pass

cap.release()
output.release()
cv2.destroyAllWindows()
print("Done. Check output file:", os.path.abspath(out_path))