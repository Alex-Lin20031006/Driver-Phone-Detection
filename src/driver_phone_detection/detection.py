"""Recorded-video detection with annotated video and per-box CSV output."""
import csv
import math
from pathlib import Path

HEADER = ["Frame", "Class", "Confidence", "X1", "Y1", "X2", "Y2"]


def require_file(value):
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return path


def detect(weights, source, output, conf=0.7, device="cpu", show=False):
    weights, source = require_file(weights), require_file(source)
    if not 0 <= conf <= 1:
        raise ValueError("Confidence must be between 0 and 1.")
    # Validate paths before importing heavy dependencies or loading a model.
    import cv2
    from ultralytics import YOLO

    model = YOLO(str(weights))
    cap = cv2.VideoCapture(str(source))
    writer = None
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        width, height = (int(cap.get(k)) for k in
                         (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if min(width, height) <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video has invalid dimensions or frame rate.")
        output = Path(output).expanduser().resolve()
        # Refuse existing directories to protect earlier results.
        output.mkdir(parents=True, exist_ok=False)
        video = output / "output_detected.mp4"
        log = output / "detection_log.csv"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("MP4 writer unavailable; check OpenCV codec support.")
        frame_id = 0
        with log.open("w", newline="", encoding="utf-8") as stream:
            csv_writer = csv.writer(stream)
            csv_writer.writerow(HEADER)
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                result = model.predict(frame, conf=conf, device=device, verbose=False)[0]
                for box in result.boxes:
                    cls_id = int(box.cls[0])
                    label = result.names[cls_id]
                    score = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    color = ((37 * cls_id + 80) % 256,
                             (97 * cls_id + 160) % 256,
                             (67 * cls_id + 220) % 256)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, f"{label} {score:.2f}", (x1, max(20, y1 - 10)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    csv_writer.writerow([frame_id, label, f"{score:.2f}", x1, y1, x2, y2])
                writer.write(frame)
                frame_id += 1
                if show:
                    cv2.imshow("Driver Phone Detection", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
        if frame_id == 0:
            raise ValueError("No video frames could be decoded.")
        return {"frames": frame_id, "video": str(video), "csv": str(log)}
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
