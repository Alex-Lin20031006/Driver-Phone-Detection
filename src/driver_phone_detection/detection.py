"""Stream video frames and write per-box, per-frame and optional event records.

Video frames are processed individually; qualifying event records accumulate
in memory until the run finishes.
"""
import csv
import math
from collections import Counter
from pathlib import Path
from time import perf_counter
from .common import require_file, sha256, write_json, environment
from .events import EventAccumulator

HEADER = ['Frame', 'Class', 'Confidence', 'X1', 'Y1', 'X2', 'Y2']


def detect(weights, source, output, conf=0.7, device='cpu', show=False,
           imgsz=640, iou=0.7, event_class=None, event_seconds=1.0,
           save_video=True, stop_event=None, progress=None):
    """Process every decoded frame; return paths, counts and completion status.

    Each decoded frame is processed once, including frames with zero boxes.
    event_class is an exact model label, not a hard-coded class ID. Events are
    scene-level review candidates. stop_event is checked between frames and
    progress(done, total) must not manipulate Tk widgets from a worker thread.
    Video timestamps use nominal FPS; variable-frame-rate timing is approximate.
    """
    weights, source = require_file(weights), require_file(source)
    if not math.isfinite(conf) or not 0 <= conf <= 1:
        raise ValueError('Confidence must be finite and between zero and one.')
    if not math.isfinite(iou) or not 0 < iou <= 1 or imgsz <= 0:
        raise ValueError('IoU must be in (0, 1]; image size must be positive.')
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(weights))
    if event_class and event_class not in model.names.values():
        raise ValueError(f'Unknown event class; available names: {list(model.names.values())}')
    cap = cv2.VideoCapture(str(source))
    writer, metadata = None, None
    frames, status = 0, 'failed'
    boxes_by_class, frames_by_class = Counter(), Counter()
    started = perf_counter()
    try:
        if not cap.isOpened():
            raise ValueError(f'Cannot open video: {source}')
        width, height = (int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps, raw_total = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
        total = max(0, int(raw_total)) if math.isfinite(raw_total) else 0
        if min(width, height) <= 0 or not math.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid video dimensions or FPS.')
        events = EventAccumulator(fps, event_seconds) if event_class else None
        output.mkdir(parents=True, exist_ok=False)
        video, log = output / 'output_detected.mp4', output / 'detection_log.csv'
        metadata = {'status': 'running', 'weights_sha256': sha256(weights), 'source': str(source),
            'source_fps': fps, 'source_reported_frames': total, 'class_names': model.names,
            'environment': environment(), 'settings': {'conf': conf, 'iou': iou, 'imgsz': imgsz,
            'device': device, 'event_class': event_class, 'event_seconds': event_seconds, 'save_video': save_video}}
        write_json(output / 'run.json', metadata)
        if save_video:
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError('Cannot create MP4; check codec support or use --no-video.')
        with log.open('w', newline='', encoding='utf-8') as box_file, \
                (output / 'frames.csv').open('w', newline='', encoding='utf-8') as frame_file:
            box_csv, frame_csv = csv.writer(box_file), csv.writer(frame_file)
            box_csv.writerow(HEADER)  # Preserve the original output schema.
            frame_csv.writerow(['frame', 'timestamp_seconds', 'detection_count', 'event_class_present'])
            while True:
                if stop_event is not None and stop_event.is_set():
                    status = 'cancelled'
                    break
                ok, frame = cap.read()
                if not ok:
                    # OpenCV may report the same result for EOF and decoding errors.
                    status = 'end_of_stream_or_decode_failure'
                    break
                result = model.predict(frame, conf=conf, iou=iou, imgsz=imgsz, device=device, verbose=False)[0]
                seen, scores, count = set(), [], 0
                for box in result.boxes:
                    cls_id, score = int(box.cls[0]), float(box.conf[0])
                    label = result.names[cls_id]
                    coords = list(map(int, box.xyxy[0]))
                    box_csv.writerow([frames, label, f'{score:.2f}', *coords])
                    boxes_by_class[label] += 1
                    seen.add(label)
                    count += 1
                    if label == event_class:
                        scores.append(score)
                    # CSV-only mode avoids the cost of drawing and encoding.
                    if save_video or show:
                        x1, y1, x2, y2 = coords
                        color = ((37 * cls_id + 80) % 256, (97 * cls_id + 160) % 256, (67 * cls_id + 220) % 256)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, f'{label} {score:.2f}', (x1, max(20, y1 - 10)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                frames_by_class.update(seen)  # Count a class at most once per frame.
                if events:
                    events.update(frames, max(scores) if scores else None)
                frame_csv.writerow([frames, f'{frames / fps:.6f}', count, int(bool(scores)) if event_class else ''])
                if writer is not None:
                    writer.write(frame)
                frames += 1
                if progress and (frames == 1 or frames % 25 == 0):
                    progress(frames, total)
                if show:
                    cv2.imshow('Driver Phone Detection', frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        status = 'cancelled'
                        break
        if frames == 0 and status != 'cancelled':
            status = 'failed'
            raise ValueError('No frames could be decoded.')
        event_rows = events.finish() if events else []
        write_json(output / 'events.json', {'enabled': events is not None, 'class': event_class,
            'semantics': 'Consecutive scene-level detections; no tracking or violation decision.', 'events': event_rows})
        elapsed = perf_counter() - started
        summary = {'frames': frames, 'status': status, 'elapsed_seconds': elapsed,
            'processing_frames_per_second': frames / elapsed if elapsed else 0,
            'box_counts': dict(boxes_by_class), 'frames_with_class': dict(frames_by_class),
            'event_count': len(event_rows), 'video': str(video) if save_video else None,
            'csv': str(log), 'events': str(output / 'events.json')}
        write_json(output / 'summary.json', summary)
        return summary
    except BaseException:
        status = 'failed'
        raise
    finally:
        # Native resources must be released even after cancellation or inference failure.
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
        if metadata is not None:
            metadata.update(status=status, processed_frames=frames)
            write_json(output / 'run.json', metadata)
