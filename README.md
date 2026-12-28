# Driver Phone Detection

**Team undergraduate capstone · Computer vision · Python/YOLOv8/OpenCV · Recorded-video prototype**

A research prototype for identifying visual cues associated with smartphone use by drivers in recorded video. It connects object-detection model training, video inference, a desktop interface, and structured detection logging. It is not a driving-distraction classifier, enforcement system, or deployed real-time product.

## Project at a glance

| | |
| --- | --- |
| Context | Electrical and Computer Engineering undergraduate capstone, Tamkang University |
| Alex Lin's contribution | Led software development within a three-person team; integrated model training, inference, and application components |
| Original implementation | YOLO training and loss plotting; OpenCV recorded-video processing; bounding boxes and confidence scores; Tkinter video selection; annotated MP4 and CSV export |
| Engineering update (v0.2) | Packaged CLI, configurable training/resume/evaluation workflows, frame logs, summaries, optional scene-level events, cancellable GUI, mocked regression tests |
| Reproducible evidence | [Detection log](examples/detection_log.csv), [tests](tests/), [provenance and limitations](docs/EVIDENCE.md) |
| Current status | Source code and synthetic tests available; custom checkpoint and labeled dataset missing; real-data accuracy not independently reproduced |

## Evidence reviewers can inspect now

- The supplied CSV contains **1,882 detected boxes across 941 frames**: 941 `driver` rows and 941 `no_phone` rows. No `phone` rows appear in this sample. This is a detection output, **not** a labeled accuracy test.
- The 13 Python unit tests pass using synthetic frames and mocked model interfaces. They cover input validation, CSV output, output-directory protection, resource cleanup, CSV-only output, multiple boxes versus distinct frames, encoder/decoder failures, event boundaries, training configuration, mocked training/resume/evaluation APIs, and cancellation/failure handling.
- The historical capstone report states approximately 0.93 mAP50 and 0.65 mAP50–95. These figures have not been reproduced; the training-run configuration, dataset, raw metrics, and matching custom `best.pt` are absent. See [evidence and discrepancies](docs/EVIDENCE.md).

> [!IMPORTANT]
> The custom trained checkpoint, labeled dataset, original report, poster, loss chart, and demonstration videos are not included in the GitHub source tree. The latter documents/recordings exist in the earlier project package, not as currently published release assets. COCO pretrained weights such as `yolov8m.pt` are not the custom trained detector. Run the source with your own authorized video and trusted custom checkpoint, or train a new model first.

## System design

```mermaid
flowchart LR
    A[Authorized labeled dataset] --> B[YOLO training]
    B --> C[Custom checkpoint]
    D[Recorded video] --> E[OpenCV frame reader]
    C --> F[YOLO inference]
    E --> F
    F --> G[Annotated MP4]
    F --> H[Detection CSV]
    F --> I[Frames, run summary, optional scene events]
    J[Tkinter GUI or CLI] --> E
```

The command line and desktop UI share the same inference implementation. Model metadata supplies class labels; the original report describes driver-head and hand-state annotations, not gaze estimation or person-level tracking. Detection confidence is a model score, not proof of a traffic violation.

## Quick start

Requires Python 3.10+, pip, and an isolated environment. Tkinter is optional for CLI use and supplied by the Python installation.

```bash
git clone https://github.com/Alex-Lin20031006/Driver-Phone-Detection.git
cd Driver-Phone-Detection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
driver-phone --help
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1`. A GUI-capable Python installation can be checked with `python -m tkinter`. Dependency ranges are compatibility targets, not a lockfile for the historical training run.

### Run the tests without model weights

The test suite needs Python and PyYAML; model/video interfaces are mocked.

```bash
python -m pip install PyYAML
PYTHONPATH=src python -m unittest discover -s tests -v
```

The tests above were independently rerun against the checked-in v0.2 source (Python 3.12): **13 tests passed**. They validate software behavior, not model accuracy or hardware throughput.

### Run recorded-video inference

Supply an authorized recorded video at your own path and a trusted, compatible custom checkpoint in `models/best.pt`. The following example assumes your input file is `media/input_demo.mp4` (not included).

```bash
driver-phone detect --weights models/best.pt --source media/input_demo.mp4 --output outputs/demo-01 --device cpu
driver-phone gui --device cpu
```

Each detection run must use a new output directory. The default confidence threshold is 0.7; add `--conf`, `--iou`, or `--imgsz` to configure inference. Use `--show` for a desktop OpenCV preview (press q to stop); `--no-video` skips MP4 encoding. The GUI selects a model and video, displays progress, and supports safe cancellation; physical desktop verification is pending.

| Output | Meaning |
| --- | --- |
| `output_detected.mp4` | Annotated video without audio (unless `--no-video`) |
| `detection_log.csv` | One row per detected box with frame index, class, score, and pixel coordinates |
| `frames.csv` | Per-frame information including frames without detected boxes |
| `events.json` | Opt-in consecutive detections of an exact class label; scene-level review candidates, not tracked people or violations |
| `summary.json`, `run.json` | Run metadata, outcome, and summary; cancelled/failed runs may retain partial files |

See [application workflows](docs/APPLICATIONS.md) for details. OpenCV uses nominal source FPS, not variable-frame-rate timestamps, and may not distinguish end-of-file from decode failure.

### Train or evaluate

Use a local, authorized YOLO-format dataset with the actual `data.yaml`, split paths, and class mapping. The commands below are examples requiring your own dataset and, for resume/evaluation, appropriate trusted checkpoints.

```bash
driver-phone train --data datasets/driver-phone/data.yaml --config configs/mac_m2.json --device cpu
driver-phone resume --weights runs/detect/mac-baseline/weights/last.pt --device cpu
driver-phone evaluate --weights models/best.pt --data datasets/driver-phone/data.yaml --split test --output outputs/test-01 --device cpu
driver-phone plot --csv runs/detect/train/results.csv --output outputs/loss.png
```

Read the training command's actual output directory; Ultralytics can choose suffixed run names. It may download upstream weights if absent. Apple Silicon users may try `--device mps` and use CPU when unsupported; physical Mac/GPU performance has not been benchmarked. [Training guide →](docs/TRAINING_GUIDE.md)

## Repository map

| Path | What to review |
| --- | --- |
| [src/driver_phone_detection/](src/driver_phone_detection/) | Maintained CLI, inference, GUI, training, plotting and events |
| [tests/](tests/) | 13 mocked regression tests |
| [examples/detection_log.csv](examples/detection_log.csv) | Historical recorded-video output |
| [legacy/](legacy/) | Archived original scripts; historical paths and configuration |
| [configs/](configs/) | Historical settings and a Mac-oriented starting profile |
| [docs/EVIDENCE.md](docs/EVIDENCE.md) | Missing data/model assets, conflicting historical parameters, metrics caveats |
| [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) | Training, resume, evaluation, terminology |
| [docs/APPLICATIONS.md](docs/APPLICATIONS.md) | Available software workflows and planned extensions |
| [CHANGELOG.md](CHANGELOG.md) | Later repository engineering work, distinct from original capstone |

## Limitations and next steps

- Recover the matching model, dataset version, training logs and environment; record the exact experiment configuration.
- Evaluate a held-out split independent by driver/recording session and report per-class performance and failure cases.
- Evaluate lighting, occlusion, window reflections, and varied phones/driver positions.
- Live camera, reliable person-level tracking, alerts, Raspberry Pi/edge deployment and measured throughput are future work, not implemented results.

## Team credits and reuse

Team capstone, Department of Electrical and Computer Engineering, Tamkang University. The original report credits 柯文鵬、黃琮仁、林彥均, with advisors 衛信文、李維聰. The poster uses a different spelling of Lin's Chinese given name; original records should be checked before editing authorship. The later repository organization does not imply sole authorship.

No repository-wide license has been assigned to the team's work. Upstream packages, model weights, datasets and third-party figures retain their own terms. Verify participant permission and reuse rights before distributing recordings. 
