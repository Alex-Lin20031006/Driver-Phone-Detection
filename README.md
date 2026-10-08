# Driver Phone Detection

**A YOLO-based undergraduate capstone for detecting driver phone-use cues in recorded video.**

Developed as the *智慧手機偵測* project at the Department of Electrical and Computer Engineering, Tamkang University. This repository organizes the training scripts, desktop application and detection log. The accompanying complete ZIP also contains the supplied demonstration recordings, report and poster.

> [!IMPORTANT]
> The custom trained **`best.pt` and labeled dataset are not included**. You can review the supplied results immediately, but reproducing custom-class inference requires those assets or a new training run. The supplied `yolov8m.pt` and `yolo11n.pt` contain COCO model metadata; they are not substitutes for this project's custom checkpoint and are not redistributed here.

## Goal and current scope

The research goal is to identify visual cues associated with drivers holding phones. The implemented application processes **recorded video**, draws detected bounding boxes and class scores, and saves an annotated MP4 plus a CSV log. It is a research prototype, with no verified live traffic deployment or enforcement integration.

| Capability | Status / evidence |
|---|---|
| YOLO training and loss plotting | Implemented in the supplied scripts; reorganized into CLI commands |
| Recorded-video inference | Implemented; original log included; recording in complete ZIP |
| Tkinter file selection | Implemented; reorganized GUI selects both model and video |
| Bounding boxes, scores, MP4 and CSV export | Implemented |
| Training profiles, resume and held-out evaluation | Added in v0.2; synthetic API tests; custom model/data required |
| Frame logs, run summaries and consecutive detection events | Added in v0.2; scene-level review candidates |
| GUI progress and cancellation | Added in v0.2; physical desktop validation pending |
| Live-camera stream, alerts, person-level tracking | **planned** |
| Raspberry Pi / edge deployment | **planned**; no implementation or benchmark supplied |
| Reliable phone-use decisions across real roads | **planned** evaluation; box detections alone do not establish a violation |

## Original deliverables and availability

- [Example CSV](examples/detection_log.csv): 1,882 detection rows, with 941 `driver` and 941 `no_phone` detections. This is not an accuracy benchmark.
- The original report, poster, loss figure and demonstration videos are supplied in the accompanying complete project ZIP. Binary attachment upload to GitHub is pending; the source repository does not yet contain those files.
- Extract the complete ZIP to use the example `media/input_demo.mp4` paths, or replace them with the path to your own recorded video.

> [!NOTE]
> The report quotes approximately **0.93 mAP50** and **0.65 mAP50–95**. These are historical, report-stated values, not independently reproduced results. Raw `results.csv`, the matching checkpoint, environment versions, and test dataset are missing. See [evidence and discrepancies](docs/EVIDENCE.md).

## Architecture

```mermaid
flowchart TD
    A[Annotated YOLO dataset] --> B[YOLO training]
    B --> C[Custom best.pt]
    B --> D[Training CSV and loss plot]
    E[Recorded video] --> F[OpenCV frame reader]
    C --> G[YOLO inference]
    F --> G
    G --> H[Box and label rendering]
    H --> I[Annotated MP4]
    G --> J[Per-detection CSV]
```

The Tkinter GUI and command line share the same inference function. Model metadata supplies class names; the application does not hard-code class IDs. The report describes `Driver` (visible driver head), `phone` (hand holding a phone), and `nophone` (visible hand without a phone). Actual spelling differs in the sample log (`driver`, `no_phone`); use the dataset YAML and checkpoint as the authoritative class mapping.

## Installation

Use Python 3.10 or newer in an isolated environment; Python 3.11/3.12 is a practical starting point. The original environment was not supplied, so dependency ranges are compatibility targets rather than a historical lockfile.

```bash
# Run inside the downloaded/cloned repository directory.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
driver-phone --help
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. For the GUI, test Tkinter with `python -m tkinter`; it is supplied by the Python installation, not pip. If unavailable, use the CLI or install Python with Tcl/Tk support.

### Hardware

| Environment | Role and limitations |
|---|---|
| Desktop/laptop CPU | Default execution target; inference/training speed is not benchmarked |
| NVIDIA GPU | Original script used CUDA device `0`; report mentions an MSI laptop, but exact GPU is unknown |
| Apple Silicon Mac | `--device mps` is supported by the upstream framework; this project has not been tested on a physical Mac |
| Raspberry Pi / camera equipment | **planned** deployment; not required for recorded-video workflow |

Start with `--device cpu`. Apple Silicon users may try `--device mps`; use CPU if an operation is unsupported. Reduce `--batch` for memory limits. GPU acceleration does not guarantee real-time throughput.

## Run detection

1. Obtain your original, trusted custom `best.pt`, or train a new one below.
2. Place it in `models/best.pt` (ignored by Git).
3. Run either interface:

```bash
driver-phone detect --weights models/best.pt --source media/input_demo.mp4 --output outputs/demo-01 --device cpu
driver-phone gui --device cpu
```

The CLI defaults to confidence `0.7`. Add `--conf 0.5` to experiment, or `--show` for an OpenCV preview; press **q** in that preview to stop early. Each run needs a **new output directory**, preventing accidental overwrite. The GUI creates a timestamped directory, shows progress and supports safe cancellation; preview is available through the CLI, while the GUI saves results for later viewing.

Outputs include `output_detected.mp4`, `detection_log.csv`, `frames.csv`, `events.json`, `summary.json` and `run.json`. Add `--no-video` to skip drawing/encoding. `frames.csv` includes negative frames. Cancelled or failed runs may retain partial files; inspect `run.json`. OpenCV may not distinguish EOF from decode failure. Video export contains annotated frames **without audio**. CSV coordinates are pixel positions in the source frame. `Frame` starts at zero. One row represents one detected box; a frame with no detections has no CSV row. Confidence is a model score, not proof that an event occurred. The writer preserves the source's nominal FPS, not variable-frame-rate timestamps.

## New engineering workflows (v0.2)

```bash
driver-phone train --data datasets/driver-phone/data.yaml --config configs/mac_m2.json
driver-phone resume --weights runs/detect/mac-baseline/weights/last.pt --device mps
driver-phone evaluate --weights models/best.pt --data datasets/driver-phone/data.yaml --split test --output outputs/test-01
driver-phone detect --weights models/best.pt --source media/input_demo.mp4 --output outputs/review-01 --event-class phone --event-seconds 1.0
```

Read the [training guide](docs/TRAINING_GUIDE.md) and [practical applications](docs/APPLICATIONS.md). All maintained modules have English docstrings/comments. The underlying neural network remains Ultralytics YOLOv8; this update improves experiment management and application code.

> [!NOTE]
> Events are opt-in, consecutive scene-level detections of an exact model label. They do not track a specific person or determine a violation. Real-model validation remains pending.

## Train and plot losses

Export an authorized labeled dataset from Roboflow in YOLO format, or prepare an equivalent local dataset. No cloud credential is needed by the reorganized code. Keep the actual class IDs, names, and split paths in its `data.yaml`.

```bash
driver-phone train --data datasets/driver-phone/data.yaml --model yolov8m.pt --device cpu --batch 4
# Apple Silicon alternative:
driver-phone train --data datasets/driver-phone/data.yaml --model yolov8m.pt --device mps --batch 4
# Settings closest to the supplied script (requires an appropriate NVIDIA GPU):
driver-phone train --data datasets/driver-phone/data.yaml --model yolov8m.pt --device 0 --batch 32
```

If `yolov8m.pt` is absent, Ultralytics may download its upstream pretrained weights; internet access is then required. A COCO pretrained model initializes training, but does not already know the capstone's three custom classes. Only load checkpoints from trusted sources.

The CLI retains the supplied script's defaults: 100 epochs, image size 640, batch 32, patience 25, AdamW, learning rate 0.001, weight decay 0.0001. It changes the default device to CPU and uses the provided dataset path directly. The example batch of 4 is a memory-conscious new setting, not the historical experiment.

Training prints the actual output directory. Use that directory because Ultralytics may create `train2`, `train3`, etc.:

```bash
driver-phone plot --csv runs/detect/train/results.csv --output outputs/loss.png
driver-phone detect --weights runs/detect/train/weights/best.pt --source media/input_demo.mp4 --output outputs/new-training-demo
```

## Repository structure

| Path | Purpose |
|---|---|
| `src/driver_phone_detection/` | CLI, shared video inference, GUI, plotting |
| `legacy/` | Original scripts, with embedded API key removed; historical reference only |
| `configs/` | Mac starting profile and historical-script settings |
| `docs/TRAINING_GUIDE.md` | Training, resume, evaluation and terminology |
| `docs/APPLICATIONS.md` | Available workflows and planned extensions |
| `docs/EVIDENCE.md` | Provenance, parameter conflicts, missing reproducibility assets |
| `docs/reports/` (complete ZIP) | Original report, editable report and poster |
| `docs/assets/` (complete ZIP) | Original loss figure |
| `docs/asset_manifest.json` | Original-to-organized filenames and SHA-256 checksums |
| `examples/detection_log.csv` | Supplied detection output |
| `media/` | Video instructions; original videos in complete ZIP |
| `models/` | Instructions for supplying a custom checkpoint |
| `tests/` | Lightweight validation and mocked inference checks |
| `pyproject.toml` | Package definition and dependency ranges |

## Validation and limitations

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Tests check input/output safeguards and inference CSV/resource behavior using simulated dependencies; they do **not** establish model accuracy. Historical training, real-model inference and a physical desktop GUI cannot be verified from the supplied assets alone. No new mAP, latency, or hardware-performance claim is made. GUI error handling and CLI help can be inspected independently of training.

The report notes restricted capture conditions, including lowered windows and sensitivity to lighting/occlusion. Future evaluation should separate splits by recording session/person, not adjacent frames, to reduce leakage risk. Failure to detect a phone does not establish attentive driving.

## Roadmap

- **planned:** recover matching `best.pt`, dataset version, `args.yaml`, `results.csv`, and a dependency lockfile.
- **planned:** independent test split and per-class precision/recall/mAP, including failure examples.
- **planned:** wider lighting, windows/reflections, drivers, and mounted-phone scenarios.
- **planned:** person-associated tracking, gap-tolerant event rules and false-alarm analysis; simple scene-level events are available in v0.2.
- **planned:** camera streaming, measured throughput and edge-device optimization.

## Credits and reuse

This is a team capstone. The original report credits 柯文鵬、黃琮仁、林彥均 and advisors 衛信文、李維聰. The poster spells the third student name 林彥鈞; original documents are preserved, and the spelling should be confirmed before changing authorship. Repository organization does not imply sole authorship.

No new license has been assigned to the team's work. Upstream libraries, pretrained weights, datasets, and third-party figures retain their own terms. Credentials are excluded. Before public distribution of recordings, confirm participant permission and reuse rights.

## References

- [Ultralytics training documentation](https://docs.ultralytics.com/modes/train/) — training arguments and Apple Silicon MPS.
- [Ultralytics prediction documentation](https://docs.ultralytics.com/modes/predict/) — prediction results and confidence configuration.
- [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/).
- Original report, poster, scripts, and outputs in the complete ZIP are the primary evidence for this capstone. Upstream documentation explains the API; it does not validate the capstone's reported results.
