# Evidence, provenance and reproducibility

## What was supplied

Three Python scripts, two pretrained-model files, an input and output MP4, a detection CSV, a loss PNG, a PDF report, its editable DOCX, a poster PDF, and an unrelated OAuth client-secret JSON. The client-secret file is excluded entirely. The training script's hard-coded Roboflow key has been replaced with an environment lookup in the archived copy; the owner should rotate the original key.

The two model archives were inspected as ZIP/pickle bytecode **without executing or deserializing model objects**. Their string metadata identifies COCO and the corresponding YOLOv8m / YOLO11n architectures. No uploaded file named `best.pt`, dataset YAML, labeled dataset, raw training metrics, or environment lockfile was present. Accordingly, no supplied model is represented as the trained capstone checkpoint.

## Conflicting historical settings

| Setting | Supplied `Lab_main.py` | Report code (pp. 15–16) | Report prose (p. 16) |
|---|---|---|---|
| Base model | YOLOv8m | YOLOv8n | YOLOv8n |
| Batch | 32 | 32 | 16 |
| Patience | 25 | 50 | Not specified |
| Optimizer | AdamW | AdamW | SGD |
| Learning rate | 0.001 | 0.001 | 0.01 |
| Epochs | 100 | 100 | 100 |

The source code establishes what that script would request, not which configuration produced the figure or historical metrics. Resolve these conflicts using the original run's `args.yaml`, `results.csv`, checkpoint and environment. The report's summary of the loss as only “Cross Entropy” does not describe the supplied figure's box/classification/DFL components. Decreasing loss alone cannot prove absence of overfitting.

The original download uses Roboflow workspace `test-khc5f`, project `cellphone-detector-drivers-2-fjxu3`, version 3, but then reads a different hard-coded folder `cellphone-detector-drivers-6`. The reorganized training command requires the actual local `data.yaml`, removing this mismatch rather than guessing a dataset location. Dataset availability and permission have not been independently verified.

## Historical asset inventory

The [asset manifest](asset_manifest.json) preserves the original filenames, expected repository paths and recorded source-package checksums. `git_tracked` identifies whether each item is present in the current source tree; `repository_sha256` records the actual tracked bytes where available. Only the sample CSV is currently tracked. Its repository checksum differs from the recorded source-package checksum; the reason for the byte-level discrepancy has not been established. The current CSV was independently decoded and counted: 1,882 rows across 941 distinct frame IDs. No source recording or historical artifact was altered during this review.

## Historical outputs

- Report-stated mAP50 ≈ 0.93 and mAP50–95 ≈ 0.65 are not independently reproduced. Do not label them accuracy or a verified held-out-test result.
- CSV: 1,882 rows; `driver`: 941 and `no_phone`: 941. No `phone` rows in this particular sample. This does not establish performance on phone-positive scenes.
- Report describes approximately 70/20/10 train/validation/test splits; the original split files were not supplied for auditing.
- Report: driver-head and hand-state annotations, not a dedicated steering-wheel or gaze estimator. No temporal association, alerting, violation classification, or external notification code is present.
- Report describes an MSI/NVIDIA training laptop without enough detail to reproduce the hardware environment.

## Organization changes

Original scripts remain under `legacy/`, apart from removal of the embedded key. They retain historical path assumptions and import-time behavior and are not the recommended entry points. New code provides explicit commands, user-selected checkpoint/video paths, CPU default, configurable compute device, checked video I/O, stable class colors, resource cleanup, overwrite protection, and a GUI worker to keep the Tk event loop responsive. It does not trigger training while loading inference code.

The new CLI trains explicitly and prints the actual run directory. Its output videos omit audio, as did the original OpenCV implementation. The GUI uses the shared inference engine without OpenCV preview; use CLI `--show` for a live preview on a desktop.

## Next evidence needed

Recover the matching custom weights, labeled data with class mapping and permissions, session-aware split manifest, original training outputs and dependency versions. Then run end-to-end inference, GUI checks on the target Mac/Windows system, and a fresh independent evaluation. Preserve unsuccessful cases as well as attractive demo frames.

## v0.2 engineering additions

English comments/docstrings, configurable training, reproducibility records, resume, held-out evaluation, frame logs, scene-level review events, CSV-only mode, and GUI progress/cancellation were added during repository engineering. Synthetic tests exercise application logic and mocked library interfaces; they do not establish real-model accuracy, hardware throughput or physical desktop behavior. Historical files also received explanatory comments.
