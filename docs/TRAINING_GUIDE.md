# Training, evaluation and reproducibility

The package wraps Ultralytics YOLOv8; it does not replace the neural-network architecture. New settings are experiment controls, not proof of improved accuracy. The custom `best.pt` and labeled dataset are still required.

## Terms and decisions

| Term | Meaning | Practical decision |
|---|---|---|
| Epoch | One pass over the training data | Set a maximum; early stopping can end sooner |
| Batch | Images processed together | Reduce when memory is insufficient |
| Image size | Requested model input resolution | Higher resolution costs more and may help small objects; measure it |
| Learning rate | Parameter-update step size | Compare controlled validation runs |
| Weight decay | Parameter regularization | Record it with the optimizer |
| Patience | Epochs without monitored improvement before stopping | Avoid stopping too early on a noisy small dataset |
| Seed | Starting value for random generation | Helps compare runs; cannot guarantee identical results across devices |
| MPS | PyTorch's Apple GPU backend | Try on Apple Silicon; CPU is the fallback |
| NMS IoU | Box-overlap threshold for removing redundant predictions | Different from the ground-truth matching threshold used by mAP |
| mAP50–95 | Detection average precision across several matching IoUs | Not the percentage of correctly classified video frames |

## 1. Export and audit the data

Use a local YOLO detection YAML with `train`, `val`, `names`, and `test` for final evaluation. Prefer an absolute dataset root. Keep the real class-ID order from your annotations; never guess it from the example CSV. The preflight checks keys and class metadata. Ultralytics validates image/label loading. Annotation correctness, duplicate images, and split leakage still need review. Dataset download directives are rejected.

Split by recording session/person/vehicle where possible. Adjacent frames from the same recording should not appear in both training and test data. Preserve the dataset version and split manifest. Include negative scenes, lighting changes, occlusions, passengers and mounted phones where relevant.

## 2. Start with a small Mac baseline

```bash
driver-phone train --data /absolute/path/to/data.yaml --config configs/mac_m2.json
# CPU fallback:
driver-phone train --data /absolute/path/to/data.yaml --config configs/mac_m2.json --device cpu
```

The Mac profile uses YOLOv8n, batch 4, workers 0, and no RAM caching. It is a memory-conscious starting point, **not a benchmarked M2 configuration**. Reduce batch to 2 if necessary. The historical script profile uses YOLOv8m and its recorded hyperparameters; report/script discrepancies remain in EVIDENCE.md.

Settings merge in this order: defaults → JSON profile → explicit CLI flags. Unknown keys fail early. Flags include `--epochs`, `--batch`, `--imgsz`, `--optimizer`, `--lr0`, `--weight-decay`, `--seed`, `--workers`, `--patience`, `--close-mosaic`, `--cache/--no-cache`, and `--deterministic/--no-deterministic`. Close-mosaic disables that augmentation near the end of training. Optimizer `auto` may choose its own optimizer/rate upstream; prefer explicit settings for controlled comparisons.

## 3. Compare measured experiments

Change one variable at a time where memory allows, give each run a descriptive name, and compare on validation data. If changing batch as well as model size, report both changes. Do not tune repeatedly against the final test set.

Ultralytics may increment `train` to `train2`; use the actual output directory printed by the command. Preserve `args.yaml`, `results.csv`, plots, `weights/best.pt` and `weights/last.pt`. After successful training, `experiment.json` adds requested settings, class names, package/platform versions, and the YAML hash. That hash does not cover all dataset images/labels. This metadata is an audit trail, not a locked environment.

## 4. Resume an interrupted run

```bash
driver-phone resume --weights runs/detect/mac-baseline/weights/last.pt --device mps
```

Resume uses the checkpoint's saved training state and adds `resume_environment.json`. Keep its dataset available. A completed run may not be resumable; use a new experiment for intentional setting changes.

## 5. Validate and test

```bash
driver-phone evaluate --weights models/best.pt --data /absolute/path/to/data.yaml --split val --output outputs/val-01
driver-phone evaluate --weights models/best.pt --data /absolute/path/to/data.yaml --split test --output outputs/test-01
```

The evaluation command checks the class-name order, calls upstream validation, writes aggregate `metrics.json`, and requests upstream plots under `validation/`. Its threshold is 0.001 to retain candidates for precision-recall calculations; the video demo threshold is 0.7. Changing a demo threshold is not a model-training improvement. Inspect per-class plots and failure examples as well as aggregate scores.

## References

- [Ultralytics train](https://docs.ultralytics.com/modes/train/): arguments, resume and MPS.
- [Ultralytics validation](https://docs.ultralytics.com/modes/val/): splits and detection metrics.
- [Ultralytics configuration](https://docs.ultralytics.com/usage/cfg/): runtime and training options.

Current upstream examples may use newer model families; this project retains the capstone's YOLOv8 workflow. No new real-data metric is claimed.
