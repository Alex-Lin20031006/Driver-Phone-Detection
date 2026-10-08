# Practical applications and future extensions

This research prototype exports visual evidence for human review. It does not establish identity, attention, legal violations, or crash risk. New v0.2 engineering features have synthetic tests, but have not been validated with the missing capstone checkpoint.

## Workflows available in the code

| Use case | Inputs and output | Practical value | Limitation |
|---|---|---|---|
| Offline video review | Custom weights + recording → annotated MP4 and box CSV | Inspect where the model succeeds or fails | Capture conditions and data determine performance |
| Review-event triage | Exact event class + minimum duration → events.json | Jump to sustained detections | Scene-level presence, without person association |
| Error analysis | Original video + frame/box records | Find difficult cases for subsequent annotation | No automatic relabeling is implemented |
| Controlled training experiments | Local labeled dataset + JSON profile → run artifacts | Compare documented settings and model sizes | Fixed seeds do not guarantee device-independent equivalence |
| Held-out assessment | Matching weights + val/test split → metrics and plots | Report performance on a specified dataset | Split independence must be established separately |
| Desktop demonstration | GUI file selection → timestamped outputs | Show the pipeline with progress and Stop | Live-camera support is not implemented |

## Example: reviewing a controlled recording

```bash
driver-phone detect --weights models/best.pt --source media/input_demo.mp4 --output outputs/review-01 --event-class phone --event-seconds 1.0
```

1. Check `run.json`: checkpoint hash, settings, environment and run status.
2. Read event start/end times in `events.json` and compare original/annotated frames.
3. Record whether each candidate is correct and why false detections occurred.
4. Use `frames.csv` to include frames with zero detections; the box CSV cannot represent them.
5. Keep human labels separate from model predictions.

At 30 FPS, a 1-second event needs 30 consecutive positive frames. A single missing detection ends the run; two 0.6-second runs separated by a negative frame do not become a 1.2-second event. End frames/times are exclusive. Times are based on nominal FPS and can be approximate for variable-frame-rate recordings. Multiple matching boxes count once per frame.

> [!NOTE]
> A candidate may combine detections of different people. Mounted phones, passengers, missed detections and occlusion can mislead this simple rule. Confidence is a model score, not a probability that a driver violated a rule.

For logs without rendering/encoding overhead:

```bash
driver-phone detect --weights models/best.pt --source my_recording.mp4 --output outputs/logs-01 --no-video
```

Every decoded frame is still inferred. Reported processing FPS includes application overhead and is not a standardized model benchmark. Multiple-video batch orchestration is **planned**.

## Planned extensions

| Planned feature | Engineering work | Evidence needed |
|---|---|---|
| Camera/RTSP input | Reconnection, bounded queues, capture timestamps | Long-run reliability and measured latency |
| Driver/hand association | Tracking identities and spatial relationships | Multi-person tests and identity-switch analysis |
| Stable temporal events | Gap tolerance, hysteresis and onset/offset rules | Labeled events, event precision/recall and false alerts/hour |
| Review dashboard | Searchable clips and reviewer decisions | User testing and review procedures |
| Raspberry Pi deployment | Export/runtime and model-size trade-offs | Actual board FPS, power, heat and accuracy measurements |
| Mounted-phone distinction | Broader data and new labeling rules | Held-out navigation/passenger cases |
| Alerts/integration | Debouncing, failure states and user controls | False-alarm and reliability assessment |
| Privacy controls | Retention, access controls and de-identification where needed | Actual deployment requirements |

For a practical report, state the capture viewpoint, conditions, checkpoint identity, split policy, class-specific errors, aggregate metrics, and hardware. mAP is not an event-level false-alarm rate. No crash reduction or enforcement effectiveness has been measured.
