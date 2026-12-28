# Changelog

## Repository verification and maintenance

- Extend regression coverage for multiple boxes in one frame, frames with no detections, CSV-only output, encoder-open failure, empty input, invalid FPS, and unknown event classes.
- Reset test double state for independent resource cleanup assertions.
- Format training profiles for human review without changing their values.
- Clarify event-memory behavior and distinguish historical asset checksums from currently tracked evidence.

No production detection, training, or model behavior was changed.

## 0.2.0 — Engineering and documentation update

- Add English explanations across maintained and historical Python code.
- Add validated training profiles, reproducibility metadata, resume and held-out evaluation.
- Add per-frame logs, run/summary records and optional consecutive-class review events.
- Add CSV-only mode, NMS/image-size controls, GUI progress and cancellation.
- Document current practical workflows, training decisions and planned applications.

Real-data accuracy and deployment speed have not been re-measured. The custom checkpoint and labeled dataset remain missing.
