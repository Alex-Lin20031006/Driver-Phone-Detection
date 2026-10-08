"""Consecutive scene-level detections become review candidates, not violations."""
import math


class EventAccumulator:
    """Count each frame once, regardless of how many matching boxes it contains.

    One negative frame ends the run. End frames/times are exclusive. This rule
    does not track people, bridge missed detections, or identify phone operation.
    """
    def __init__(self, fps, minimum_seconds):
        if not all(math.isfinite(v) and v > 0 for v in (fps, minimum_seconds)):
            raise ValueError('FPS and event duration must be finite and positive.')
        self.fps = fps
        self.minimum = math.ceil(fps * minimum_seconds)
        self.start, self.last, self.peak = None, -1, 0.0
        self.events = []

    def update(self, frame, score):
        """Call once per consecutive frame; None means no matching detection."""
        if frame != self.last + 1:
            raise ValueError('Frame numbers must start at zero and be consecutive.')
        if score is None:
            self._close(frame)
        else:
            if self.start is None:
                self.start = frame
            self.peak = max(self.peak, score)
        self.last = frame

    def _close(self, end):
        """Save only runs that meet the minimum duration."""
        if self.start is not None and end - self.start >= self.minimum:
            self.events.append({'start_frame': self.start, 'end_frame_exclusive': end,
                'start_seconds': self.start / self.fps, 'end_seconds_exclusive': end / self.fps,
                'duration_seconds': (end - self.start) / self.fps, 'peak_confidence': self.peak})
        self.start, self.peak = None, 0.0

    def finish(self):
        """Flush a run ending at EOF/cancellation; repeated calls are safe."""
        self._close(self.last + 1)
        return self.events
