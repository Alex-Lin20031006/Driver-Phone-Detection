"""Output and cleanup contracts; no checkpoint, GPU or recorded video is needed."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from driver_phone_detection.detection import HEADER, detect
from test_detection import Box, FakeCapture, FakeModel, FakeWriter, Scalar


def fake_cv2(capture=FakeCapture, writer=FakeWriter):
    return SimpleNamespace(
        VideoCapture=capture,
        VideoWriter=writer,
        CAP_PROP_FRAME_WIDTH=1,
        CAP_PROP_FRAME_HEIGHT=2,
        CAP_PROP_FPS=3,
        CAP_PROP_FRAME_COUNT=4,
        VideoWriter_fourcc=lambda *args: 1,
        rectangle=lambda *args: None,
        putText=lambda *args: None,
        FONT_HERSHEY_SIMPLEX=1,
    )


class DetectionContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.weights = self.root / "synthetic.pt"
        self.source = self.root / "synthetic.mp4"
        self.output = self.root / "output"
        self.weights.touch()
        self.source.touch()

    def run_detection(self, cv2, model=FakeModel, **kwargs):
        with patch.dict(sys.modules, {"cv2": cv2, "ultralytics": SimpleNamespace(YOLO=model)}):
            return detect(self.weights, self.source, self.output, **kwargs)

    def read_json(self, name):
        return json.loads((self.output / name).read_text(encoding="utf-8"))

    def test_csv_only_counts_boxes_separately_from_frames(self):
        class DuplicateThenEmptyModel(FakeModel):
            def __init__(self, path):
                super().__init__(path)
                self.calls = 0

            def predict(self, frame, **kwargs):
                self.calls += 1
                second_box = SimpleNamespace(
                    cls=Scalar(1), conf=Scalar(0.91), xyxy=Scalar([4, 5, 13, 18])
                )
                boxes = [Box(), second_box] if self.calls == 1 else []
                return [SimpleNamespace(boxes=boxes, names=self.names)]

        cv2 = fake_cv2()
        # CSV-only processing must not call drawing or encoder interfaces.
        del cv2.VideoWriter, cv2.rectangle, cv2.putText
        result = self.run_detection(
            cv2, DuplicateThenEmptyModel, save_video=False,
            event_class="phone", event_seconds=0.04,
        )

        self.assertEqual(result["box_counts"], {"phone": 2})
        self.assertEqual(result["frames_with_class"], {"phone": 1})
        self.assertIsNone(result["video"])
        self.assertFalse((self.output / "output_detected.mp4").exists())
        self.assertEqual(result["frames"], 2)
        with (self.output / "detection_log.csv").open(newline="") as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[0], HEADER)
        self.assertEqual(rows[1][0:3], ["0", "phone", "0.82"])
        self.assertEqual(rows[2][0:3], ["0", "phone", "0.91"])
        with (self.output / "frames.csv").open(newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [
                {"frame": "0", "timestamp_seconds": "0.000000",
                 "detection_count": "2", "event_class_present": "1"},
                {"frame": "1", "timestamp_seconds": "0.040000",
                 "detection_count": "0", "event_class_present": "0"},
            ])
        event = self.read_json("events.json")["events"][0]
        self.assertEqual((event["start_frame"], event["end_frame_exclusive"]), (0, 1))
        self.assertEqual(event["peak_confidence"], 0.91)
        self.assertEqual(self.read_json("run.json")["processed_frames"], 2)
        self.assertTrue(FakeCapture.released)

    def test_encoder_open_failure_releases_resources_and_marks_run_failed(self):
        class FailingWriter(FakeWriter):
            def isOpened(self):
                return False

        with self.assertRaisesRegex(RuntimeError, "Cannot create MP4"):
            self.run_detection(fake_cv2(writer=FailingWriter))
        self.assertTrue(FakeCapture.released)
        self.assertTrue(FailingWriter.released)
        self.assertEqual(self.read_json("run.json")["status"], "failed")
        self.assertFalse((self.output / "summary.json").exists())

    def test_empty_video_marks_failed_without_success_summary(self):
        class EmptyCapture(FakeCapture):
            def read(self):
                return False, None

        with self.assertRaisesRegex(ValueError, "No frames"):
            self.run_detection(fake_cv2(capture=EmptyCapture), save_video=False)
        self.assertTrue(EmptyCapture.released)
        self.assertEqual(self.read_json("run.json")["status"], "failed")
        self.assertEqual(self.read_json("run.json")["processed_frames"], 0)
        self.assertFalse((self.output / "summary.json").exists())

    def test_invalid_fps_fails_before_output_creation(self):
        class BadCapture(FakeCapture):
            def get(self, prop):
                return 0 if prop == 3 else super().get(prop)

        with self.assertRaisesRegex(ValueError, "Invalid video dimensions or FPS"):
            self.run_detection(fake_cv2(capture=BadCapture))
        self.assertTrue(BadCapture.released)
        self.assertFalse(self.output.exists())

    def test_unknown_event_class_fails_before_output_creation(self):
        with self.assertRaisesRegex(ValueError, "Unknown event class"):
            self.run_detection(fake_cv2(), event_class="missing", save_video=False)
        self.assertFalse(self.output.exists())
