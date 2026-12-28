"""Regression tests for video inference using synthetic model and decoder interfaces."""
import csv
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from driver_phone_detection.detection import HEADER, detect


class FakeCapture:
    released = False

    def __init__(self, unused):
        type(self).released = False
        self.frames = [object(), object()]

    def isOpened(self):
        return True

    def get(self, prop):
        return {1: 640, 2: 480, 3: 25, 4: 2}[prop]

    def read(self):
        return (True, self.frames.pop(0)) if self.frames else (False, None)

    def release(self):
        type(self).released = True


class FakeWriter:
    released = False
    count = 0

    def __init__(self, *args):
        type(self).released = False
        type(self).count = 0

    def isOpened(self):
        return True

    def write(self, frame):
        type(self).count += 1

    def release(self):
        type(self).released = True


class Scalar:
    def __init__(self, value):
        self.value = value

    def __getitem__(self, index):
        return self.value


class Box:
    cls = Scalar(1)
    conf = Scalar(0.82)
    xyxy = Scalar([3, 4, 12, 17])


class FakeModel:
    names = {1: "phone"}
    def __init__(self, path):
        pass

    def predict(self, frame, **kwargs):
        return [types.SimpleNamespace(boxes=[Box()], names={1: "phone"})]


class DetectionTests(unittest.TestCase):
    def test_missing_checkpoint_and_bad_confidence(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "video.mp4"
            source.touch()
            with self.assertRaises(FileNotFoundError):
                detect(Path(temp) / "missing.pt", source, Path(temp) / "out")
            weights = Path(temp) / "best.pt"
            weights.touch()
            with self.assertRaises(ValueError):
                detect(weights, source, Path(temp) / "out", conf=1.01)

    def test_csv_rows_and_resource_cleanup(self):
        cv2 = types.SimpleNamespace(
            VideoCapture=FakeCapture, VideoWriter=FakeWriter,
            CAP_PROP_FRAME_WIDTH=1, CAP_PROP_FRAME_HEIGHT=2, CAP_PROP_FPS=3, CAP_PROP_FRAME_COUNT=4,
            VideoWriter_fourcc=lambda *args: 1, rectangle=lambda *args: None,
            putText=lambda *args: None, FONT_HERSHEY_SIMPLEX=1,
        )
        ultralytics = types.SimpleNamespace(YOLO=FakeModel)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights, source = root / "best.pt", root / "video.mp4"
            weights.touch()
            source.touch()
            FakeWriter.count = 0
            with patch.dict(sys.modules, {"cv2": cv2, "ultralytics": ultralytics}):
                result = detect(weights, source, root / "out", event_class="phone", event_seconds=0.08)
            with Path(result["csv"]).open(newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows, [HEADER,
                                    ["0", "phone", "0.82", "3", "4", "12", "17"],
                                    ["1", "phone", "0.82", "3", "4", "12", "17"]])
            self.assertEqual(result["event_count"], 1)
            self.assertEqual(result["frames_with_class"], {"phone": 2})
            self.assertEqual(FakeWriter.count, 2)
            self.assertTrue(FakeCapture.released)
            self.assertTrue(FakeWriter.released)
            with patch.dict(sys.modules, {"cv2": cv2, "ultralytics": ultralytics}):
                with self.assertRaises(FileExistsError):
                    detect(weights, source, root / "out")


if __name__ == "__main__":
    unittest.main()
