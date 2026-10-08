"""Synthetic regression checks; these tests do not measure model accuracy."""
import json
import tempfile
import unittest
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from driver_phone_detection.events import EventAccumulator
from driver_phone_detection.training import load_config, check_data_yaml, train, evaluate, resume
from driver_phone_detection.detection import detect
from test_detection import FakeCapture, FakeModel


class WorkflowTests(unittest.TestCase):
    def test_event_boundaries(self):
        acc = EventAccumulator(2, 1)
        for i, score in enumerate([0.8, None, 0.7, 0.9, None, 0.8, 0.85]):
            acc.update(i, score)
        result = acc.finish()
        self.assertEqual([(e['start_frame'], e['end_frame_exclusive']) for e in result], [(2, 4), (5, 7)])
        self.assertEqual(result[0]['duration_seconds'], 1)
        self.assertEqual(acc.finish(), result)

    def test_event_validation(self):
        with self.assertRaises(ValueError):
            EventAccumulator(30, float('nan'))
        with self.assertRaises(ValueError):
            EventAccumulator(30, 1).update(2, 0.9)

    def test_config_precedence(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'config.json'
            p.write_text('{"batch":4,"device":"mps"}')
            c = load_config(p, batch=2, device=None)
            self.assertEqual((c.batch, c.device, c.epochs), (2, 'mps', 100))
            p.write_text('{"epohcs":20}')
            with self.assertRaises(ValueError):
                load_config(p)
            with self.assertRaises(ValueError):
                load_config(batch=0)

    def test_dataset_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / 'data.yaml'
            p.write_text('train: images\nval: images\nnames: [driver, phone]\nnc: 2\n')
            self.assertEqual(check_data_yaml(p)[1], ['driver', 'phone'])
            with self.assertRaises(ValueError):
                check_data_yaml(p, 'test')
            p.write_text('train: images\nval: images\nnames: {1: phone}\n')
            with self.assertRaises(ValueError):
                check_data_yaml(p)
            p.write_text('train: images\nval: images\nnames: [phone]\ndownload: echo untrusted\n')
            with self.assertRaises(ValueError):
                check_data_yaml(p)

    def test_train_resume_evaluate_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data, weights = root / 'data.yaml', root / 'last.pt'
            data.write_text('train: images\nval: images\ntest: images\nnames: [phone]\n')
            weights.write_bytes(b'synthetic')
            calls = []
            class Model:
                names = {0: 'phone'}
                def __init__(self, path):
                    self.trainer = SimpleNamespace(save_dir=root)
                def train(self, **kwargs):
                    calls.append(kwargs)
                def val(self, **kwargs):
                    calls.append(kwargs)
                    return SimpleNamespace(results_dict={'metrics/mAP50(B)': 0.25})
            with patch.dict('sys.modules', {'ultralytics': SimpleNamespace(YOLO=Model)}):
                train(data, load_config(batch=2, seed=7))
                self.assertEqual(calls[-1]['seed'], 7)
                self.assertTrue((root / 'experiment.json').exists())
                resume(weights)
                self.assertEqual(calls[-1], {'resume': True, 'device': 'cpu'})
                evaluate(weights, data, root / 'eval')
                self.assertEqual(calls[-1]['split'], 'test')
                self.assertEqual(calls[-1]['conf'], 0.001)
                self.assertEqual(json.loads((root / 'eval/metrics.json').read_text())['metrics']['metrics/mAP50(B)'], 0.25)
                with self.assertRaises(FileExistsError):
                    evaluate(weights, data, root / 'eval')

    def test_cancel_and_failure_cleanup(self):
        cv2 = SimpleNamespace(VideoCapture=FakeCapture, CAP_PROP_FRAME_WIDTH=1,
                              CAP_PROP_FRAME_HEIGHT=2, CAP_PROP_FPS=3, CAP_PROP_FRAME_COUNT=4)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            weights, source = root / 'best.pt', root / 'video.mp4'
            weights.touch()
            source.touch()
            stop = Event()
            stop.set()
            with patch.dict('sys.modules', {'cv2': cv2, 'ultralytics': SimpleNamespace(YOLO=FakeModel)}):
                result = detect(weights, source, root / 'cancelled', save_video=False, stop_event=stop)
            self.assertEqual((result['status'], result['frames'], result['video']), ('cancelled', 0, None))
            class FailingModel(FakeModel):
                def predict(self, *args, **kwargs):
                    raise RuntimeError('Synthetic failure')
            FakeCapture.released = False
            with patch.dict('sys.modules', {'cv2': cv2, 'ultralytics': SimpleNamespace(YOLO=FailingModel)}):
                with self.assertRaises(RuntimeError):
                    detect(weights, source, root / 'failed', save_video=False)
            self.assertTrue(FakeCapture.released)
            self.assertEqual(json.loads((root / 'failed/run.json').read_text())['status'], 'failed')
