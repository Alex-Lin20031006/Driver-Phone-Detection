"""Explicit train/resume/evaluate workflows around Ultralytics' model API."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import json
import math
from .common import require_file, sha256, environment, write_json


@dataclass
class TrainConfig:
    """Starting settings, not an accuracy guarantee; use the Mac profile for M2."""
    model: str = 'yolov8m.pt'
    epochs: int = 100
    batch: int = 32
    imgsz: int = 640
    patience: int = 25
    optimizer: str = 'AdamW'
    lr0: float = 0.001
    weight_decay: float = 0.0001
    seed: int = 42
    deterministic: bool = True
    workers: int = 0
    device: str = 'cpu'
    cache: bool = False
    close_mosaic: int = 10
    project: str = 'runs/detect'
    name: str = 'train'

    def validate(self):
        """Reject typos and invalid runs before model loading or downloads."""
        for key in ('epochs', 'batch', 'imgsz', 'patience', 'workers', 'seed', 'close_mosaic'):
            value = getattr(self, key)
            minimum = 1 if key in ('epochs', 'batch', 'imgsz') else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f'{key} must be an integer >= {minimum}.')
        for key in ('lr0', 'weight_decay'):
            value = getattr(self, key)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be finite and nonnegative.')
        if self.lr0 == 0:
            raise ValueError('lr0 must be greater than zero.')
        if self.optimizer not in ('AdamW', 'Adam', 'SGD', 'auto'):
            raise ValueError('Supported optimizers: AdamW, Adam, SGD, auto.')
        for key in ('deterministic', 'cache'):
            if type(getattr(self, key)) is not bool:
                raise ValueError(f'{key} must be a JSON boolean.')
        for key in ('model', 'device', 'project', 'name'):
            if not isinstance(getattr(self, key), str) or not getattr(self, key).strip():
                raise ValueError(f'{key} must be a nonempty string.')
        if Path(self.name).name != self.name or self.name in ('.', '..'):
            raise ValueError('Run name must be a single directory name.')


def load_config(path=None, **overrides):
    """Merge defaults < JSON profile < CLI flags; reject unknown field names."""
    values = json.loads(require_file(path).read_text()) if path else {}
    if not isinstance(values, dict):
        raise ValueError('Training config must be a JSON object.')
    values.update({k: v for k, v in overrides.items() if v is not None})
    unknown = set(values) - {f.name for f in fields(TrainConfig)}
    if unknown:
        raise ValueError(f'Unknown training settings: {sorted(unknown)}')
    config = TrainConfig(**values)
    config.validate()
    return config


def check_data_yaml(path, split='train'):
    """Check local YOLO metadata; image/label validation remains upstream.

    This checks class order and keys, not annotation correctness or data leakage.
    No download command from a dataset file is allowed to execute here.
    """
    import yaml
    path = require_file(path)
    try:
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
    except yaml.YAMLError as exc:
        raise ValueError('Invalid dataset YAML.') from exc
    if not isinstance(data, dict) or data.get('download'):
        raise ValueError('Use a local dataset YAML mapping without a download directive.')
    for key in (('train', 'val') if split == 'train' else (split,)):
        if not isinstance(data.get(key), (str, list)) or not data[key]:
            raise ValueError(f'Dataset needs a nonempty {key} path.')
    names = data.get('names')
    if isinstance(names, dict):
        if set(names) != set(range(len(names))):
            raise ValueError('Class IDs must be contiguous integers starting at zero.')
        names = [names[i] for i in range(len(names))]
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError('Dataset names must list nonempty strings.')
    if len(set(names)) != len(names) or ('nc' in data and data['nc'] != len(names)):
        raise ValueError('Class names must be unique and consistent with nc.')
    return path, names


def train(data, config):
    """Start a new experiment and record provenance after successful training."""
    config.validate()
    data, names = check_data_yaml(data)
    from ultralytics import YOLO
    settings = asdict(config)
    model = YOLO(settings.pop('model'))
    model.train(data=str(data), **settings, exist_ok=False)
    # Ultralytics may use train2/train3; read the actual allocated directory.
    output = Path(model.trainer.save_dir)
    write_json(output / 'experiment.json', {'requested_config': asdict(config),
        'dataset_yaml': str(data), 'dataset_yaml_sha256': sha256(data),
        'class_names': names, 'environment': environment(),
        'note': 'The YAML hash does not fingerprint all images/labels; archive the dataset separately.'})
    return str(output)


def resume(weights, device='cpu'):
    """Resume an interrupted last.pt with its saved optimizer/training settings."""
    weights = require_file(weights)
    from ultralytics import YOLO
    model = YOLO(str(weights))
    model.train(resume=True, device=device)
    output = Path(model.trainer.save_dir)
    write_json(output / 'resume_environment.json', {'checkpoint': str(weights),
        'device': device, 'environment': environment()})
    return str(output)


def evaluate(weights, data, output, split='test', device='cpu', imgsz=640, batch=4):
    """Evaluate a stated held-out split, exporting aggregate detection metrics."""
    if split not in ('val', 'test') or min(imgsz, batch) <= 0:
        raise ValueError('Use val/test and positive imgsz/batch.')
    weights = require_file(weights)
    data, names = check_data_yaml(data, split)
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    from ultralytics import YOLO
    model = YOLO(str(weights))
    # Equal names in a different order still represent incompatible label IDs.
    if [model.names[i] for i in range(len(model.names))] != names:
        raise ValueError('Checkpoint class names/order differ from the dataset.')
    output.mkdir(parents=True, exist_ok=False)
    metrics = model.val(data=str(data), split=split, device=device, imgsz=imgsz,
        batch=batch, workers=0, conf=0.001, plots=True,
        project=str(output), name='validation', exist_ok=False)
    write_json(output / 'metrics.json', {'split': split, 'class_names': names,
        'weights_sha256': sha256(weights), 'dataset_yaml_sha256': sha256(data),
        'metrics': {k: float(v) for k, v in metrics.results_dict.items()},
        'environment': environment(),
        'settings': {'imgsz': imgsz, 'batch': batch, 'device': device, 'conf': 0.001}})
    return str(output)
