"""Dependency-light path, fingerprint and experiment-metadata helpers."""
import hashlib
import json
import platform
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path


def require_file(value):
    """Fail early on missing inputs, before allocating a model or GPU memory."""
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    return path


def sha256(path):
    """Fingerprint large checkpoints without reading the whole file into RAM."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def environment():
    """Record versions; a seed alone does not guarantee identical GPU results."""
    packages = {}
    for name in ('ultralytics', 'torch', 'opencv-python', 'PyYAML'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = 'not installed'
    return {'python': platform.python_version(), 'platform': platform.platform(), 'packages': packages}


def write_json(path, data):
    """Write strict JSON, rejecting non-finite metrics instead of hiding them."""
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
