"""YAML experiment configuration with single-level inheritance (`inherit: base.yaml`)."""
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path, overrides=None):
    path = Path(path)
    if not path.is_absolute() and not path.is_file():
        path = REPO_ROOT / path
    config = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    parent = config.pop('inherit', None)
    if parent:
        base = load_config(path.parent / parent)
        base_train = base.get('train', {})
        base.update({k: v for k, v in config.items() if k != 'train'})
        base['train'] = {**base_train, **config.get('train', {})}
        config = base
    for key, value in (overrides or {}).items():
        if value is None:
            continue
        section, _, name = key.rpartition('.')
        target = config.setdefault(section, {}) if section else config
        target[name] = value
    return config


def resolve_path(value):
    """Resolve a config path relative to the repository root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path
