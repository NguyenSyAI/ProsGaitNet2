"""Shared helpers for the command-line scripts (path setup, data loading, checkpoint locations)."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.ids import USER_ALIASES, resolve_user, short_user  # noqa: E402


def parse_users(values, config):
    """`all` or a list of T01/T02/T03 -> code identifiers (target_data1..3)."""
    if not values or values == ['all']:
        values = config.get('held_out_users', list(USER_ALIASES))
    return [resolve_user(v) for v in values]


def parse_seeds(values, config):
    return [int(s) for s in (values or config.get('seeds', [42]))]


def experiment_dir(config, name=None):
    return resolve_path(config.get('output_root', 'checkpoints')) / (name or config['name'])


def fold_dir(config, seed, user=None, name=None):
    base = experiment_dir(config, name) / f'seed_{seed}'
    return base / ('source_pretrain' if user is None else f'held_out_{short_user(user)}')


def budget_dir(config, arm, budget, seed, user):
    return (resolve_path(config.get('output_root', 'checkpoints')) / f"{config['name']}_{budget:03d}pct" / arm
            / f'seed_{seed}' / f'held_out_{short_user(user)}')


def load_data(config, override=None):
    from src.datasets import load_study_data

    path = resolve_path(override or config['data']['prepared'])
    if not path.exists():
        raise SystemExit(f'Prepared data not found: {path}\nRun scripts/download_data.py or scripts/prepare_data.py first '
                         '(see docs/dataset.md).')
    return load_study_data(path, split_seed=config['data'].get('split_seed', 42))
