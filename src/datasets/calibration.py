"""Personalization prefixes: one 10-s walk, or one 10-s walk per prosthesis-speed profile (90 s).

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import hashlib
import io
import json
import random
import time
import zipfile
from copy import copy
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from src.datasets.budgets import _publication_budget_calibration
from src.datasets.records import read_manifest
from src.datasets.windows import ForecastWindowsV31
from src.utils.constants import INPUT_SAMPLES_V31


# Source: ProsGaitNet_S1_Run09_Own_User_AdaBN_10s_90s.ipynb, Cell 5, `publication_calibration_coverage` (verbatim)
def publication_calibration_coverage(data, users):
    """Reserve one 10-s prefix per device and speed, and keep raw setup IMUs."""
    manifest = read_manifest(data['archive_path'])  # [ProsGaitNet2] ZIP or folder
    metadata = {
        row['recording_id']: (row['device_condition'], row['metadata']['speed'])
        for row in manifest['recordings'] if row['domain'] == 'target'
    }
    sample_rate = manifest['sampling_rate_hz']
    prefix_samples = 10 * sample_rate
    records = data['target']
    coverage = {}

    for user in users:
        fold = data['folds'][user]
        names = list(fold['test'])
        profile_first = {}
        for name in sorted(names):
            profile_first.setdefault(metadata[name], name)
        devices = {device for device, _ in profile_first}
        expected = {(device, speed) for device in devices for speed in ('fast', 'normal', 'slow')}
        if len(devices) != 3 or set(profile_first) != expected:
            raise ValueError(f'{user} needs all nine device–speed profiles.')

        profiles = {name: profile for profile, name in profile_first.items()}
        prefixes = {name: prefix_samples if name in profiles else 0 for name in names}
        if any(len(records[name]['time_ms']) < prefixes[name] for name in names):
            raise ValueError(f'{user} needs a full 10-s prefix in every device–speed profile.')
        if (sum(fold['prefix'].values()) != prefix_samples
                or any(not 0 <= reserved <= prefixes[name] for name, reserved in fold['prefix'].items())):
            raise ValueError(f'The original 10-s setup is outside the pooled setup for {user}.')

        raw_10, audit_10 = _publication_budget_calibration(records, fold)
        raw_90, audit_90 = _publication_budget_calibration(records, dict(test=names, prefix=prefixes))
        if any(row['valid_windows'] == 0 for row in audit_90):
            raise ValueError(f'A profile supplies no usable setup IMUs for {user}.')
        for row in audit_90:
            row['device'], row['speed'] = profiles[row['recording']]

        views = {
            name: dict(records[name], eval_min_input_start_v26=prefixes[name])
            for name in names
        }
        test = ForecastWindowsV31(views, names, data['mean'], data['std'],
                                  annotation_qc=True, include_labels=False)
        if not len(test):
            raise ValueError(f'No eligible test windows remain for {user}.')

        audit = dict(subject=user, reserved_samples=sum(prefixes.values()), test_windows=len(test),
                     profile_prefixes=audit_90, original_prefixes=audit_10,
                     usable_calibration_seconds={
                         seconds: len(raw) * INPUT_SAMPLES_V31 / sample_rate
                         for seconds, raw in ((10, raw_10), (90, raw_90))
                     })
        coverage[user] = dict(names=names, index=test.index, prefixes=prefixes, counts=test.counts,
                              calibration={10: raw_10.astype(np.float32, copy=False),
                                           90: raw_90.astype(np.float32, copy=False)}, audit=audit)
    return coverage


# Source: ProsGaitNet_S1_Run09_Own_User_AdaBN_10s_90s.ipynb, Cell 5, `publication_calibration_view` (verbatim)
def publication_calibration_view(case, plan):
    """Trim a model's original test windows and keep its original training scaler."""
    original = case['test']
    names = list(original.names)
    if names != plan['names']:
        raise ValueError('Device–speed coverage and the saved baseline use different recordings.')

    minimum_starts = np.array([plan['prefixes'][name] for name in names])
    recording, starts = original.index.T
    keep = starts >= minimum_starts[recording]
    if not np.array_equal(original.index[keep], plan['index']):
        raise ValueError('Device–speed test windows must be exactly the remaining baseline windows.')

    test = copy(original)
    test.index = plan['index']
    test.counts = plan['counts']
    test.recordings = {
        name: dict(original.recordings[name], eval_min_input_start_v26=plan['prefixes'][name])
        for name in names
    }
    calibration = {
        seconds: ((raw - original.mean) / original.std).astype(np.float32, copy=False)
        for seconds, raw in plan['calibration'].items()
    }
    if 'calibration' in case and not np.array_equal(calibration[10], case['calibration']):
        raise ValueError('The 10-s setup differs from the original Run 9 setup.')
    return test, calibration
