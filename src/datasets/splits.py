"""Fixed source split, leave-one-user-out target folds, input scaler, and horizon views.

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

from src.datasets.records import ablation_data_fingerprint, load_prepared_records
from src.datasets.windows import ForecastWindowsV31
from src.utils.constants import (INPUT_SAMPLES_V31, LABEL_COLUMNS, PUBLICATION_FORECAST_HORIZONS_MS,
                                 SCORED_STEPS_V31, STRIDE_V31)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `signal_scaler_v14` (verbatim)
def signal_scaler_v14(groups):
    """No annotation-based exclusion in scaler fitting, for any arm."""
    sums=np.zeros(16,np.float64);sq=sums.copy();count=0
    for records,names in groups:
        for name in names:
            r=records[name];x=r['imu'][~r['long_gap_mask']].astype(np.float64)
            sums+=x.sum(0);sq+=(x*x).sum(0);count+=len(x)
    if not count:raise ValueError('Empty scaler fitting data')
    mean=sums/count;std=np.sqrt(np.maximum(sq/count-mean**2,1e-12))
    return mean.astype(np.float32),std.astype(np.float32),count


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `prepare_publication_data` (verbatim)
def prepare_publication_data(archive_path, *, split_seed=42):
    """Load Notebook 01's arrays and make fixed, recording-disjoint splits."""
    archive_path = Path(archive_path).expanduser().resolve()
    groups, manifest = load_prepared_records(archive_path)
    source, target = groups['source'], groups['target']
    expected_events = ['HS', 'P1', 'P2', 'P3', 'P4', 'TO']
    if (manifest['sampling_rate_hz'] != 100 or manifest['timestamp_unit'] != 'ms'
            or manifest['event_columns'] != expected_events
            or len(manifest['feature_columns']) != 16):
        raise ValueError('Prepared archive does not match the 100 Hz, six-event study protocol.')

    fingerprints = {domain: ablation_data_fingerprint(records)
                    for domain, records in groups.items()}
    if fingerprints != manifest['record_fingerprints']:
        raise ValueError('Prepared recording fingerprints differ from the archive manifest.')

    source_names = sorted(source)
    target_names = sorted(target)
    source_users = sorted({record['subject'] for record in source.values()})
    target_users = sorted({record['subject'] for record in target.values()})
    if (len(source_names), len(source_users), len(target_names), len(target_users)) != (26, 9, 28, 3):
        raise ValueError('Expected 26 recordings from nine source users and 28 from three target users.')
    if set(source_names) & set(target_names) or set(source_users) & set(target_users):
        raise ValueError('Source and target recording and subject IDs must be disjoint.')

    # Reproduce make_plans_v14's global recording split, keeping every source user in fitting.
    remaining = {user: 0 for user in source_users}
    for name in source_names:
        remaining[source[name]['subject']] += 1
    source_validation = []
    for name in np.random.default_rng(split_seed).permutation(source_names):
        user = source[name]['subject']
        if remaining[user] > 1:
            source_validation.append(str(name))
            remaining[user] -= 1
        if len(source_validation) == 5:
            break
    source_validation.sort()
    source_train = sorted(set(source_names) - set(source_validation))
    if len(source_train) != 21 or len(source_validation) != 5:
        raise ValueError('Could not retain 21 fitting and five validation source recordings.')
    mean, std, scaler_samples = signal_scaler_v14([(source, source_train)])
    if (mean.shape != (16,) or std.shape != (16,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or not np.all(std > 0)):
        raise ValueError('Source-training scaler has invalid channel statistics.')

    prefix_seconds = 10
    prefix_samples = prefix_seconds * manifest['sampling_rate_hz']
    folds = {}
    fold_audit = []
    for subject in target_users:
        test = [name for name in target_names if target[name]['subject'] == subject]
        target_train = [name for name in target_names if target[name]['subject'] != subject]
        training_users = sorted({target[name]['subject'] for name in target_train})
        if (set(test) & set(target_train) or len(training_users) != 2
                or set(training_users) | {subject} != set(target_users)):
            raise ValueError(f'Target LOSO split is invalid for {subject}.')

        # Notebook 01 uses filename order. A short recording would pass the balance to the next.
        remaining_prefix = prefix_samples
        prefix = {}
        for name in test:
            reserved = min(remaining_prefix, len(target[name]['time_ms']))
            prefix[name] = reserved
            remaining_prefix -= reserved
        if remaining_prefix:
            raise ValueError(f'{subject} has less than {prefix_seconds} s to reserve.')
        folds[subject] = dict(target_train=target_train, test=test, prefix=prefix)
        fold_audit.append(dict(subject=subject, target_train_users=training_users,
                               target_train_recordings=target_train, test_recordings=test,
                               reserved_grid_samples=prefix))

    split_audit = dict(split_seed=int(split_seed), source_train_recordings=source_train,
                       source_validation_recordings=source_validation, scaler_fit_samples=int(scaler_samples),
                       prefix_seconds=prefix_seconds, prefix_order='filename', target_folds=fold_audit)
    return dict(source=source, target=target, source_train=source_train,
                source_validation=source_validation, mean=mean, std=std, folds=folds,
                data_fingerprints=fingerprints, split_audit=split_audit, archive_path=archive_path)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `publication_datasets` (verbatim)
def publication_datasets(data, subject=None, *, include_target_train=True):
    """Build source-supervised datasets plus isolated target fitting and scoring views."""
    source = data['source']
    mean, std = data['mean'], data['std']
    datasets = {
        'source_train': ForecastWindowsV31(source, data['source_train'], mean, std),
        'validation': ForecastWindowsV31(source, data['source_validation'], mean, std),
    }
    if subject is None:
        return datasets
    if subject not in data['folds']:
        raise ValueError(f'Unknown held-out target user: {subject}.')

    target, fold = data['target'], data['folds'][subject]
    test_records = {name: dict(target[name], eval_min_input_start_v26=fold['prefix'][name])
                    for name in fold['test']}
    if any(target[name]['subject'] != subject for name in test_records):
        raise ValueError(f'Target scoring recordings include a different user: {subject}.')
    if include_target_train:
        signal_keys = ('imu', 'time_ms', 'original_interval_start_ms', 'original_interval_end_ms')
        fitting_records = {name: {key: target[name][key] for key in signal_keys}
                           for name in fold['target_train']}
        if (set(fitting_records) & set(test_records)
                or any(target[name]['subject'] == subject for name in fitting_records)):
            raise ValueError(f'Target fitting and scoring recordings overlap for {subject}.')
        datasets['target_train'] = ForecastWindowsV31(
            fitting_records, fold['target_train'], mean, std, annotation_qc=False, include_labels=False)
    datasets['test'] = ForecastWindowsV31(
        test_records, fold['test'], mean, std, annotation_qc=True, include_labels=False)
    return datasets


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `publication_horizon_datasets` (verbatim)
def publication_horizon_datasets(data, horizon_ms, subject=None, *, eligibility_ms=None):
    """Keep the publication split and prefix while changing forecast length."""
    if eligibility_ms is None:
        eligibility_ms = horizon_ms
    if (horizon_ms not in PUBLICATION_FORECAST_HORIZONS_MS
            or eligibility_ms not in PUBLICATION_FORECAST_HORIZONS_MS
            or horizon_ms > eligibility_ms):
        raise ValueError('Use 100, 200, 300, or 500 ms and eligibility at least as long as the forecast.')
    steps, eligible_steps = int(horizon_ms) // 10, int(eligibility_ms) // 10
    base = publication_datasets(data, subject)
    datasets = {}
    for name, original in base.items():
        if steps == eligible_steps == SCORED_STEPS_V31:
            dataset = original
        else:
            dataset = ForecastWindowsV31(
                original.recordings, original.names, original.mean, original.std,
                target_steps=steps, eligibility_steps=eligible_steps,
                annotation_qc=name != 'target_train', include_labels=original.include_labels,
            )
        dataset.eligibility_steps = eligible_steps
        datasets[name] = dataset
    return datasets


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `publication_horizon_common_support` (verbatim)
def publication_horizon_common_support(dataset):
    """Intersect target timestamps reachable from each of five 100-ms lead bands."""
    band_count = 5
    if getattr(dataset, 'eligibility_steps', None) != band_count * SCORED_STEPS_V31:
        raise ValueError('Common scoring support requires a 500-ms-eligible dataset.')
    index = np.asarray(dataset.index)
    recording_ids, starts = index.T
    if (STRIDE_V31 != SCORED_STEPS_V31 or np.any(starts < 0) or np.any(starts % STRIDE_V31)
            or np.any(np.diff(recording_ids) < 0) or np.any(recording_ids < 0)
            or np.any(recording_ids >= len(dataset.names))):
        raise ValueError('Common support requires ordered, recording-local 100-ms anchors.')

    parts = []
    target_times = []
    counts = []
    for number, name in enumerate(dataset.names):
        rows = np.flatnonzero(recording_ids == number)
        local_starts = starts[rows]
        if np.any(np.diff(local_starts) <= 0):
            raise ValueError(f'Duplicate or unordered forecast anchors in {name}.')
        contiguous = np.split(rows, np.flatnonzero(np.diff(local_starts) != STRIDE_V31) + 1)
        scored = 0
        for run in contiguous:
            if len(run) < band_count:
                continue
            # Every shared target bin has an anchor in this run at each of the
            # five offsets. Band zero uses the latest issue time.
            count = len(run) - band_count + 1
            parts.append(np.stack([run[band_count - 1 - band:band_count - 1 - band + count]
                                   for band in range(band_count)]))
            first_targets = starts[run[band_count - 1:]] + INPUT_SAMPLES_V31
            target_bins = first_targets[:, None] + np.arange(SCORED_STEPS_V31)
            times = dataset.recordings[name]['time_ms'][target_bins]
            if not np.allclose(np.diff(times.ravel()), 10, rtol=0, atol=1e-5):
                raise ValueError(f'Noncontiguous scored bins in {name}.')
            target_times.append(times[:, 0])
            scored += count
        counts.append(dict(recording=name, eligible_anchors=len(rows), common_target_blocks=scored))

    if not parts:
        raise ValueError('No shared forecast blocks are reachable from all five lead bands.')
    anchor_rows = np.concatenate(parts, axis=1)
    anchors = index[anchor_rows]
    target_blocks = anchors[0].copy()
    target_blocks[:, 1] += INPUT_SAMPLES_V31
    lead_offsets = np.arange(band_count)[:, None] * SCORED_STEPS_V31
    if (not np.all(anchors[:, :, 0] == target_blocks[:, 0])
            or not np.all(anchors[:, :, 1] + INPUT_SAMPLES_V31 + lead_offsets == target_blocks[:, 1])):
        raise ValueError('Lead-band anchor indices do not address the same target blocks.')
    times = np.concatenate(target_times)
    names = list(dataset.names)
    support_hash = hashlib.sha256(json.dumps(names).encode())
    support_hash.update(np.ascontiguousarray(target_blocks, dtype=np.int64).tobytes())
    support_hash.update(np.ascontiguousarray(times, dtype=np.float64).tobytes())
    return dict(
        recording_names=names, input_window_index=index.copy(), target_block_index=target_blocks,
        target_block_time_ms=times, anchor_rows=anchor_rows,
        lead_bands_ms=[(100 * i, 100 * (i + 1)) for i in range(band_count)],
        scored_support_sha256=support_hash.hexdigest(), recording_block_counts=counts,
    )


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `publication_horizon_band` (verbatim)
def publication_horizon_band(dataset, scores, support, band_index):
    """Return one replay view and score block per common target timestamp.

    The scoring view is not a model dataset. Its index aligns the existing
    100-ms stitcher to the shared target blocks. The actual issue anchors
    are saved separately for longer-lead timing calculations.
    """
    if (getattr(dataset, 'eligibility_steps', None) != 5 * SCORED_STEPS_V31
            or list(dataset.names) != support['recording_names']
            or not np.array_equal(dataset.index, support['input_window_index'])):
        raise ValueError('Replay anchors differ from the common 500-ms-eligible support.')
    if not isinstance(band_index, (int, np.integer)) or not 0 <= band_index < len(support['anchor_rows']):
        raise ValueError('Use a zero-based lead-band index from 0 through 4.')
    if scores is not None:
        scores = np.asarray(scores)
        if scores.shape != (len(dataset.index), dataset.target_steps, len(LABEL_COLUMNS)):
            raise ValueError('Forecast scores do not match the replay dataset or output horizon.')
    left = band_index * SCORED_STEPS_V31
    right = left + SCORED_STEPS_V31
    if right > dataset.target_steps:
        raise ValueError('The selected lead band is outside the model forecast horizon.')
    rows = support['anchor_rows'][band_index]
    issue_windows = dataset.index[rows]
    scoring_index = support['target_block_index'].copy()
    scoring_index[:, 1] -= INPUT_SAMPLES_V31
    if (not np.array_equal(issue_windows[:, 0], scoring_index[:, 0])
            or not np.array_equal(issue_windows[:, 1] + left, scoring_index[:, 1])):
        raise ValueError('Lead-band predictions and shared scoring blocks are misaligned.')
    view = SimpleNamespace(
        index=scoring_index, issue_window_index=issue_windows,
        nominal_issue_shift_ms=left * 10, names=dataset.names,
        recordings=dataset.recordings, mean=dataset.mean, std=dataset.std,
    )
    return view, None if scores is None else scores[rows, left:right]
