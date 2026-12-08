"""Build `prepared_100hz` from the raw CSV datasets (port of ProsGaitNet_01_Dataset_Preparation.ipynb).

Inputs may be the original ZIP archives or their extracted folders:

* ``soft_label_healthy_dataset`` (unimpaired source, 26 CSVs)
* ``prosthesis_dataset`` (prosthesis target, 29 CSVs; the file marked ``_nouse`` is excluded)

The output is a folder (and optionally a ZIP) with one compressed ``.npz`` per recording plus
``manifest.json``. Rebuilding from the published raw data reproduces the published fingerprints.
"""
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.prepare import add_auxiliary_targets, audit_gait_cycles, build_soft_labels, resample_recordings
from src.datasets.records import ablation_data_fingerprint, load_prepared_records
from src.utils.constants import (FEATURE_COLUMNS, FS, LABEL_COLUMNS, LONG_GAP_MS, PREPARED_FORMAT,
                                 PUBLISHED_DATA_FINGERPRINTS, REFERENCE_PREFIX, SOFT_KERNEL)

EVENT_REFERENCE_COLUMNS = ['event', 'original_row', 'plateau_rows', 'original_time_ms', 'grid_time_ms',
                           'rounding_error_ms', 'mapped', 'grid_collision']


def _csv_members(path, root_name):
    """Yield (member_name, reader) in sorted order, using ZIP-style names '<root_name>/...'."""
    path = Path(path)
    if path.is_file():
        archive = zipfile.ZipFile(path)
        for name in sorted(archive.namelist()):
            if name.lower().endswith('.csv'):
                yield name, (lambda n=name: archive.open(n))
        return
    folder = path
    nested = folder / root_name
    if nested.is_dir():                      # tolerate <root>/<root>/... after unzipping
        folder = nested
    files = sorted((f'{root_name}/{p.relative_to(folder).as_posix()}', p) for p in folder.rglob('*.csv'))
    for name, file in files:
        yield name, (lambda f=file: open(f, 'rb'))


def load_original_dataset(path, domain):
    """Read every CSV of one domain (Notebook 01, Cell 5 `load_original_dataset`, folder-aware)."""
    root = 'soft_label_healthy_dataset' if domain == 'source' else 'prosthesis_dataset'
    imu_parts, label_parts, metadata_parts, inventory = [], [], [], []
    for filename, opener in _csv_members(path, root):
        excluded = '_nouse' in filename.lower()
        inventory.append(dict(domain=domain, recording_id=filename, included=not excluded,
                              exclusion_reason='marked _nouse' if excluded else ''))
        if excluded:                          # Retain the existing exclusion of recordings marked unusable.
            continue
        with opener() as file:
            df = pd.read_csv(file)
        required = FEATURE_COLUMNS + LABEL_COLUMNS + ['Time']
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f'{filename}: missing {missing}')
        if domain == 'source':
            match = re.search(r'subject_(\d+)', filename)
            subject = f'source_{match.group(1)}' if match else 'unknown'
            condition = 'unimpaired'
        else:
            match = re.search(r'/data(\d+)/(target_data\d+)/', filename)
            subject = f'target_data{match.group(1)}' if match else 'unknown'
            condition = match.group(2) if match else 'unknown'
        speed_match = re.search(r'(?:_|/)(slow|normal|fast)', filename.lower())
        speed = speed_match.group(1) if speed_match else 'unknown'
        imu_parts.append(df[FEATURE_COLUMNS].to_numpy(dtype=np.float32))
        label_parts.append(df[LABEL_COLUMNS].to_numpy(dtype=np.float32))
        metadata_parts.append(pd.DataFrame({
            'subject': subject, 'condition': condition, 'speed': speed,
            'recording_id': filename, 'time_original': df['Time'].to_numpy(),
        }))
    if not imu_parts:
        raise FileNotFoundError(f'No {domain} CSV files found in {path}')
    return (np.concatenate(imu_parts), np.concatenate(label_parts),
            pd.concat(metadata_parts, ignore_index=True), pd.DataFrame(inventory))


def device_condition(recording_id, domain):
    if domain == 'source':
        return 'unimpaired'
    match = re.search(r'/target_data([123])/', recording_id)
    if match is None:
        raise ValueError(f'Unrecognized target device condition: {recording_id}')
    return f'condition_{match.group(1)}'


def _input_digest(path):
    path = Path(path)
    if path.is_file():
        return {'filename': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    digest = hashlib.sha256()
    for file in sorted(path.rglob('*.csv')):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return {'folder': path.name, 'csv_sha256': digest.hexdigest()}


def prepare_dataset(source_path, target_path, output_dir, *, make_zip=False, verbose=True):
    """Run the full Notebook 01 pipeline and write `prepared_100hz` to `output_dir`."""
    output_dir = Path(output_dir)
    groups, inventories, stats = {}, [], []
    for domain, path in (('source', source_path), ('target', target_path)):
        imu, labels, metadata, inventory = load_original_dataset(path, domain)
        records, resampling = resample_recordings(imu, labels, metadata, domain.title())
        build_soft_labels(records)
        groups[domain] = records
        inventories.append(inventory)
        stats.append(resampling.assign(domain=domain))
        if verbose:
            print(f'{domain}: {len(records)} recordings, {imu.shape[0]:,} raw rows', flush=True)

    cycle_audit, cycle_timing = audit_gait_cycles(groups['source'], groups['target'])
    add_auxiliary_targets(groups['source'], 'Unimpaired', cycle_audit)
    add_auxiliary_targets(groups['target'], 'Prosthesis', cycle_audit)

    manifest = {
        'format': PREPARED_FORMAT,
        'preprocessing_lineage': 'ProsGaitNet_01_Dataset_Preparation.ipynb (ProsGaitNet2 src.datasets.raw)',
        'inputs': {'source': _input_digest(source_path), 'target': _input_digest(target_path)},
        'sampling_rate_hz': FS,
        'timestamp_unit': 'ms',
        'feature_columns': FEATURE_COLUMNS,
        'event_columns': LABEL_COLUMNS,
        'soft_label_kernel': [round(float(v), 3) for v in SOFT_KERNEL],
        'long_gap_threshold_ms': LONG_GAP_MS,
        'near_duplicate_event_threshold_ms': 100.0,
        'event_reference_columns': EVENT_REFERENCE_COLUMNS,
        'record_fingerprints': {d: ablation_data_fingerprint(r) for d, r in groups.items()},
        'recordings': [],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for domain, records in groups.items():
        (output_dir / domain).mkdir(exist_ok=True)
        for number, (recording_id, record) in enumerate(sorted(records.items()), start=1):
            member = f'{domain}/{number:03}.npz'
            arrays = {k: v for k, v in record.items() if isinstance(v, np.ndarray)}
            refs = record['event_references']
            for column in EVENT_REFERENCE_COLUMNS:
                values = refs[column].to_numpy()
                arrays[REFERENCE_PREFIX + column] = values.astype(str) if column == 'event' else values
            np.savez_compressed(output_dir / member, **arrays)
            device = device_condition(recording_id, domain)
            manifest['recordings'].append({
                'domain': domain, 'recording_id': recording_id, 'member': member,
                'metadata': {key: record[key] for key in ('subject', 'speed', 'condition')},
                'device_condition': device,
            })
            rows.append(dict(domain=domain, member=member, subject=record['subject'], speed=record['speed'],
                             device_condition=device, recording_id=recording_id,
                             samples_100hz=len(record['time_ms']),
                             duration_s=round((record['time_ms'][-1] - record['time_ms'][0]) / 1000, 2),
                             event_references=len(refs)))
    (output_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    pd.DataFrame(rows).to_csv(output_dir / 'recording_inventory.csv', index=False)
    pd.concat(inventories).to_csv(output_dir / 'archive_inventory.csv', index=False)
    cycle_audit.to_csv(output_dir / 'gait_cycle_qc.csv', index=False)

    # Read back and verify, as Notebook 01 does.
    loaded, saved = load_prepared_records(output_dir)
    for domain, records in loaded.items():
        if ablation_data_fingerprint(records) != manifest['record_fingerprints'][domain]:
            raise RuntimeError(f'Saved {domain} recordings do not match their fingerprint.')
    if make_zip:
        with zipfile.ZipFile(output_dir.with_suffix('.zip'), 'w', zipfile.ZIP_STORED) as archive:
            for file in sorted(output_dir.rglob('*')):
                if file.is_file() and (file.name == 'manifest.json' or file.suffix == '.npz'):
                    archive.write(file, file.relative_to(output_dir).as_posix())
    matches = manifest['record_fingerprints'] == PUBLISHED_DATA_FINGERPRINTS
    if verbose:
        print('Fingerprints:', manifest['record_fingerprints'])
        print('Identical to the published prepared_100hz:', matches)
    return manifest, matches
