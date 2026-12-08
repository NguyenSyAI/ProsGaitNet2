"""Load the prepared 100-Hz recordings and verify their fingerprints.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.constants import PREPARED_FORMAT, REFERENCE_PREFIX



class PreparedArchive:
    """[ProsGaitNet2] Read `prepared_100hz` from either the ZIP or the extracted folder."""

    def __init__(self, path):
        self.path = Path(path)
        self._zip = None

    def __enter__(self):
        if self.path.is_file():
            self._zip = zipfile.ZipFile(self.path)
        elif not (self.path / 'manifest.json').is_file():
            raise FileNotFoundError(f'No prepared_100hz ZIP or folder with manifest.json at {self.path}')
        return self

    def __exit__(self, *exc):
        if self._zip is not None:
            self._zip.close()

    def read(self, member):
        return self._zip.read(member) if self._zip is not None else (self.path / member).read_bytes()


def read_manifest(path):
    """[ProsGaitNet2] Return manifest.json of a prepared ZIP or folder."""
    with PreparedArchive(path) as archive:
        return json.loads(archive.read('manifest.json'))


# Source: ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 19, `ablation_data_fingerprint` (verbatim)
def ablation_data_fingerprint(records):
    digest=hashlib.sha256()
    for name,record in sorted(records.items()):
        digest.update(name.encode())
        for key in ('subject','speed','condition'):
            digest.update(str(record.get(key)).encode())
        for key in ('time_ms','imu','event_hard','event_soft','phase','phase_valid',
                    'eventness','long_gap_mask','annotation_ambiguous_mask',
                    'original_interval_start_ms','original_interval_end_ms'):
            values=np.ascontiguousarray(record[key])
            digest.update(key.encode());digest.update(str((values.shape,str(values.dtype))).encode())
            digest.update(values.tobytes())
        # [ProsGaitNet2] Fixed '\n' line endings: Colab (Linux) hashes; Windows would otherwise differ.
        digest.update(record['event_references'].to_csv(index=False, lineterminator='\n').encode())
    return digest.hexdigest()


# Source: ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 19, `load_prepared_records` (verbatim)
def load_prepared_records(path):
    # Reconstruct the recording dictionaries used by training.
    groups = {'source': {}, 'target': {}}
    # [ProsGaitNet2] Accept the prepared ZIP or its extracted folder.
    with PreparedArchive(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        if manifest['format'] != PREPARED_FORMAT:
            raise ValueError(f"Unexpected archive format: {manifest['format']}")
        for entry in manifest['recordings']:
            with np.load(io.BytesIO(archive.read(entry['member'])), allow_pickle=False) as stored:
                record = {
                    field: stored[field]
                    for field in stored.files
                    if not field.startswith(REFERENCE_PREFIX)
                }
                record['event_references'] = pd.DataFrame({
                    column: stored[REFERENCE_PREFIX + column]
                    for column in manifest['event_reference_columns']
                })
            record.update(entry['metadata'])
            groups[entry['domain']][entry['recording_id']] = record
    return groups, manifest
