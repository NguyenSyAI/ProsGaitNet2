"""Forecast windows: 1-s IMU history and 100-ms soft event targets on a 100-Hz grid.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from src.utils.constants import INPUT_SAMPLES_V31, STRIDE_V31


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `gap_intersections_v31` (verbatim)
def gap_intersections_v31(record, start_times, end_times):
    left = record['original_interval_start_ms']
    right = record['original_interval_end_ms']
    long_gap = right - left > 30.0 + 1e-6
    first_gap = np.searchsorted(right[long_gap], start_times, side='right')
    last_gap = np.searchsorted(left[long_gap], end_times, side='left')
    return first_gap < last_gap


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 5, `ForecastWindowsV31` (verbatim)
class ForecastWindowsV31(Dataset):
    """Eligibility span and returned target span are specified independently."""

    def __init__(self, records, names, mean, std, *, target_steps=10, eligibility_steps=10,
                 annotation_qc=True, include_labels=True):
        if not 0 < target_steps <= eligibility_steps:
            raise ValueError('Target span must fit inside the eligibility span.')
        self.recordings = records
        self.names = list(names)
        if len(set(self.names)) != len(self.names):
            raise ValueError('Duplicate recording in window construction.')
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.target_steps = target_steps
        self.include_labels = include_labels
        parts = []
        self.counts = []
        for recording_id, name in enumerate(self.names):
            record = records[name]
            time_ms = record['time_ms']
            span = INPUT_SAMPLES_V31 + eligibility_steps
            starts = np.arange(0, max(0, len(time_ms) - span + 1), STRIDE_V31, dtype=np.int64)
            ends = starts + span - 1
            keep = starts >= int(record.get('eval_min_input_start_v26', 0))
            keep &= ~gap_intersections_v31(record, time_ms[starts], time_ms[ends])
            if annotation_qc:
                bad = np.r_[0, np.cumsum(record['annotation_ambiguous_mask'])]
                keep &= bad[ends + 1] == bad[starts]
            selected = starts[keep]
            self.counts.append(dict(recording=name, candidate_windows=len(starts),
                                    retained_windows=len(selected)))
            if len(selected):
                parts.append(np.column_stack([np.full(len(selected), recording_id), selected]))
        if not parts:
            raise ValueError('No eligible forecast windows for these recordings.')
        self.index = np.concatenate(parts)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        recording_id, start = self.index[index]
        record = self.recordings[self.names[recording_id]]
        end = start + INPUT_SAMPLES_V31
        result = {'x': torch.from_numpy((record['imu'][start:end] - self.mean) / self.std)}
        if self.include_labels:
            future = slice(end, end + self.target_steps)
            result['event_soft'] = torch.from_numpy(record['event_soft'][future])
            if 'label_mask_v164' in record:
                mask = np.repeat(record['label_mask_v164'][future, None], 6, axis=1)
                result['event_mask_v164'] = torch.from_numpy(mask)
        return result
