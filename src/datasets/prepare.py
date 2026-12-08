"""Notebook 01 preprocessing: raw CSVs -> 100-Hz recordings, soft labels, QC masks (see scripts/prepare_data.py).

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import numpy as np
import pandas as pd

from src.utils.constants import LABEL_COLUMNS, LONG_GAP_MS, SOFT_KERNEL, STEP_MS


# Source: ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 7, `resample_recordings` (verbatim)
def resample_recordings(imu, labels, metadata, domain):
    processed = {}
    statistics = []

    for recording, group in metadata.groupby(
        'recording_id', sort=False
    ):
        indices = group.index.to_numpy()

        time = group['time_original'].to_numpy(dtype=np.float64)
        signals = imu[indices].astype(np.float64)
        original_labels = labels[indices]

        if len(time) < 2:
            raise ValueError(f"Too few samples: {recording}")

        if (
            not np.isfinite(time).all()
            or not np.isfinite(signals).all()
            or not np.isfinite(original_labels).all()
        ):
            raise ValueError(f"Nonfinite values: {recording}")

        dt = np.diff(time)

        if np.any(dt <= 0):
            raise ValueError(
                f"Non-increasing timestamps: {recording}"
            )

        typical_dt = float(np.median(dt))

        # Heuristic: intervals unusually large relative to this recording.
        # These are candidate gaps, not confirmed acquisition losses.
        candidate_gap = dt > 1.5 * typical_dt
        long_gap = dt > LONG_GAP_MS + 1e-6

        # Grid stays within the original timestamp range: no extrapolation.
        number_of_steps = int(
            np.floor((time[-1] - time[0]) / STEP_MS + 1e-9)
        )
        grid = time[0] + np.arange(number_of_steps + 1) * STEP_MS

        # Interpolate all channels; recompute magnitudes below.
        resampled_imu = np.column_stack([
            np.interp(grid, time, signals[:, channel])
            for channel in range(signals.shape[1])
        ]).astype(np.float32)

        for offset in (0, 8):
            resampled_imu[:, offset + 3] = np.linalg.norm(
                resampled_imu[:, offset:offset + 3], axis=1
            )
            resampled_imu[:, offset + 7] = np.linalg.norm(
                resampled_imu[:, offset + 4:offset + 7], axis=1
            )

        # Identify grid points coinciding with original observations.
        insertion = np.searchsorted(time, grid)
        left = np.clip(insertion - 1, 0, len(time) - 1)
        right = np.clip(insertion, 0, len(time) - 1)

        nearest_distance = np.minimum(
            np.abs(grid - time[left]),
            np.abs(grid - time[right])
        )
        interpolated_mask = nearest_distance > 1e-6

        # Identify points strictly inside original observation intervals.
        interval_index = np.clip(
            np.searchsorted(time, grid, side='right') - 1,
            0,
            len(dt) - 1
        )

        strictly_inside = (
            (grid > time[interval_index] + 1e-6)
            & (grid < time[interval_index + 1] - 1e-6)
        )

        candidate_gap_mask = (
            strictly_inside & candidate_gap[interval_index]
        )
        long_gap_mask = (
            strictly_inside & long_gap[interval_index]
        )

        # Recover exact original event references from label == 1.
        hard_labels = np.zeros(
            (len(grid), len(LABEL_COLUMNS)), dtype=np.float32
        )
        references = []

        for channel, event in enumerate(LABEL_COLUMNS):
            positive = np.flatnonzero(
                np.isclose(
                    original_labels[:, channel],
                    1.0,
                    rtol=0,
                    atol=1e-6
                )
            )

            # Collapse consecutive 1s to one reference event.
            runs = (
                np.split(
                    positive,
                    np.flatnonzero(np.diff(positive) > 1) + 1
                )
                if len(positive) else []
            )

            for run in runs:
                # Explicit convention for a plateau: use its middle row.
                center_row = int(run[len(run) // 2])
                event_time = float(time[center_row])

                grid_index = int(
                    np.floor(
                        (event_time - grid[0]) / STEP_MS + 0.5
                    )
                )

                # A final event may round beyond the grid's last point.
                # Preserve it in references rather than shifting it backward.
                mapped = 0 <= grid_index < len(grid)

                if mapped:
                    collision = bool(
                        hard_labels[grid_index, channel] == 1
                    )
                    hard_labels[grid_index, channel] = 1

                    mapped_time = float(grid[grid_index])
                    rounding_error = mapped_time - event_time
                else:
                    collision = False
                    mapped_time = np.nan
                    rounding_error = np.nan

                references.append({
                    'event': event,
                    'original_row': center_row,
                    'plateau_rows': len(run),
                    'original_time_ms': event_time,
                    'grid_time_ms': mapped_time,
                    'rounding_error_ms': rounding_error,
                    'mapped': mapped,
                    'grid_collision': collision
                })

        references = pd.DataFrame(
            references,
            columns=[
                'event', 'original_row', 'plateau_rows',
                'original_time_ms', 'grid_time_ms',
                'rounding_error_ms', 'mapped', 'grid_collision'
            ]
        )

        mapped_errors = references.loc[
            references['mapped'], 'rounding_error_ms'
        ].to_numpy(dtype=float)

        processed[recording] = {
            'subject': group['subject'].iloc[0],
            'condition': group['condition'].iloc[0],
            'speed': group['speed'].iloc[0],
            'time_ms': grid,
            'imu': resampled_imu,
            'event_hard': hard_labels,
            'event_references': references,
            'interpolated_mask': interpolated_mask,
            'candidate_gap_mask': candidate_gap_mask,
            'long_gap_mask': long_gap_mask,
            'original_interval_start_ms': time[:-1],
            'original_interval_end_ms': time[1:],
            'original_long_gap_intervals': long_gap
        }

        statistics.append({
            'Dataset': domain,
            'Subject': group['subject'].iloc[0],
            'Recording': recording.split('/')[-1],
            'Original rows': len(time),
            '100-Hz rows': len(grid),
            'Typical original dt (ms)': typical_dt,
            'Largest interval (ms)': float(dt.max()),
            'Candidate gap intervals': int(candidate_gap.sum()),
            'Intervals >30 ms': int(long_gap.sum()),
            'Grid points interpolated': int(interpolated_mask.sum()),
            'Grid points inside candidate gaps': int(
                candidate_gap_mask.sum()
            ),
            'Grid points inside >30-ms intervals': int(
                long_gap_mask.sum()
            ),
            'Original event centers': len(references),
            'Unmapped boundary events': int(
                (~references['mapped']).sum()
            ),
            'Event grid collisions': int(
                references['grid_collision'].sum()
            ),
            'Max event rounding error (ms)': (
                float(np.abs(mapped_errors).max())
                if len(mapped_errors) else np.nan
            ),
            'Uncovered end tail (ms)': float(time[-1] - grid[-1])
        })

    return processed, pd.DataFrame(statistics)


# Source: ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 7, `build_soft_labels` (verbatim)
def build_soft_labels(recordings):
    parts = []
    summary = []

    for recording, record in recordings.items():
        hard = record['event_hard']
        soft = np.zeros_like(hard, dtype=np.float32)

        # Process each recording independently.
        # Use maximum if neighboring event supports overlap.
        for channel in range(hard.shape[1]):
            centers = np.flatnonzero(hard[:, channel] == 1)

            for center in centers:
                left = max(0, center - 3)
                right = min(len(hard), center + 4)

                kernel_left = left - (center - 3)
                kernel_right = kernel_left + (right - left)

                soft[left:right, channel] = np.maximum(
                    soft[left:right, channel],
                    SOFT_KERNEL[kernel_left:kernel_right]
                )

        assert np.all(soft[hard == 1] == 1)
        assert np.all((soft >= 0) & (soft <= 1))

        record['event_soft'] = soft
        parts.append(soft)

        summary.append({
            'Subject': record['subject'],
            'Recording': recording.split('/')[-1],
            'Samples': len(hard),
            'Hard-positive entries': int((hard > 0).sum()),
            'Soft-positive entries': int((soft > 0).sum())
        })

    return np.concatenate(parts), pd.DataFrame(summary)


# Source: ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 9, `add_auxiliary_targets` (verbatim)
def add_auxiliary_targets(recordings, domain, cycle_audit):  # [ProsGaitNet2] audit passed explicitly
    for name, record in recordings.items():
        time = record['time_ms']
        references = record['event_references']

        hs = np.sort(
            references.loc[
                references['event'].eq('HS'),
                'original_time_ms'
            ].to_numpy(dtype=float)
        )

        phase = np.zeros((len(time), 2), dtype=np.float32)
        phase_valid = np.zeros(len(time), dtype=np.float32)
        ambiguous = np.zeros(len(time), dtype=bool)

        # Identify cycles flagged by the annotation audit.
        # Gap exclusion is handled separately.
        audit = cycle_audit[
            cycle_audit['Dataset'].eq(domain)
            & cycle_audit['Recording'].eq(name)
        ]

        ambiguous_cycle_ids = set(
            audit.loc[
                audit['Missing/repeated intermediate event']
                | audit['Wrong event order']
                | audit['Close same-class pair'],
                'Cycle'
            ].astype(int)
        )

        for cycle_id, (start, end) in enumerate(
            zip(hs[:-1], hs[1:])
        ):
            if end <= start:
                continue

            inside = (time >= start) & (time < end)

            if cycle_id in ambiguous_cycle_ids:
                ambiguous |= inside
                continue

            angle = 2 * np.pi * (
                (time[inside] - start) / (end - start)
            )

            phase[inside, 0] = np.sin(angle)
            phase[inside, 1] = np.cos(angle)

            # Do not supervise phase across a flagged long gap.
            cycle_crosses_gap = np.any(
                record['original_long_gap_intervals']
                & (record['original_interval_start_ms'] < end)
                & (record['original_interval_end_ms'] > start)
            )

            if not cycle_crosses_gap:
                phase_valid[inside] = 1

        record['phase'] = phase
        record['phase_valid'] = phase_valid
        record['eventness'] = (
            record['event_soft'].max(axis=1) > 0
        ).astype(np.float32)

        # Include boundary timestamps of ambiguous cycles conservatively.
        for cycle_id in ambiguous_cycle_ids:
            if cycle_id + 1 < len(hs):
                ambiguous |= (
                    (time >= hs[cycle_id])
                    & (time <= hs[cycle_id + 1])
                )

        record['annotation_ambiguous_mask'] = ambiguous



# Source: ProsGaitNet_01_Dataset_Preparation.ipynb, Cell 9, cycle-audit loop (verbatim body)
def audit_gait_cycles(source_100hz, target_100hz, exclude_long_gaps=True):
    """Flag annotation problems per HS-to-HS cycle; returns (cycle_audit, accepted_cycle_timing)."""
    EXCLUDE_LONG_GAPS = exclude_long_gaps
    EVENT_ORDER = ['HS', 'P1', 'P2', 'P3', 'P4', 'TO']
    INTERVAL_NAMES = ['HS->P1', 'P1->P2', 'P2->P3', 'P3->P4', 'P4->TO', 'TO->HS']
    cycle_rows = []
    audit_rows = []

    for domain, recordings in [
        ('Unimpaired', source_100hz),
        ('Prosthesis', target_100hz)
    ]:
        for recording, record in recordings.items():
            refs = record['event_references']

            # Include exact references even if an endpoint was not grid-mapped.
            hs_times = np.sort(
                refs.loc[
                    refs['event'].eq('HS'), 'original_time_ms'
                ].to_numpy(dtype=float)
            )

            gap_starts = record['original_interval_start_ms']
            gap_ends = record['original_interval_end_ms']
            gap_flags = record['original_long_gap_intervals']

            for cycle_number, (start, end) in enumerate(
                zip(hs_times[:-1], hs_times[1:])
            ):
                duration = end - start

                # Intermediate events strictly inside this HS-to-HS cycle
                inside = refs[
                    (refs['original_time_ms'] > start)
                    & (refs['original_time_ms'] < end)
                ]

                event_times = [start]
                counts_ok = True

                for event in EVENT_ORDER[1:]:
                    times = inside.loc[
                        inside['event'].eq(event),
                        'original_time_ms'
                    ].to_numpy(dtype=float)

                    if len(times) != 1:
                        counts_ok = False
                        break

                    event_times.append(float(times[0]))

                ordered = False
                if counts_ok:
                    event_times.append(end)
                    ordered = bool(
                        np.all(np.diff(event_times) > 0)
                    )

                # Flag close same-class references touching this cycle.
                # Include neighboring references to catch duplicated HS boundaries.
                close_pair = False

                for event in EVENT_ORDER:
                    times = np.sort(
                        refs.loc[
                            refs['event'].eq(event),
                            'original_time_ms'
                        ].to_numpy(dtype=float)
                    )

                    if len(times) < 2:
                        continue

                    close = np.diff(times) < 100.0
                    overlaps_cycle = (
                        (times[:-1] <= end)
                        & (times[1:] >= start)
                    )

                    if np.any(close & overlaps_cycle):
                        close_pair = True
                        break

                crosses_gap = bool(np.any(
                    gap_flags
                    & (gap_starts < end)
                    & (gap_ends > start)
                ))

                accepted = (
                    duration > 0
                    and counts_ok
                    and ordered
                    and not close_pair
                    and not (EXCLUDE_LONG_GAPS and crosses_gap)
                )

                audit_rows.append({
                    'Dataset': domain,
                    'Subject': record['subject'],
                    'Condition': record['condition'],
                    'Speed': record['speed'],
                    'Recording': recording,
                    'Cycle': cycle_number,
                    'Missing/repeated intermediate event': not counts_ok,
                    'Wrong event order': counts_ok and not ordered,
                    'Close same-class pair': close_pair,
                    'Crosses >30-ms interval': crosses_gap,
                    'Accepted': accepted
                })

                if not accepted:
                    continue

                row = {
                    'Dataset': domain,
                    'Subject': record['subject'],
                    'Condition': record['condition'],
                    'Speed': record['speed'],
                    'Recording': recording,
                    'Cycle': cycle_number,
                    'Cycle duration (ms)': duration
                }

                for name, interval in zip(
                    INTERVAL_NAMES, np.diff(event_times)
                ):
                    row[f'{name} (ms)'] = float(interval)
                    row[f'{name} (%)'] = 100 * interval / duration

                cycle_rows.append(row)
    return pd.DataFrame(audit_rows), pd.DataFrame(cycle_rows)
