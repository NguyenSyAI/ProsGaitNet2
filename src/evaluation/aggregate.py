"""Cohort summaries: average seeds within each held-out user, then weight users equally (manuscript Sec. III-F)."""
from pathlib import Path

import pandas as pd

METRICS = ['event_macro_precision', 'event_macro_recall', 'event_macro_f1', 'matched_mae_ms',
           'false_positives_per_minute', 'missed_reference_fraction', 'reference_fraction_with_lead_at_least_0ms']


def collect_fold_results(root):
    """Read every `<...>/evaluation/matching_tolerance_summary.csv` + `summary.csv` under `root`."""
    rows = []
    for table in sorted(Path(root).rglob('matching_tolerance_summary.csv')):
        directory = table.parent
        summary_path = directory / 'summary.csv'
        if not summary_path.is_file():
            continue
        summary = pd.read_csv(summary_path).iloc[0]
        frame = pd.read_csv(table).assign(seed=int(summary['seed']), subject=summary['subject'],
                                          experiment=str(directory.relative_to(root).parent.parent.parent.as_posix()),
                                          stage=directory.name)
        rows.append(frame)
    if not rows:
        raise FileNotFoundError(f'No evaluation folders with matching_tolerance_summary.csv under {root}')
    return pd.concat(rows, ignore_index=True)


def equal_user_summary(folds, group=('experiment', 'stage', 'tolerance_ms'), metrics=METRICS):
    """Mean over seeds within user, then mean and SD across users."""
    group = list(group)
    per_user = folds.groupby(group + ['subject'])[metrics].mean()
    seeds = folds.groupby(group + ['subject'])['seed'].nunique().groupby(group).min().rename('seeds_per_user')
    mean = per_user.groupby(group).mean().add_suffix('_mean')
    sd = per_user.groupby(group).std(ddof=1).add_suffix('_sd')
    users = per_user.groupby(group).size().rename('users')
    return pd.concat([mean, sd, users, seeds], axis=1).reset_index()
