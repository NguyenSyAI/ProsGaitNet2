"""RQ3: does a 10-s personalization walk transfer across walking speeds and prostheses? (Run 7 protocol)

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.datasets.records import read_manifest
from src.datasets.windows import ForecastWindowsV31, gap_intersections_v31
from src.evaluation.decoding import (_prediction_bundle_v33, _score_block_forecast_cutoffs, event_timing_metrics,
                                   prediction_runs, stitch_forecast_blocks)
from src.evaluation.evaluate import _publication_forecast_scores
from src.evaluation.metrics import _timing_tables_v33, sequence_ranking_metrics
from src.evaluation.personalization import rq3_recalibrate_bn
from src.utils.constants import LABEL_COLUMNS


RQ3_SUMMARY_METRICS = (
    "event_macro_f1", "event_macro_precision", "event_macro_recall", "false_positives_per_minute",
    "missed_reference_fraction", "matched_mae_ms", "matched_bias_ms",
    "reference_fraction_with_lead_at_least_0ms", "reference_fraction_with_lead_at_least_25ms",
    "reference_fraction_with_lead_at_least_50ms", "macro_stitched_event_ap_20ms", "macro_frame_auroc",
    "macro_frame_auprc_trapezoid",
)
RQ3_SUMMARY_RELATIONS = ("uncalibrated", "matched", "speed_only", "device_only", "both")


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `rq3_profile_views` (verbatim)
def rq3_profile_views(data, subject, metadata):
    """Reserve one filename-ordered 10-s prefix per profile on common support."""
    target = data['target']
    names = sorted(data['folds'][subject]['test'])
    profiles = {}
    for name in names:
        device, speed = metadata[name]
        profiles.setdefault((device, speed), []).append(name)
    if len(profiles) != 9:
        raise ValueError(f'{subject} needs nine device–speed profiles.')

    views, windows, audit = {}, {}, []
    for (device, speed), recordings in sorted(profiles.items()):
        setup = recordings[0]
        record = target[setup]
        t = record['time_ms']
        if len(t) < 1000:
            raise ValueError(f'Incomplete 10-s setup: {setup}')
        starts = np.arange(0, 1000, 100)
        ends = starts + 99
        bad = np.r_[0, np.cumsum(record['long_gap_mask'][:1000])]
        keep = ~gap_intersections_v31(record, t[starts], t[ends])
        keep &= bad[ends + 1] == bad[starts]
        if keep.sum() < 2:
            raise ValueError(f'Fewer than two gap-valid setup windows: {setup}')
        windows[device, speed] = np.stack([
            (record['imu'][i:i+100] - data['mean']) / data['std']
            for i in starts[keep]
        ]).astype(np.float32)

        # Keep the extra trial if a device–speed profile contains two recordings.
        views.update({
            name: dict(target[name], eval_min_input_start_v26=1000 if name == setup else 0)
            for name in recordings
        })
        audit.append(dict(user=subject, setup_device=device, setup_speed=speed,
                          recording=setup, reserved_samples=1000,
                          calibration_windows=int(keep.sum())))

    full = ForecastWindowsV31(views, names, data['mean'], data['std'],
                              annotation_qc=True, include_labels=False)
    test_profiles = {}
    for profile, recordings in sorted(profiles.items()):
        test = ForecastWindowsV31(views, recordings, data['mean'], data['std'],
                                  annotation_qc=True, include_labels=False)
        local_to_full = np.array([names.index(name) for name in recordings])
        take = np.flatnonzero(np.isin(full.index[:, 0], local_to_full))
        mapped = np.column_stack([local_to_full[test.index[:, 0]], test.index[:, 1]])
        if not np.array_equal(full.index[take], mapped):
            raise ValueError(f'Profile indexing differs from the common replay: {subject}, {profile}')
        test_profiles[profile] = test, take
    if sum(len(test) for test, _ in test_profiles.values()) != len(full):
        raise ValueError(f'Scored profiles do not partition the replay for {subject}.')
    return full, test_profiles, windows, audit


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `rq3_decode` (verbatim)
def rq3_decode(view, prediction, cutoffs, tolerance):
    return _score_block_forecast_cutoffs(
        view, prediction, cutoffs, LABEL_COLUMNS, tolerance, event_timing_metrics, prediction_runs,
    )


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `rq3_source_cutoffs` (verbatim)
def rq3_source_cutoffs(model, validation, candidates, device, batch_size):
    scores = _publication_forecast_scores(model, validation, device, 'source', batch_size)
    view, prediction, _ = stitch_forecast_blocks(validation, _prediction_bundle_v33(scores))
    tables = []
    for cutoff in candidates:
        events, _, _ = rq3_decode(view, prediction, np.full(len(LABEL_COLUMNS), cutoff), 20)
        tables.append(events.assign(threshold=cutoff, distance_to_half=abs(cutoff - .5)))
    search = pd.concat(tables, ignore_index=True)
    best = search.sort_values(['f1', 'distance_to_half', 'threshold'],
                              ascending=[False, True, False]).drop_duplicates('event')
    return best.set_index('event').loc[LABEL_COLUMNS, 'threshold'].to_numpy()


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `rq3_relation` (verbatim)
def rq3_relation(setup, test):
    if setup is None:
        return 'uncalibrated'
    change_device, change_speed = setup[0] != test[0], setup[1] != test[1]
    if change_device and change_speed:
        return 'both'
    if change_device:
        return 'device_only'
    if change_speed:
        return 'speed_only'
    return 'matched'


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `rq3_score_profiles` (verbatim)
def rq3_score_profiles(scores, profiles, cutoffs, setup, family, seed, user):
    """Score the same replay on nine test profiles, using frozen block decoding."""
    rows, event_rows = [], []
    setup_device, setup_speed = setup if setup is not None else ('none', 'none')
    for test, (dataset, take) in profiles.items():
        view, prediction, _ = stitch_forecast_blocks(dataset, _prediction_bundle_v33(scores[take]))
        ranking, ranking_macro, _ = sequence_ranking_metrics(view, prediction, LABEL_COLUMNS)
        ranking = ranking.drop(columns='lead_ms').rename(columns={'event_ap_20ms': 'stitched_event_ap_20ms'})
        macro = ranking_macro.drop(columns='lead_ms').iloc[0].to_dict()
        macro['macro_stitched_event_ap_20ms'] = macro.pop('macro_event_ap_20ms')
        keys = dict(family=family, seed=seed, user=user, setup_device=setup_device,
                    setup_speed=setup_speed, test_device=test[0], test_speed=test[1],
                    relation=rq3_relation(setup, test))
        for tolerance in (20, 50):
            events, matches, coverage = rq3_decode(view, prediction, cutoffs, tolerance)
            stats, events, matches = _timing_tables_v33(events, matches, coverage)
            stats['missed_reference_fraction'] = stats['FN'] / max(stats['eligible_references'], 1)
            events['missed_reference_fraction'] = events['fn'] / events['reference_events'].replace(0, np.nan)
            true_positives = matches[matches['status'].eq('TP')]
            for lead in (0, 25, 50):
                column = f'reference_fraction_with_lead_at_least_{lead}ms'
                early = true_positives[true_positives['usable_lead_ms'].ge(lead)]
                stats[column] = len(early) / max(stats['eligible_references'], 1)
                events[column] = (events['event'].map(early.groupby('event').size()).fillna(0)
                                  / events['reference_events'].replace(0, np.nan))
            row_keys = dict(keys, tolerance_ms=tolerance)
            rows.append(dict(row_keys, **stats, **macro))
            event_rows.append(events.merge(ranking, on='event', validate='one_to_one').assign(
                **row_keys, threshold=cutoffs))
    return pd.DataFrame(rows), pd.concat(event_rows, ignore_index=True)


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `rq3_write_csv` (verbatim)
def rq3_write_csv(table, path):
    temporary = path.with_suffix('.tmp')
    table.to_csv(temporary, index=False)
    temporary.replace(path)


# Source: ProsGaitNet_S1_Run07_RQ3_Device_Speed_AdaBN.ipynb, Cell 9, `summarize_publication_rq3` (verbatim)
def summarize_publication_rq3(rows, output_dir):
    """Save paired profile contrasts, per-user results, and an equal-user table.

    Each supplied checkpoint/held-out-user pair must have a complete setup by
    scored-profile matrix at each reported tolerance. User and seed subsets are
    supported. Undefined metrics are skipped only where they are undefined.
    """
    metrics = list(RQ3_SUMMARY_METRICS)
    checkpoint_keys = ["family", "seed", "user"]
    setup_keys = ["setup_device", "setup_speed"]
    test_keys = ["test_device", "test_speed"]
    fold_keys = [*checkpoint_keys, "tolerance_ms"]
    pair_keys = [*fold_keys, *test_keys]
    cell_keys = [*pair_keys, *setup_keys]
    required = [*cell_keys, "relation", *metrics]

    if rows.empty or not rows.columns.is_unique or not set(required).issubset(rows.columns):
        raise ValueError("RQ3 summary requires nonempty rows with the expected columns.")
    paired = rows[required].copy()
    paired["tolerance_ms"] = pd.to_numeric(paired["tolerance_ms"], errors="raise")
    if paired[[*cell_keys, "relation"]].isna().any().any():
        raise ValueError("RQ3 profile metadata must be present for every row.")
    if not paired["family"].isin(["source_only", "population"]).all():
        raise ValueError("Unexpected RQ3 checkpoint family.")
    if not np.isfinite(paired["tolerance_ms"]).all() or paired["tolerance_ms"].le(0).any():
        raise ValueError("RQ3 matching tolerances must be finite and positive.")
    if paired.duplicated(cell_keys).any():
        duplicate = paired.loc[paired.duplicated(cell_keys), cell_keys].iloc[0].to_dict()
        raise ValueError(f"Duplicate RQ3 setup/scored-profile cell: {duplicate}")
    paired[metrics] = paired[metrics].apply(pd.to_numeric, errors="raise")
    if np.isinf(paired[metrics].to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError("RQ3 metric values may be undefined (NaN), but not infinite.")

    no_setup_device = paired["setup_device"].eq("none")
    no_setup_speed = paired["setup_speed"].eq("none")
    if (no_setup_device != no_setup_speed).any() or paired[test_keys].eq("none").any().any():
        raise ValueError("Only uncalibrated rows may use 'none' for both setup fields.")
    same_device = paired["setup_device"].eq(paired["test_device"])
    same_speed = paired["setup_speed"].eq(paired["test_speed"])
    expected_relation = np.select(
        [no_setup_device, same_device & same_speed, same_device, same_speed],
        RQ3_SUMMARY_RELATIONS[:-1],
        default="both",
    )
    if not paired["relation"].eq(expected_relation).all():
        raise ValueError("RQ3 relation labels disagree with the setup and scored profiles.")

    tolerance_counts = paired.groupby(checkpoint_keys)["tolerance_ms"].nunique()
    if not tolerance_counts.eq(paired["tolerance_ms"].nunique()).all():
        raise ValueError("Every supplied RQ3 checkpoint/user must include the same tolerances.")
    for fold, group in paired.groupby(fold_keys):
        devices = set(group["test_device"])
        speeds = set(group["test_speed"])
        if len(devices) != 3 or len(speeds) != 3:
            raise ValueError(f"Expected a three-device by three-speed scored grid for {fold}.")
        profiles = {(device, speed) for device in devices for speed in speeds}
        expected = {
            (*setup, *test)
            for setup in profiles | {("none", "none")}
            for test in profiles
        }
        observed = set(group[[*setup_keys, *test_keys]].itertuples(index=False, name=None))
        if observed != expected:
            raise ValueError(
                f"Incomplete RQ3 matrix for {fold}: "
                f"{len(expected - observed)} missing and {len(observed - expected)} unexpected cells."
            )

    paired["relation"] = pd.Categorical(
        paired["relation"], categories=RQ3_SUMMARY_RELATIONS, ordered=True
    )
    pair_index = pd.MultiIndex.from_frame(paired[pair_keys])
    deltas = []
    for control in ("uncalibrated", "matched"):
        comparison = paired.loc[paired["relation"].eq(control), [*pair_keys, *metrics]]
        comparison = comparison.set_index(pair_keys)[metrics].reindex(pair_index)
        difference = paired[metrics] - comparison.set_axis(paired.index)
        deltas.append(difference.add_prefix(f"delta_vs_{control}_"))
    paired = pd.concat([paired, *deltas], axis=1)
    value_columns = [*metrics, *(column for difference in deltas for column in difference)]

    profile_groups = paired.groupby([*pair_keys, "relation"], observed=True, sort=True)
    profile_summary = profile_groups[value_columns].mean()
    profile_summary["n_setups"] = profile_groups.size()
    profile_summary = profile_summary.reset_index()

    seed_groups = profile_summary.groupby([*fold_keys, "relation"], observed=True, sort=True)
    per_seed = seed_groups[value_columns].mean().reset_index()
    user_keys = ["family", "user", "tolerance_ms", "relation"]
    user_groups = per_seed.groupby(user_keys, observed=True, sort=True)
    per_user = user_groups[value_columns].mean()
    per_user["n_seeds"] = user_groups["seed"].nunique()
    per_user = per_user.reset_index()

    equal_groups = per_user.groupby(["family", "tolerance_ms", "relation"], observed=True, sort=True)
    equal_user = equal_groups[value_columns].mean()
    equal_user["n_users"] = equal_groups["user"].nunique()
    equal_user["min_seeds_per_user"] = equal_groups["n_seeds"].min()
    equal_user["max_seeds_per_user"] = equal_groups["n_seeds"].max()
    equal_user = equal_user.reset_index()

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paired.to_csv(destination / "rq3_profile_contrasts.csv", index=False)
    profile_summary.to_csv(destination / "rq3_profile_relation_summary.csv", index=False)
    per_user.to_csv(destination / "rq3_per_user.csv", index=False)
    equal_user.to_csv(destination / "rq3_equal_user_summary.csv", index=False)
    return equal_user


def transfer_evaluation(model, data, user, cutoffs, *, family, seed, output_dir, device, batch_size=256):
    """[ProsGaitNet2] Single-checkpoint version of Run 7 `run_publication_rq3`.

    Scores the uncalibrated model and nine 10-s personalization walks (one per prosthesis-speed profile)
    on the nine test profiles of `user`, with frozen thresholds `cutoffs`.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(data['archive_path'])
    metadata = {r['recording_id']: (r['device_condition'], r['metadata']['speed'])
                for r in manifest['recordings'] if r['domain'] == 'target'}
    full, profiles, setup_windows, audit = rq3_profile_views(data, user, metadata)
    domain = 'target' if family == 'population' else 'source'
    original_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    cutoffs = np.asarray(cutoffs, dtype=float)
    rows, events_all = [], []
    for setup in [None, *setup_windows]:
        model.load_state_dict(original_state)
        if setup is not None:
            rq3_recalibrate_bn(model, setup_windows[setup], domain, device)
        scores = _publication_forecast_scores(model, full, device, domain, batch_size)
        metrics, events = rq3_score_profiles(scores, profiles, cutoffs, setup, family, seed, user)
        rows.append(metrics)
        events_all.append(events)
    model.load_state_dict(original_state)
    rows, events_all = pd.concat(rows, ignore_index=True), pd.concat(events_all, ignore_index=True)
    rq3_write_csv(rows, output_dir / 'rq3_fold_profile_metrics.csv')
    rq3_write_csv(events_all, output_dir / 'rq3_per_event_by_profile.csv')
    rq3_write_csv(pd.DataFrame(audit), output_dir / 'setup_audit.csv')
    return rows, events_all
