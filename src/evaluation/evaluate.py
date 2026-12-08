"""Held-out evaluation: thresholds on validation, then block decoding and scoring at +/-20 and +/-50 ms.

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

from src.evaluation.decoding import (_prediction_bundle_v33, _score_block_forecast_cutoffs,
                                   event_timing_metrics, prediction_runs, stitch_forecast_blocks)
from src.evaluation.metrics import _timing_tables_v33, sequence_ranking_metrics
from src.utils.constants import LABEL_COLUMNS
from src.utils.io import atomic_ablation_json

# Data fingerprints recorded in every evaluation contract (set by src.datasets.load_study_data).
DATA_FINGERPRINTS = None


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 11, `_publication_forecast_scores` (verbatim)
def _publication_forecast_scores(model, dataset, device, domain, batch_size, *, forecast_steps=10):
    """One frozen forward pass per window, in dataset-index order."""
    if not len(dataset):
        raise ValueError(f'{domain} replay contains no eligible windows.')
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        pin_memory=torch.device(device).type == 'cuda')
    scores = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            x = batch['x'].to(device)
            logits = model(x, domain)['event_logits']
            if logits.shape != (len(x), forecast_steps, 6) or not torch.isfinite(logits).all():
                raise ValueError(f'Expected {forecast_steps} finite logits for each of six event channels.')
            scores.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(scores)



# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `_publication_window_support_sha256` (verbatim)
def _publication_window_support_sha256(dataset, *, include_scaler=True):
    """Hash the indexed windows, optionally including their normalization."""
    hashed = sha256(json.dumps(list(dataset.names)).encode())
    hashed.update(np.asarray(dataset.index).tobytes())
    if include_scaler:
        for value in (dataset.mean, dataset.std):
            hashed.update(np.asarray(value).tobytes())
    return hashed.hexdigest()


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `_publication_evaluation_identity` (verbatim)
def _publication_evaluation_identity(model, validation, test, *, seed, subject, save_predictions):
    """Bind cached scores to the frozen weights, indexed recordings, and policy."""
    weights = sha256()
    for name, value in model.state_dict().items():
        weights.update(name.encode())
        array = value.detach().cpu().contiguous().numpy()
        weights.update(str((array.shape, array.dtype)).encode())
        weights.update(array.tobytes())

    return dict(
        version='publication_block_forecast_v1', seed=int(seed), subject=subject,
        model_sha256=weights.hexdigest(),
        validation_support_sha256=_publication_window_support_sha256(validation),
        test_support_sha256=_publication_window_support_sha256(test), event_names=list(LABEL_COLUMNS),
        data_fingerprints=globals().get('DATA_FINGERPRINTS'),
        cutoff_candidates=np.round(np.arange(.05, .951, .05), 2).tolist(),
        tolerances_ms=[20, 50], minimum_nominal_leads_ms=[0, 25, 50],
        same_event_refractory_ms=100, save_predictions=bool(save_predictions),
    )


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `evaluate_publication_fold` (verbatim)
def evaluate_publication_fold(
    model, validation_dataset, test_dataset, directory, *, device, seed, subject,
    batch_size=256, save_predictions=False, validation_domain='source', fixed_cutoffs=None,
):
    """Use validation-selected or frozen cutoffs, then score both match tolerances."""
    if set(validation_dataset.names) & set(test_dataset.names):
        raise ValueError('Validation and held-out scoring must use disjoint recordings.')
    event_names = list(LABEL_COLUMNS)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    contract = _publication_evaluation_identity(
        model, validation_dataset, test_dataset, seed=seed, subject=subject,
        save_predictions=save_predictions,
    )
    if validation_domain not in ('source', 'target'):
        raise ValueError('Choose the BN domain for threshold validation.')
    if validation_domain != 'source':
        contract['validation_domain'] = validation_domain
    if fixed_cutoffs is not None:
        cutoffs = np.asarray(fixed_cutoffs, dtype=float)
        if cutoffs.shape != (len(event_names),) or not np.isin(cutoffs, contract['cutoff_candidates']).all():
            raise ValueError('Frozen cutoffs must be one value from the validation grid per event.')
        contract['fixed_cutoffs'] = cutoffs.tolist()
    manifest = directory / 'evaluation_contract.json'
    done = directory / 'evaluation_complete.json'
    summary_path = directory / 'summary.csv'
    if manifest.is_file() and json.loads(manifest.read_text()) != contract:
        raise ValueError(f'Changed model, data or evaluation policy: {directory}. Use a new run directory.')
    if done.is_file() and summary_path.is_file():
        return pd.read_csv(summary_path).iloc[0].to_dict()
    atomic_ablation_json(manifest, contract)

    def score(view, prediction, cutoffs, tolerance):
        return _score_block_forecast_cutoffs(
            view, prediction, cutoffs, event_names, tolerance, event_timing_metrics, prediction_runs,
        )

    if fixed_cutoffs is None:
        validation_scores = _publication_forecast_scores(
            model, validation_dataset, device, validation_domain, batch_size,
        )
        validation_view, validation_prediction, _ = stitch_forecast_blocks(
            validation_dataset, _prediction_bundle_v33(validation_scores),
        )
        validation_tables = []
        for value in contract['cutoff_candidates']:
            events, _, _ = score(validation_view, validation_prediction, np.full(6, value), 20)
            validation_tables.append(events.assign(threshold=value))
        validation_search = pd.concat(validation_tables, ignore_index=True)
        validation_search['distance_to_half'] = (validation_search['threshold'] - .5).abs()
        chosen = validation_search.sort_values(
            ['f1', 'distance_to_half', 'threshold'], ascending=[False, True, False],
        ).drop_duplicates('event').set_index('event')
        cutoffs = chosen.loc[event_names, 'threshold'].to_numpy()
        validation_search['selected'] = validation_search['threshold'].eq(
            validation_search['event'].map(chosen['threshold']),
        )
        validation_search.to_csv(directory / 'validation_cutoff_search.csv', index=False)
    atomic_ablation_json(directory / 'thresholds.json', dict(zip(event_names, cutoffs.tolist())))

    test_scores = _publication_forecast_scores(model, test_dataset, device, 'target', batch_size)
    test_view, test_prediction, support_keys = stitch_forecast_blocks(
        test_dataset, _prediction_bundle_v33(test_scores),
    )
    ranking, ranking_macro, curves = sequence_ranking_metrics(test_view, test_prediction, event_names)
    for table in (ranking, ranking_macro, curves):
        table.drop(columns='lead_ms', inplace=True, errors='ignore')
    ranking.rename(columns={
        'event_ap_20ms': 'stitched_event_ap_20ms',
        'event_max_recall_20ms': 'stitched_event_max_recall_20ms',
    }, inplace=True)
    ranking_macro.rename(columns={'macro_event_ap_20ms': 'macro_stitched_event_ap_20ms'}, inplace=True)

    summaries, event_tables, match_tables = [], [], []
    matched_coverage = None
    for tolerance in contract['tolerances_ms']:
        events, matches, coverage = score(test_view, test_prediction, cutoffs, tolerance)
        if matched_coverage is None:
            matched_coverage = coverage
        elif not coverage.equals(matched_coverage):
            raise ValueError('Match tolerance changed the scored reference support.')
        timings, events, matches = _timing_tables_v33(events, matches, coverage)
        true_positives = matches[matches['status'].eq('TP')]
        missing = max(timings['eligible_references'], 1)
        timings['missed_reference_fraction'] = timings['FN'] / missing
        events['missed_reference_fraction'] = events['fn'] / events['reference_events'].replace(0, np.nan)
        for lead in contract['minimum_nominal_leads_ms']:
            name = f'reference_fraction_with_lead_at_least_{lead}ms'
            early = true_positives[true_positives['usable_lead_ms'].ge(lead)]
            timings[name] = len(early) / missing
            counts = early.groupby('event').size()
            events[name] = events['event'].map(counts).fillna(0) / events['reference_events'].replace(0, np.nan)
        summaries.append(dict(tolerance_ms=tolerance, **timings))
        event_tables.append(events.assign(tolerance_ms=tolerance, threshold=cutoffs))
        match_tables.append(matches.assign(tolerance_ms=tolerance))

    for name, table in (
        ('per_event', pd.concat(event_tables, ignore_index=True)),
        ('event_matches', pd.concat(match_tables, ignore_index=True)),
        ('scored_coverage', matched_coverage),
        ('ranking_per_event', ranking), ('ranking_macro', ranking_macro),
        ('stitched_event_precision_recall_curves', curves),
        ('matching_tolerance_summary', pd.DataFrame(summaries)),
    ):
        table.to_csv(directory / f'{name}.csv', index=False)
    if save_predictions:
        np.savez_compressed(
            directory / 'forecast_scores.npz', probabilities=test_scores,
            window_index=test_dataset.index, recording_names=np.asarray(test_dataset.names),
            recording_and_target_index=support_keys, forecast_leads_ms=np.arange(10, 101, 10),
        )
    sensitivity = {f'{key}_at_50ms': value for key, value in summaries[1].items()
                   if key in ('event_macro_f1', 'event_macro_precision', 'event_macro_recall', 'TP', 'FP', 'FN')}
    summary = dict(
        seed=int(seed), subject=subject, test_support_sha256=contract['test_support_sha256'],
        **summaries[0], **ranking_macro.iloc[0].to_dict(), **sensitivity,
    )
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    atomic_ablation_json(done, dict(rows=1, summary=summary_path.name))
    return summary



# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 11, `_publication_cached_evaluation` (verbatim)
def _publication_cached_evaluation(directory, contract):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / 'evaluation_contract.json'
    summary_path = directory / 'summary.csv'
    if manifest.is_file() and json.loads(manifest.read_text()) != contract:
        raise ValueError(f'Changed model, data or evaluation policy: {directory}. Use a new run directory.')
    if manifest.is_file() and (directory / 'evaluation_complete.json').is_file() and summary_path.is_file():
        return pd.read_csv(summary_path).iloc[0].to_dict()
    atomic_ablation_json(manifest, contract)
    return None


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 11, `_score_publication_blocks` (verbatim)
def _score_publication_blocks(validation_dataset, test_dataset, validation_scores, test_scores,
                              directory, contract):
    """Score one nonoverlapping 100-ms lead band using the publication decoder."""
    event_names = contract['event_names']
    lead_offset_ms = contract.get('lead_offset_ms', 0)

    def score(view, prediction, cutoffs, tolerance):
        return _score_block_forecast_cutoffs(
            view, prediction, cutoffs, event_names, tolerance, event_timing_metrics, prediction_runs,
        )

    if 'fixed_cutoffs' not in contract:
        validation_view, validation_prediction, _ = stitch_forecast_blocks(
            validation_dataset, _prediction_bundle_v33(validation_scores),
        )
        validation_tables = []
        for value in contract['cutoff_candidates']:
            events, _, _ = score(validation_view, validation_prediction, np.full(6, value), 20)
            validation_tables.append(events.assign(threshold=value))
        validation_search = pd.concat(validation_tables, ignore_index=True)
        validation_search['distance_to_half'] = (validation_search['threshold'] - .5).abs()
        chosen = validation_search.sort_values(
            ['f1', 'distance_to_half', 'threshold'], ascending=[False, True, False],
        ).drop_duplicates('event').set_index('event')
        cutoffs = chosen.loc[event_names, 'threshold'].to_numpy()
        validation_search['selected'] = validation_search['threshold'].eq(
            validation_search['event'].map(chosen['threshold']),
        )
        validation_search.to_csv(directory / 'validation_cutoff_search.csv', index=False)
    else:
        cutoffs = np.asarray(contract['fixed_cutoffs'], dtype=float)
    atomic_ablation_json(directory / 'thresholds.json', dict(zip(event_names, cutoffs.tolist())))

    test_view, test_prediction, support_keys = stitch_forecast_blocks(
        test_dataset, _prediction_bundle_v33(test_scores),
    )
    ranking, ranking_macro, curves = sequence_ranking_metrics(test_view, test_prediction, event_names)
    for table in (ranking, ranking_macro, curves):
        table.drop(columns='lead_ms', inplace=True, errors='ignore')
    ranking.rename(columns={
        'event_ap_20ms': 'stitched_event_ap_20ms',
        'event_max_recall_20ms': 'stitched_event_max_recall_20ms',
    }, inplace=True)
    ranking_macro.rename(columns={'macro_event_ap_20ms': 'macro_stitched_event_ap_20ms'}, inplace=True)

    summaries, event_tables, match_tables = [], [], []
    matched_coverage = None
    for tolerance in contract['tolerances_ms']:
        events, matches, coverage = score(test_view, test_prediction, cutoffs, tolerance)
        if matched_coverage is None:
            matched_coverage = coverage
        elif not coverage.equals(matched_coverage):
            raise ValueError('Match tolerance changed the scored reference support.')
        timings, events, matches = _timing_tables_v33(events, matches, coverage, lead_offset_ms=lead_offset_ms)
        true_positives = matches[matches['status'].eq('TP')]
        missing = max(timings['eligible_references'], 1)
        timings['missed_reference_fraction'] = timings['FN'] / missing
        events['missed_reference_fraction'] = events['fn'] / events['reference_events'].replace(0, np.nan)
        for lead in contract['minimum_nominal_leads_ms']:
            name = f'reference_fraction_with_lead_at_least_{lead}ms'
            early = true_positives[true_positives['usable_lead_ms'].ge(lead)]
            timings[name] = len(early) / missing
            counts = early.groupby('event').size()
            events[name] = events['event'].map(counts).fillna(0) / events['reference_events'].replace(0, np.nan)
        summaries.append(dict(tolerance_ms=tolerance, **timings))
        event_tables.append(events.assign(tolerance_ms=tolerance, threshold=cutoffs))
        match_tables.append(matches.assign(tolerance_ms=tolerance))

    for name, table in (
        ('per_event', pd.concat(event_tables, ignore_index=True)),
        ('event_matches', pd.concat(match_tables, ignore_index=True)),
        ('scored_coverage', matched_coverage),
        ('ranking_per_event', ranking), ('ranking_macro', ranking_macro),
        ('stitched_event_precision_recall_curves', curves),
        ('matching_tolerance_summary', pd.DataFrame(summaries)),
    ):
        table.to_csv(directory / f'{name}.csv', index=False)
    if contract['save_predictions']:
        np.savez_compressed(
            directory / 'forecast_scores.npz', probabilities=test_scores,
            window_index=test_dataset.index, recording_names=np.asarray(test_dataset.names),
            recording_and_target_index=support_keys, forecast_leads_ms=np.arange(10, 101, 10) + lead_offset_ms,
            **({'source_input_window_index': test_dataset.index - [0, lead_offset_ms // 10]}
               if lead_offset_ms else {}),
        )
    sensitivity = {f'{key}_at_50ms': value for key, value in summaries[1].items()
                   if key in ('event_macro_f1', 'event_macro_precision', 'event_macro_recall', 'TP', 'FP', 'FN')}
    summary = dict(
        seed=contract['seed'], subject=contract['subject'], test_support_sha256=contract['test_support_sha256'],
        **summaries[0], **ranking_macro.iloc[0].to_dict(), **sensitivity,
    )
    summary_path = directory / 'summary.csv'
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    atomic_ablation_json(directory / 'evaluation_complete.json', dict(rows=1, summary=summary_path.name))
    return summary
