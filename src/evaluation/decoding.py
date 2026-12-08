"""Block decoding of 100-ms forecasts into event triggers and one-to-one matching to reference events.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `metric_counts` (verbatim)
def metric_counts(tp, fp, fn):
    return dict(precision=tp/max(tp+fp, 1), recall=tp/max(tp+fn, 1),
                f1=2*tp/max(2*tp+fp+fn, 1), tp=int(tp), fp=int(fp), fn=int(fn))


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `prediction_runs` (verbatim)
def prediction_runs(dataset, predictions, lead_index, input_samples=100):
    """Yield one uninterrupted recording-local timeline at a fixed lead."""
    for ri, name in enumerate(dataset.names):
        positions = np.flatnonzero(dataset.index[:, 0] == ri)
        if not len(positions):
            continue
        starts = dataset.index[positions, 1]
        if np.any(np.diff(starts) <= 0):
            raise ValueError('Evaluation windows must be ordered and unique.')
        # Break at every excluded window: never bridge invalid regions.
        groups = np.split(np.arange(len(starts)), np.flatnonzero(np.diff(starts) != 1)+1)
        record = dataset.recordings[name]
        for run_number, group in enumerate(groups):
            targets = starts[group] + input_samples + lead_index
            yield dict(recording=name, run=run_number, record=record,
                       targets=targets, time=record['time_ms'][targets],
                       probabilities=predictions['probabilities'][positions[group], lead_index],
                       phase=predictions['phase'][positions[group], lead_index],
                       eventness=predictions['eventness'][positions[group], lead_index])


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `match_event_times` (verbatim)
def match_event_times(predicted, reference, tolerance_ms):
    """Maximum-cardinality, then minimum-total-absolute-error one-to-one matching."""
    predicted, reference = np.asarray(predicted), np.asarray(reference)
    if not len(predicted) or not len(reference):
        return [], list(range(len(predicted))), list(range(len(reference)))
    error = np.abs(predicted[:, None]-reference[None, :])
    # Make losing any possible match more costly than all timing errors combined.
    penalty = (len(predicted)+len(reference)+1)*(tolerance_ms+1)
    real_cost = np.where(error <= tolerance_ms+1e-8, error, 2*penalty)
    cost = np.concatenate([real_cost, np.full((len(predicted),len(predicted)), penalty)], axis=1)
    rows, columns = linear_sum_assignment(cost)
    pairs = [(int(i),int(j)) for i,j in zip(rows,columns)
             if j < len(reference) and error[i,j] <= tolerance_ms+1e-8]
    used_p, used_r = {i for i,j in pairs}, {j for i,j in pairs}
    return pairs, [i for i in range(len(predicted)) if i not in used_p], [j for j in range(len(reference)) if j not in used_r]


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `extract_peaks` (verbatim)
def extract_peaks(time_ms, scores, threshold, minimum_spacing_ms=100):
    if not len(time_ms):
        return np.empty(0,dtype=int)
    # Pad so eligible-region endpoints can be candidates rather than silently missed.
    distance = max(1,int(np.ceil(minimum_spacing_ms/10)))
    indices, _ = find_peaks(np.r_[-np.inf,scores,-np.inf], height=threshold, distance=distance)
    return indices-1


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `event_timing_metrics` (verbatim)
def event_timing_metrics(dataset, predictions, lead_index, thresholds, event_names,
                         tolerance_ms=20, minimum_spacing_ms=100, input_samples=100):
    counts = np.zeros((len(event_names),3),dtype=np.int64)
    details, coverage = [], []
    for run in prediction_runs(dataset,predictions,lead_index,input_samples):
        t, record = run['time'], run['record']
        # Reference eligibility is defined by prediction coverage, independently of predictions.
        # Half-grid-cell boundaries handle exact off-grid reference times.
        start, end = t[0]-5, t[-1]+5
        refs = record['event_references']
        eligible = refs[(refs.original_time_ms >= start) & (refs.original_time_ms < end)]
        coverage.append(dict(recording=run['recording'],run=run['run'],
                             eligible_start_ms=start,eligible_end_ms=end,
                             prediction_frames=len(t),eligible_reference_events=len(eligible)))
        for channel,event in enumerate(event_names):
            reference = np.sort(eligible.loc[eligible.event==event,'original_time_ms'].to_numpy())
            peaks = extract_peaks(t,run['probabilities'][:,channel],thresholds[channel],minimum_spacing_ms)
            predicted = t[peaks]
            pairs, extra, missed = match_event_times(predicted,reference,tolerance_ms)
            counts[channel] += [len(pairs),len(extra),len(missed)]
            common = dict(recording=run['recording'],run=run['run'],event=event)
            for pi,rj in pairs:
                details.append(dict(common,status='TP',reference_time_ms=float(reference[rj]),
                    predicted_time_ms=float(predicted[pi]),signed_error_ms=float(predicted[pi]-reference[rj]),
                    probability=float(run['probabilities'][peaks[pi],channel])))
            for pi in extra:
                details.append(dict(common,status='FP',reference_time_ms=np.nan,
                    predicted_time_ms=float(predicted[pi]),signed_error_ms=np.nan,
                    probability=float(run['probabilities'][peaks[pi],channel])))
            for rj in missed:
                details.append(dict(common,status='FN',reference_time_ms=float(reference[rj]),
                    predicted_time_ms=np.nan,signed_error_ms=np.nan,probability=np.nan))
    detail = pd.DataFrame(details,columns=['recording','run','event','status',
                         'reference_time_ms','predicted_time_ms','signed_error_ms','probability'])
    rows = []
    for event,(tp,fp,fn) in zip(event_names,counts):
        errors = detail.loc[(detail.event==event)&(detail.status=='TP'),'signed_error_ms'].to_numpy()
        row = dict(event=event,**metric_counts(int(tp),int(fp),int(fn)),reference_events=int(tp+fn))
        row.update(matched_mae_ms=float(np.abs(errors).mean()) if len(errors) else np.nan,
                   matched_rmse_ms=float(np.sqrt(np.mean(errors**2))) if len(errors) else np.nan,
                   matched_bias_ms=float(errors.mean()) if len(errors) else np.nan,
                   matched_abs_error_p95_ms=float(np.percentile(np.abs(errors),95)) if len(errors) else np.nan)
        # Denominator includes ALL eligible reference events, including misses.
        for tolerance in (0,10,20):
            row[f'reference_detected_within_{tolerance}ms'] = int((np.abs(errors)<=tolerance+1e-8).sum())/max(int(tp+fn),1)
        rows.append(row)
    return pd.DataFrame(rows), detail, pd.DataFrame(coverage)


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `stitch_forecast_blocks` (verbatim)
def stitch_forecast_blocks(dataset, predictions, input_samples=100, forecast_steps=10):
    index=np.asarray(dataset.index)
    if predictions['probabilities'].shape != (len(index),forecast_steps,6):
        raise ValueError('Expected one [10,6] event forecast per indexed input window.')
    targets=index[:,1,None]+input_samples+np.arange(forecast_steps)[None,:]
    recording_indices=np.repeat(index[:,0],forecast_steps)
    if np.any(np.diff(recording_indices)<0):
        raise ValueError('Evaluation recording indices must be ordered.')
    targets=targets.reshape(-1)
    keys=np.column_stack([recording_indices,targets])
    if len(np.unique(keys,axis=0))!=len(keys):
        raise ValueError('Forecast blocks overlap: duplicate recording/timestamp predictions.')
    for ri in np.unique(recording_indices):
        positions=recording_indices==ri
        if np.any(np.diff(targets[positions])<=0):
            raise ValueError('Forecast blocks must be ordered within each recording.')
        t=dataset.recordings[dataset.names[ri]]['time_ms'][targets[positions]]
        if len(t)>1 and np.any(np.diff(t)<10-1e-5):
            raise ValueError('Nonmonotonic/non-100-Hz output grid.')
    view=SimpleNamespace(recordings=dataset.recordings,names=dataset.names,
        mean=dataset.mean,std=dataset.std,
        index=np.column_stack([recording_indices,targets-input_samples]))
    stitched=dict(probabilities=predictions['probabilities'].reshape(-1,1,6),
        phase=predictions['phase'].reshape(-1,1,2),
        eventness=predictions['eventness'].reshape(-1,1))
    for value in stitched.values():
        if not np.isfinite(value).all():raise ValueError('Nonfinite predictions.')
    return view,stitched,keys


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `_score_block_forecast_cutoffs` (verbatim)
def _score_block_forecast_cutoffs(view, prediction, cutoffs, event_names, tolerance, score_events, runs):
    """Issue at most one peak per event per block, then score issued peaks."""
    timeline = prediction["probabilities"]
    accepted_scores = np.full_like(timeline, -1.0)
    offset = 0
    event_indices = np.arange(len(event_names))
    for run in runs(view, prediction, 0):
        times = run["time"]
        if len(times) % 10 or not np.allclose(np.diff(times), 10, rtol=0, atol=1e-5):
            raise ValueError("Block decoding requires intact ten-bin forecasts on a 100-Hz grid.")
        blocks = run["probabilities"].reshape(-1, 10, len(event_names))
        # Highest local peak, including edges. Equal maxima select the earlier bin.
        positions = np.argmax(blocks, axis=1)
        last_accepted = np.full(len(event_names), -np.inf)
        for block, peak_positions in enumerate(positions):
            rows = 10 * block + peak_positions
            peak_times = times[rows]
            scores = blocks[block, peak_positions, event_indices]
            accept = (scores >= cutoffs) & (peak_times - last_accepted >= 100 - 1e-8)
            accepted_scores[offset + rows[accept], 0, event_indices[accept]] = scores[accept]
            last_accepted[accept] = peak_times[accept]
        offset += len(times)
    if offset != len(timeline):
        raise ValueError("Timeline does not match the scored forecast blocks.")

    # Preserve accepted scores at their raw bin times. The existing event
    # extractor/matcher then reads these isolated candidates with no new NMS.
    return score_events(
        view, dict(prediction, probabilities=accepted_scores), 0,
        np.zeros(len(event_names)), event_names,
        tolerance_ms=tolerance, minimum_spacing_ms=0,
    )


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `_prediction_bundle_v33` (verbatim)
def _prediction_bundle_v33(probabilities):
    shape = probabilities.shape[:2]
    return {
        "probabilities": probabilities,
        "phase": np.zeros((*shape, 2), dtype=np.float32),
        "eventness": np.zeros(shape, dtype=np.float32),
    }
