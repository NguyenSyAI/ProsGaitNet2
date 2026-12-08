"""Event-level F1/precision/recall, timing errors, lead, and ranking metrics.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

from src.evaluation.decoding import extract_peaks, prediction_runs


# Source: ProsGaitNet_S1_Run08_Budget_100pct.ipynb, Cell 11, `sequence_ranking_metrics` (verbatim)
def sequence_ranking_metrics(dataset, predictions, event_names, input_samples=100,
                             tolerance_ms=20, minimum_spacing_ms=100):
    # Resolve from the embedded notebook namespace or import the local helper.
    runs_function = prediction_runs  # [ProsGaitNet2] local helpers (notebook fallback import removed)
    peaks_function = extract_peaks
    rows, curves = [], []
    for lead in range(predictions['probabilities'].shape[1]):
        runs = list(runs_function(dataset, predictions, lead, input_samples))
        if not runs:
            continue
        truth = np.concatenate([r['record']['event_hard'][r['targets']] for r in runs]).astype(int)
        scores = np.concatenate([r['probabilities'] for r in runs])
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite ranking scores.')
        for channel, event in enumerate(event_names):
            y, s = truth[:, channel], scores[:, channel]
            positive = int(y.sum())
            valid = 0 < positive < len(y)
            p, recall, _ = precision_recall_curve(y, s) if positive else ([], [], [])
            row = dict(lead_ms=10*(lead+1), event=event, frames=len(y),
                       positive_frames=positive, prevalence=float(y.mean()),
                       frame_auroc=float(roc_auc_score(y, s)) if valid else np.nan,
                       frame_ap=float(average_precision_score(y, s)) if positive else np.nan,
                       frame_auprc_trapezoid=float(auc(recall, p)) if positive else np.nan)
            # Candidate locations/NMS are fixed before sweeping confidence.
            candidates, references = [], {}
            for ri, run in enumerate(runs):
                t = run['time']
                refs = run['record']['event_references']
                refs = refs[(refs.event == event) &
                            (refs.original_time_ms >= t[0]-5) &
                            (refs.original_time_ms < t[-1]+5)]
                references[ri] = np.sort(refs.original_time_ms.to_numpy())
                ix = peaks_function(t, run['probabilities'][:, channel],
                                    0., minimum_spacing_ms)
                candidates.extend((float(run['probabilities'][i, channel]), ri, float(t[i])) for i in ix)
            candidates.sort(key=lambda x: (-x[0], x[1], x[2]))
            used = {ri: set() for ri in references}
            total_refs = sum(len(refs) for refs in references.values())
            labels, confidence = [], []
            for confidence_value, ri, time in candidates:
                errors = np.abs(references[ri] - time)
                available = [j for j in range(len(errors))
                             if j not in used[ri] and errors[j] <= tolerance_ms+1e-8]
                match = bool(available)
                if match:
                    used[ri].add(min(available, key=lambda j: (errors[j], j)))
                labels.append(int(match)); confidence.append(confidence_value)
            labels = np.asarray(labels, dtype=int)
            confidence = np.asarray(confidence)
            # Group tied scores; do not let arbitrary ordering improve AP.
            ends = np.r_[np.flatnonzero(np.diff(confidence) != 0), len(labels)-1] if len(labels) else np.array([], dtype=int)
            tp = np.cumsum(labels)[ends] if len(labels) else np.array([])
            ep = tp/(ends+1) if len(labels) else np.array([])
            er = tp/total_refs if total_refs else np.zeros(len(tp))
            event_ap = float(np.sum(np.diff(np.r_[0., er])*ep)) if total_refs else np.nan
            row.update(event_reference_count=total_refs, event_candidates=len(labels),
                       event_ap_20ms=event_ap,
                       event_max_recall_20ms=float(er[-1]) if len(er) and total_refs else (0. if total_refs else np.nan))
            rows.append(row)
            for precision_value, recall_value, threshold in zip(ep, er, confidence[ends]):
                curves.append(dict(lead_ms=10*(lead+1), event=event,
                                   threshold=threshold, precision=precision_value, recall=recall_value))
    table = pd.DataFrame(rows)
    summary = table.groupby('lead_ms')[['frame_auroc', 'frame_ap',
        'frame_auprc_trapezoid', 'event_ap_20ms']].mean().add_prefix('macro_').reset_index()
    summary['valid_auroc_classes'] = table.groupby('lead_ms').frame_auroc.count().to_numpy()
    summary['valid_ap_classes'] = table.groupby('lead_ms').frame_ap.count().to_numpy()
    return table, summary, pd.DataFrame(curves, columns=['lead_ms','event','threshold','precision','recall'])



# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 11, `_timing_tables_v33` (verbatim)
def _timing_tables_v33(per_event, matches, coverage, *, lead_offset_ms=0):
    """Recover the forecast issue time from the matched candidate's block."""
    matches = matches.merge(
        coverage[["recording", "run", "eligible_start_ms"]],
        on=["recording", "run"], how="left", validate="many_to_one",
    )
    first_target = matches.pop("eligible_start_ms") + 5
    bin_position = ((matches["predicted_time_ms"] - first_target) / 10).round()
    matches["issue_time_ms"] = first_target + (bin_position // 10) * 100 - 10 - lead_offset_ms
    matches["usable_lead_ms"] = matches["reference_time_ms"] - matches["issue_time_ms"]
    matched = matches[matches["status"].eq("TP")]
    error = matched["signed_error_ms"]
    lead = matched["usable_lead_ms"]
    tp, fp, fn = (int(per_event[column].sum()) for column in ("tp", "fp", "fn"))
    scored_frames = int(coverage["prediction_frames"].sum())
    scored_minutes = scored_frames / 6000
    per_event = per_event.assign(false_positives_per_minute=per_event["fp"] / scored_minutes)
    summary = dict(
        event_macro_precision=per_event["precision"].mean(),
        event_macro_recall=per_event["recall"].mean(),
        event_macro_f1=per_event["f1"].mean(),
        event_micro_f1=2 * tp / max(2 * tp + fp + fn, 1),
        TP=tp, FP=fp, FN=fn, scored_frames=scored_frames, scored_minutes=scored_minutes,
        eligible_references=tp + fn, false_positives_per_minute=fp / scored_minutes,
        matched_mae_ms=error.abs().mean(), matched_rmse_ms=np.sqrt(error.pow(2).mean()),
        matched_bias_ms=error.mean(), matched_median_usable_lead_ms=lead.median(),
        positive_lead_reference_fraction=lead.gt(0).sum() / max(tp + fn, 1),
    )
    return summary, per_event, matches
