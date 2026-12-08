"""Lead-band scoring of 200/300/500-ms horizon models on common target blocks.

Functions marked `(verbatim)` were copied unchanged from the publication notebooks so that this
package reproduces the published numbers exactly. Edits are marked `# [ProsGaitNet2]`.
"""

import numpy as np

from src.datasets.splits import publication_horizon_band
from src.evaluation.evaluate import (_publication_cached_evaluation, _publication_evaluation_identity,
                                   _publication_forecast_scores, _publication_window_support_sha256,
                                   _score_publication_blocks)


# Source: ProsGaitNet_S1_Run10_Horizon_300ms.ipynb, Cell 13, `_publication_horizon_replay` (verbatim)
def _publication_horizon_replay(model, validation, test, val_support, test_support, directory,
                                *, horizon_ms, seed, subject, device, save_predictions=False):  # [ProsGaitNet2]
    """Replay on full-span anchors once, then decode each lead band separately."""
    validation_bands = []
    test_bands = []
    contracts = []
    summaries = []
    for band in range(horizon_ms // 100):
        validation_view, _ = publication_horizon_band(validation, None, val_support, band)
        test_view, _ = publication_horizon_band(test, None, test_support, band)
        offset = test_view.nominal_issue_shift_ms
        start, stop = offset + 10, offset + 100
        output = directory / f'lead_{start:03d}_{stop:03d}ms'
        contract = _publication_evaluation_identity(
            model, validation_view, test_view, seed=seed, subject=subject, save_predictions=save_predictions,
        )
        contract.update(
            version='s1_horizon_common_support_v1', horizon_ms=horizon_ms,
            lead_start_ms=start, lead_end_ms=stop, lead_offset_ms=offset,
            validation_anchor_sha256=_publication_window_support_sha256(validation),
            test_anchor_sha256=_publication_window_support_sha256(test),
            eligibility_ms=500,
        )
        validation_bands.append(validation_view)
        test_bands.append(test_view)
        contracts.append((output, contract))
        summaries.append(_publication_cached_evaluation(output, contract))

    if any(summary is None for summary in summaries):
        model.to(device)
        steps = horizon_ms // 10
        val_scores = _publication_forecast_scores(model, validation, device, 'source', 256, forecast_steps=steps)
        test_scores = _publication_forecast_scores(model, test, device, 'target', 256, forecast_steps=steps)
        if save_predictions:
            complete_path = directory / 'forecast_scores_all_leads.npz'
            temporary = directory / 'forecast_scores_all_leads.tmp.npz'
            np.savez_compressed(
                temporary, probabilities=test_scores, window_index=test.index,
                recording_names=np.asarray(test.names), forecast_leads_ms=np.arange(1, steps + 1) * 10,
                common_target_block_index=test_support['target_block_index'],
                common_band_anchor_rows=test_support['anchor_rows'][:horizon_ms // 100],
            )
            temporary.replace(complete_path)
        for band, (output, contract) in enumerate(contracts):
            if summaries[band] is not None:
                continue
            _, val_band = publication_horizon_band(validation, val_scores, val_support, band)
            _, test_band = publication_horizon_band(test, test_scores, test_support, band)
            summaries[band] = _score_publication_blocks(
                validation_bands[band], test_bands[band], val_band, test_band, output, contract,
            )
    else:
        print(f'Already scored | {horizon_ms} ms | seed {seed} | {subject}', flush=True)
    return summaries  # [ProsGaitNet2]
