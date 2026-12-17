# From the publication notebooks to this repository

The paper's experiments were run as Google Colab notebooks (`ProsGaitNet_S1_Run01` … `Run10`). This repository
contains the **same functions, copied verbatim** into modules. Each copied function carries a header comment
naming its notebook and cell. Deliberate edits are marked `# [ProsGaitNet2]`:

- Fingerprints use Linux line endings on every OS.
- Data can be read from the prepared ZIP or folder.
- The cycle-audit loop is wrapped in a function, and its audit table is passed explicitly.
- The loss expressions are moved into `src/losses`.
- Globals are replaced by arguments.

Identical behaviour was verified (see [reproducibility.md](reproducibility.md)).

| Paper run / notebook | What it does | Repository |
|---|---|---|
| `ProsGaitNet_01_Dataset_Preparation` | raw CSV → `prepared_100hz` | `src/datasets/raw.py`, `src/datasets/prepare.py`, `scripts/prepare_data.py` |
| Run 1 `CNN_Only`, Run 2 `CNN_GRU` | encoder ablations | `configs/ablation_cnn*.yaml` + `scripts/train.py` |
| Run 3 `CNN_GRU_Attention` | source pretraining + population AdaBN + GRL | `configs/source_pretrain.yaml`, `configs/prosgaitnet.yaml`; `src/training/trainer.py::fit_publication` |
| Run 4 `Source_Only` | source-only evaluation | `scripts/evaluate.py --config configs/source_pretrain.yaml` |
| Run 5 `Population_BN_Only`, Run 6 `GRL_Only` | RQ2 components | `configs/ablation_adabn_only.yaml`, `configs/ablation_grl_only.yaml` |
| Run 7 `RQ3_Device_Speed_AdaBN` | transfer of a 10-s walk across speeds/prostheses | `src/evaluation/transfer.py`, `evaluate.py --protocol transfer` |
| Run 8 `Budget_010/050/100pct` | target-only, JS, JS + AdaBN + GRL | `src/datasets/budgets.py`, `src/training/budget.py`, `configs/label_budget.yaml` |
| Run 9 `Own_User_AdaBN_10s_90s` | 0/10/90-s personalization on common windows (Table I) | `src/datasets/calibration.py`, `src/evaluation/personalization.py`, `evaluate.py --protocol common` |
| Run 10 `Horizon_200/300/500ms` | horizon models and lead-band scoring | `src/datasets/splits.py::publication_horizon_*`, `src/evaluation/horizon.py`, `configs/horizon_*.yaml` |
| `Run10_Horizon_Personalized` | horizons with 90-s personalization (Fig. 8) | not packaged (notebook only) |
| `Tolerance_Sweep`, `Architecture_Tolerance_Sweep`, `Publication_Sensitivity` | ±10…±100-ms re-scoring | not packaged; `evaluate.py` saves ±20 and ±50 ms |
| `Figure5_Headline_Crossed_Bootstrap` | paired hierarchical bootstrap, Fig. 5 (its contrast list lacks the three "ProsGaitNet + *b* %" vs JS contrasts; see `docs/reproducibility.md`) | not packaged (notebook only) |

## Function index

| Module | Functions / classes (original names kept) |
|---|---|
| `src/models/prosgaitnet.py` | `ResidualBlock`, `DomainBatchNormV23`, `replace_bn_v23`, `ReverseGradientV23`, `EventEncoderV31`, `EventForecastV31`, `PublicationEncoder`, `PublicationForecast`, `PublicationHorizonForecast` |
| `src/datasets/windows.py` | `gap_intersections_v31`, `ForecastWindowsV31` |
| `src/datasets/records.py` | `ablation_data_fingerprint`, `load_prepared_records`, `read_manifest` |
| `src/datasets/splits.py` | `signal_scaler_v14`, `prepare_publication_data`, `publication_datasets`, `publication_horizon_datasets`, `publication_horizon_common_support`, `publication_horizon_band` |
| `src/datasets/budgets.py` | `_publication_budget_regions`, `_publication_budget_labels`, `_publication_budget_windows`, `_publication_budget_target_scaler`, `_publication_budget_calibration`, `publication_budget_datasets` |
| `src/datasets/calibration.py` | `publication_calibration_coverage`, `publication_calibration_view` |
| `src/datasets/prepare.py` | `resample_recordings`, `build_soft_labels`, `add_auxiliary_targets`, `audit_gait_cycles` |
| `src/training/trainer.py` | `initialize_target_statistics_v32`, `validation_horizon_v32`, `fit_publication`, `validate_publication_horizon`, `fit_publication_horizon` |
| `src/training/budget.py` | `publication_budget_epoch`, `fit_publication_budget`, helpers |
| `src/evaluation/decoding.py` | `prediction_runs`, `match_event_times`, `extract_peaks`, `event_timing_metrics`, `stitch_forecast_blocks`, `_score_block_forecast_cutoffs` |
| `src/evaluation/metrics.py` | `sequence_ranking_metrics`, `_timing_tables_v33` |
| `src/evaluation/evaluate.py` | `_publication_forecast_scores`, `_publication_evaluation_identity`, `evaluate_publication_fold`, `_score_publication_blocks` |
| `src/evaluation/personalization.py` | `rq3_recalibrate_bn`, `_publication_personalization_bn_buffers` |
| `src/evaluation/transfer.py` | `rq3_profile_views`, `rq3_score_profiles`, `summarize_publication_rq3`, `transfer_evaluation` |
| `src/evaluation/horizon.py` | `_publication_horizon_replay` |
