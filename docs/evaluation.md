# Evaluation

`scripts/evaluate.py` scores trained checkpoints on held-out prosthesis users. Results go to
`results/<protocol>/<experiment>/seed_<s>/held_out_<T0x>/…`, and `scripts/summarize.py` produces cohort tables.

## 1. Model evaluation (protocols)

| Protocol | Question | Paper |
|---|---|---|
| `main` | Leave-one-user-out scoring. The first 10 s of the held-out user are reserved and excluded | Runs 1–6, 8; Table II |
| `common` | Same, but the 10-s personalization walks of all 9 prosthesis-speed profiles are excluded; scores 0, 10 and 90 s of personalization | Table I, Table III, Fig. 5 |
| `transfer` | Does a 10-s walk on one prosthesis/speed help on the others? | RQ3, Fig. 6 |
| `horizon` | Accuracy of 200/300/500-ms models per 100-ms lead band | Fig. 8 |

```bash
# ProsGaitNet (Table I rows "AdaBN + GRL" with 0 s, 10 s and 90 s)
python scripts/evaluate.py --config configs/prosgaitnet.yaml --protocol common --seeds 42 52 100 --held-out all

# Source only (RQ1): evaluates checkpoints/prosgaitnet/seed_*/source_pretrain/best.pt
python scripts/evaluate.py --config configs/source_pretrain.yaml --protocol common

# Component ablations
python scripts/evaluate.py --config configs/ablation_adabn_only.yaml --protocol common
python scripts/evaluate.py --config configs/ablation_grl_only.yaml --protocol common

# Label-budget arms (thresholds are selected on the training users' labeled validation interval)
python scripts/evaluate.py --config configs/label_budget.yaml --arm joint_population --budget 10 --protocol common

# Encoder ablation (Table II uses the main protocol)
python scripts/evaluate.py --config configs/ablation_cnn.yaml --protocol main

# A released model or any explicit checkpoint
python scripts/evaluate.py --checkpoint pretrained_models/prosgaitnet_seed42_heldout-T02.pt --held-out T02 --protocol common
```

Each evaluation folder contains:

| File | Content |
|---|---|
| `thresholds.json` | per-event decision thresholds (selected on validation, or frozen for personalization) |
| `validation_cutoff_search.csv` | F1 at ±20 ms for every candidate threshold 0.05…0.95 |
| `summary.csv` | one-row summary: ±20-ms metrics plus F1/precision/recall at ±50 ms, ranking metrics |
| `matching_tolerance_summary.csv` | full metrics at ±20 and ±50 ms (precision, recall, F1, MAE, bias, lead, FP/min) |
| `per_event.csv` | the same per event |
| `event_matches.csv` | every trigger and reference with its TP/FP/FN status and timing error |
| `ranking_per_event.csv`, `ranking_macro.csv` | frame AUROC/AP and event AP |
| `evaluation_contract.json` | model SHA-256, scoring-support hash, data fingerprints (re-runs are verified against it) |
| `personalized.pt` (`common`, 10 s / 90 s) | the personalized state dict |

## 2. Cross-subject evaluation

Every protocol is **leave-one-user-out** across the three prosthesis users. For a fold held out on T01, the
population adaptation used only T02's and T03's recordings, without labels. T01's data are never seen during
training; only its unlabeled personalization walk is used by the 10-s/90-s conditions. Use `--held-out all` (the
default) to score all folds, then aggregate:

```bash
python scripts/summarize.py --results results/common
```

Cohort statistics follow the paper: **average the seeds within each held-out user, then weight the users equally**
(mean ± SD across users).

## 3. Cross-domain evaluation

Two kinds of domain shift are evaluated:

**Unimpaired → prosthesis.** Compare `source_pretrain` (no adaptation) with the adapted configurations on the
same windows (`--protocol common`). Every `common` run scores identical windows, so differences are paired.

**Across walking speeds and prostheses (RQ3).**

```bash
python scripts/evaluate.py --config configs/prosgaitnet.yaml --protocol transfer --seeds 42 --held-out T02
```

For each of the user's 9 profiles, the model is personalized on that profile's 10-s walk and scored on all 9 test
profiles. The results are labeled `matched`, `speed_only` (same prosthesis, other speed), `device_only` (same speed,
other prosthesis), `both`, or `uncalibrated`. Output: `rq3_fold_profile_metrics.csv` and
`rq3_per_event_by_profile.csv`.

**Forecast horizon.**

```bash
python scripts/evaluate.py --config configs/horizon_300ms.yaml --protocol horizon
```

This scores each 100-ms lead band (10–100, 110–200, … ms) on target blocks reachable by every band. It covers
the non-personalized (0 s) condition. The paper's Fig. 8 additionally applies 90-s personalization
(notebook `ProsGaitNet_S1_Run10_Horizon_Personalized.ipynb`); that replay is not wrapped as a CLI.

## 4. Metrics calculation

Implemented in `src/evaluation/decoding.py`, `metrics.py` and `evaluate.py` (copied verbatim from the paper's
notebooks).

1. **Forecasts.** Every 100 ms the model outputs probabilities for the next 10 samples × 6 events.
2. **Thresholds.** For label-free models, each event's threshold is chosen on **source validation** by maximizing
   event F1 at ±20 ms over 0.05, 0.10, …, 0.95. Ties go to the threshold closest to 0.5, then the higher one.
   Labeled arms use the training users' labeled validation interval. Personalization keeps the thresholds fixed.
3. **Decoding.** Within each 100-ms block, take each event's highest score (the earliest on ties). Emit a trigger
   if it is ≥ the threshold and ≥ 100 ms after the previous trigger of that event in the same contiguous segment.
4. **Matching.** Triggers are matched one-to-one to the **original** annotated timestamps of the same event. The
   matching maximizes the number of matches, then minimizes total |error| (Hungarian algorithm), within ±tolerance.
5. **Counts.** TP = matched triggers, FP = unmatched triggers, FN = unmatched references. Only references inside
   scored segments count.
6. **Per event:** precision, recall, F1 = 2TP/(2TP+FP+FN). **Macro** values average the six events (the primary
   metric is macro F1 at ±50 ms).
7. **Timing.** MAE, RMSE and bias (predicted − reference) over matched events. Nominal lead = reference time −
   forecast issue time. "Before (%)" = matched references with lead ≥ 0 ms divided by all references.
8. **Averaged F1.** The mean of macro F1 at ±10, ±20, …, ±100 ms with the same triggers. The tolerance sweep is
   produced by the publication notebooks (`Publication_Sensitivity`); `evaluate.py` saves the ±20 and ±50 ms
   values.
9. **Statistics.** The paper's paired hierarchical bootstrap (2,000 replicates; resampling of conditions, seeds
   and 2-s blocks; Benjamini–Hochberg correction) is implemented in the notebook
   `ProsGaitNet_Figure5_Headline_Crossed_Bootstrap.ipynb` and is not part of this package.

## 5. Expected values

Published per-fold event macro F1 of the nine released checkpoints with `--protocol common` (paper Run 9; the
thresholds stored in each file are the paper's):

| Checkpoint | Held-out | F1 ±20 (0 / 10 / 90 s) | F1 ±50 (0 / 10 / 90 s) |
|---|---|---|---|
| `prosgaitnet_seed42_heldout-T01.pt` | T01 | 0.7250 / 0.6936 / 0.7060 | 0.9157 / 0.9138 / 0.9251 |
| `prosgaitnet_seed42_heldout-T02.pt` | T02 | 0.7677 / 0.7583 / 0.8000 | 0.8997 / 0.8743 / 0.9172 |
| `prosgaitnet_seed42_heldout-T03.pt` | T03 | 0.5750 / 0.6343 / 0.6363 | 0.7188 / 0.8016 / 0.8109 |
| `prosgaitnet_seed52_heldout-T01.pt` | T01 | 0.6652 / 0.6787 / 0.6193 | 0.8900 / 0.8971 / 0.9095 |
| `prosgaitnet_seed52_heldout-T02.pt` | T02 | 0.7306 / 0.6909 / 0.7593 | 0.8995 / 0.8259 / 0.9018 |
| `prosgaitnet_seed52_heldout-T03.pt` | T03 | 0.6351 / 0.6873 / 0.7282 | 0.8349 / 0.8586 / 0.8802 |
| `prosgaitnet_seed100_heldout-T01.pt` | T01 | 0.7312 / 0.6944 / 0.7106 | 0.8954 / 0.9013 / 0.9178 |
| `prosgaitnet_seed100_heldout-T02.pt` | T02 | 0.7109 / 0.6343 / 0.6996 | 0.8682 / 0.7496 / 0.8619 |
| `prosgaitnet_seed100_heldout-T03.pt` | T03 | 0.5909 / 0.6489 / 0.6787 | 0.8075 / 0.8237 / 0.8629 |

All nine were re-evaluated on a CPU. Seeds 42/T02, 42/T03 and 52/T01 reproduce every per-event count at ±20 and
±50 ms. In the other six folds, at most two events per evaluation differ by one trigger, so macro F1 differs by
≤ 1.4 × 10⁻⁴ (e.g., seed 52/T02 without personalization: 0.8996 instead of 0.8995 at ±50 ms). The cause is CPU vs
GPU arithmetic: the last float bits differ, which occasionally flips a trigger that sits exactly at a threshold.
Expect identical results on the same hardware type.
