# Reproducibility

## Environment

| Item | Paper experiments | Verification of this repository |
|---|---|---|
| Hardware | Google Colab GPU runtime (GPU model not recorded) | Windows 11 laptop CPU |
| GPU | 1 CUDA GPU per notebook run | none (CPU) |
| CUDA | not recorded (Colab default at the time) | – |
| Python | Colab default (not recorded) | 3.10.19 |
| PyTorch | not recorded | 2.10.0 (CPU) |
| NumPy / pandas | not recorded | 2.2.6 / 2.3.3 |
| SciPy / scikit-learn | not recorded | 1.15.3 / 1.7.2 |
| Other | matplotlib, pyyaml, gdown | 3.x, 6.0.4, 6.5.2 |

**Minimum hardware.** Any machine with 8 GB RAM runs inference and evaluation on CPU. Training is practical on
CPU (about 2–4 min per epoch, 15–50 epochs per fit). A CUDA GPU with ≥ 2 GB memory reduces this to seconds per
epoch. Reproducing every configuration of the paper requires about 170 fits (9 source pretrainings, 45 adaptation fits, 81 label-budget fits, 36 horizon fits). Plan GPU hours accordingly,
or use `scripts/launch_grid.py` to run fits in parallel across GPUs.

**Assumption.** CUDA and PyTorch versions of the original runs were not recorded. Any PyTorch ≥ 2.0 with a
matching CUDA 11.8/12.x build is expected to work. GPU and CPU results agree to the 3rd–4th decimal (see below).

## Determinism

- Every fit seeds Python, NumPy and Torch with the run seed. The data loaders use dedicated generators
  (`seed` for source, `seed+1` for target), and cuDNN runs in deterministic mode.
- Resume restores every RNG state, so an interrupted run continues bit-identically on the same hardware.
- Contracts (`run_contract.json`, `evaluation_contract.json`) bind outputs to the config, the data fingerprints,
  the initialization hash and the scoring windows. Re-runs with changed inputs stop instead of mixing results.

## What was verified

All checks compare this repository's code with the publication notebooks and their saved outputs.

| Check | Result |
|---|---|
| Rebuild `prepared_100hz` from the raw CSVs (`scripts/prepare_data.py`) | fingerprints identical to the published `manifest.json` (54/54 recordings) |
| Fixed split and scaler | identical to the published contracts (scaler difference 0.0) |
| Window counts | 34,574 source-training / 8,851 validation windows, as in the training logs |
| Load all 181 published checkpoints into `src.models` | 181/181 strict loads |
| Re-evaluate a published population checkpoint (`--protocol main`) | identical thresholds and per-event tables; probabilities within 3 × 10⁻⁴ (GPU vs CPU) |
| Nine released checkpoints vs the run archive | weights = the run's `best.pt` (SHA-256 recorded in each file); thresholds identical to each fold's original `thresholds.json`; the repository and deployment-kit loaders give identical probabilities |
| `--protocol common` on all 9 population checkpoints (0 / 10 / 90 s) and all 9 source-only checkpoints (0 s), vs the published Run 9 table | 412 of 432 per-event count rows (±20 and ±50 ms) identical; 20 differ by one trigger (CPU/GPU rounding); macro F1 within 1.4 × 10⁻⁴; seed 42 / T02 F1 ±50 0.8997 / 0.8743 / 0.9172, identical |
| Personalized BatchNorm statistics | within 2.7 × 10⁻⁶ of the published `personalized.pt` |
| `--protocol transfer`, seed 42 / T02 | 1,073 of 1,080 per-profile count rows identical; 7 differ by one trigger (CPU/GPU rounding) |
| Inference script vs notebook decoder | 7,119 / 7,119 identical triggers |
| One epoch of training (source pretraining, population AdaBN + GRL, JS + AdaBN + GRL), same seed, CPU, vs the notebook code | **bit-identical weights** (max difference 0.0) for all three trainers |
| Paired hierarchical bootstrap (notebook code re-run on the saved block counts: 2,000 replicates, seed 42, 2-s blocks) | 264 / 264 rows of the published `paired_contrasts_crossed_bootstrap.csv` identical (max difference 0.0) |

The published cohort tables were also re-derived from the saved result files: Table I (all precision, recall,
F1, MAE, averaged-F1 values and SDs), Table II and Table III (F1 and MAE). See [results.md](results.md).

The three "ProsGaitNet + *b* %" vs JS contrasts of Fig. 5 (JS + AdaBN + GRL with 90-s personalization vs JS, at
10/50/100 % labels) are not in the bootstrap notebook's contrast list. Adding them to the notebook's RQ4 family,
with the same procedure, reproduces the manuscript values (+6.1, +1.7 and +1.3 points; see
[results.md](results.md)).

## Reproducing the paper from scratch

```bash
bash scripts/reproduce_paper.sh            # all stages, in order (long)
```

The script lists every command; run stages individually as needed. Expected outputs and their paper
counterparts are listed in [results.md](results.md).

## Known differences and limitations

- **Checkpoint availability.** All 9 ProsGaitNet population checkpoints are released (see
  `pretrained_models/README.md`). Source-only, ablation, label-budget and horizon checkpoints are not; they
  require retraining or the authors' full archive.
- **Hardware rounding.** CPU vs GPU arithmetic can flip a trigger that sits exactly at a threshold, which changes
  per-event counts by ±1. For the nine released checkpoints, cohort F1 means change by ≤ 3 × 10⁻⁵. Two printed
  Table I values sit on a rounding boundary and print differently after a CPU re-evaluation: AdaBN + GRL MAE
  without personalization (13.94993 → 13.95003 ms, printed 13.9 → 14.0) and the ProsGaitNet F1 SD
  (0.03349 → 0.03350, printed 0.033 → 0.034).
- **Not packaged as CLI:** the paired hierarchical bootstrap (Fig. 5 CIs and p-values), the tolerance sweep to
  ±100 ms, and the personalized horizon replay. They remain in the publication notebooks.
