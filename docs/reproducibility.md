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
| `--protocol common`, seed 42 / T02 | F1 ±50: 0.8997 / 0.8743 / 0.9172 at 0 / 10 / 90 s, identical to the paper's logs |
| Personalized BatchNorm statistics | within 2.7 × 10⁻⁶ of the published `personalized.pt` |
| `--protocol transfer`, seed 42 / T02 | 1,073 of 1,080 per-profile count rows identical; 7 differ by one trigger (CPU/GPU rounding) |
| Inference script vs notebook decoder | 7,119 / 7,119 identical triggers |
| One epoch of training (source pretraining, population AdaBN + GRL, JS + AdaBN + GRL), same seed, CPU, vs the notebook code | **bit-identical weights** (max difference 0.0) for all three trainers |

The published cohort tables were also re-derived from the saved result files: Table I (all precision, recall,
F1, MAE, averaged-F1 values and SDs), Table II and Table III (F1 and MAE). See [results.md](results.md).

## Reproducing the paper from scratch

```bash
bash scripts/reproduce_paper.sh            # all stages, in order (long)
```

The script lists every command; run stages individually as needed. Expected outputs and their paper
counterparts are listed in [results.md](results.md).

## Known differences and limitations

- **Checkpoint availability.** The released folder contains 3 of the 9 ProsGaitNet population checkpoints (see
  `pretrained_models/README.md`). The rest require retraining or the authors' full archive.
- **Hardware rounding.** CPU vs GPU arithmetic can flip a trigger that sits exactly at a threshold, which changes
  per-event counts by ±1. Cohort metrics change in the 3rd–4th decimal at most.
- **Not packaged as CLI:** the paired hierarchical bootstrap (Fig. 5 CIs and p-values), the tolerance sweep to
  ±100 ms, and the personalized horizon replay. They remain in the publication notebooks.
