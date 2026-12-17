# Results

All numbers are leave-one-user-out results on the three prosthesis users: seeds 42, 52 and 100 are averaged
within each user, then the users are weighted equally (mean ± SD across users). Every value below was
**re-derived from the saved result files** of the published runs and matches the manuscript.

How to regenerate them: train with [training.md](training.md), then run

```bash
python scripts/evaluate.py --config <config> --protocol common   # Table I, Table III
python scripts/evaluate.py --config <config> --protocol main     # Table II
python scripts/summarize.py --results results/common
```

## Table I: held-out performance (F1, precision, recall at ±50 ms)

The scoring windows exclude all nine 10-s personalization walks of the held-out user (`--protocol common`).
Averaged F1 is the mean over tolerances ±10 … ±100 ms.

| RQ | Configuration | Labels | Personalization | Precision | Recall | F1 | MAE (ms) | Averaged F1 |
|---|---|---|---|---|---|---|---|---|
| 1 | Source only | 0 % | – | 0.962 ± 0.021 | 0.601 ± 0.067 | 0.700 ± 0.070 | 14.2 | 0.651 ± 0.067 |
| 2 | AdaBN | 0 % | – | 0.935 ± 0.061 | 0.655 ± 0.056 | 0.745 ± 0.067 | 13.3 | 0.698 ± 0.056 |
| 2 | GRL | 0 % | – | 0.969 ± 0.021 | 0.805 ± 0.051 | 0.871 ± 0.049 | 13.9 | 0.814 ± 0.049 |
| 2 | AdaBN + GRL | 0 % | – | 0.945 ± 0.051 | 0.799 ± 0.061 | 0.859 ± 0.062 | 13.9 | 0.806 ± 0.053 |
| 3 | AdaBN + GRL | 0 % | 10 s | 0.939 ± 0.051 | 0.791 ± 0.051 | 0.850 ± 0.048 | 13.7 | 0.799 ± 0.026 |
| 3 | **ProsGaitNet** (AdaBN + GRL) | **0 %** | **90 s** | 0.944 ± 0.052 | 0.844 ± 0.023 | **0.887 ± 0.033** | 13.8 | **0.833 ± 0.018** |
| 3 | GRL | 0 % | 90 s | 0.966 ± 0.023 | 0.810 ± 0.021 | 0.870 ± 0.024 | 13.7 | 0.813 ± 0.016 |
| 4 | Target only | 10 % | – | 0.442 ± 0.092 | 0.379 ± 0.131 | 0.339 ± 0.095 | 21.0 | 0.311 ± 0.090 |
| 4 | Target only | 50 % | – | 0.924 ± 0.053 | 0.655 ± 0.041 | 0.752 ± 0.017 | 13.5 | 0.711 ± 0.018 |
| 4 | Target only | 100 % | – | 0.937 ± 0.017 | 0.758 ± 0.140 | 0.827 ± 0.095 | 12.6 | 0.783 ± 0.077 |
| 4 | JS | 10 % | – | 0.978 ± 0.010 | 0.712 ± 0.035 | 0.800 ± 0.029 | 12.5 | 0.752 ± 0.034 |
| 4 | JS | 50 % | – | 0.988 ± 0.005 | 0.780 ± 0.044 | 0.855 ± 0.036 | 11.7 | 0.807 ± 0.032 |
| 4 | JS | 100 % | – | 0.979 ± 0.009 | 0.836 ± 0.048 | 0.889 ± 0.039 | 11.4 | 0.843 ± 0.030 |
| 4 | JS + AdaBN + GRL | 10 % | – | 0.946 ± 0.024 | 0.755 ± 0.099 | 0.831 ± 0.076 | 12.4 | 0.786 ± 0.061 |
| 4 | JS + AdaBN + GRL | 50 % | – | 0.975 ± 0.010 | 0.793 ± 0.084 | 0.862 ± 0.065 | 11.8 | 0.816 ± 0.055 |
| 4 | JS + AdaBN + GRL | 100 % | – | 0.963 ± 0.017 | 0.837 ± 0.057 | 0.887 ± 0.046 | 11.3 | 0.843 ± 0.026 |
| 4 | JS + AdaBN + GRL | 10 % | 90 s | 0.945 ± 0.054 | 0.801 ± 0.059 | 0.861 ± 0.051 | 13.1 | 0.809 ± 0.029 |
| 4 | JS + AdaBN + GRL | 50 % | 90 s | 0.970 ± 0.031 | 0.810 ± 0.072 | 0.872 ± 0.054 | 11.8 | 0.824 ± 0.036 |
| 4 | JS + AdaBN + GRL | 100 % | 90 s | 0.964 ± 0.032 | 0.858 ± 0.040 | 0.902 ± 0.032 | 11.5 | 0.857 ± 0.010 |

JS = joint supervised training (source labels + the labeled fraction of the two training users). "Labels" is the
annotated fraction of the training users' data; the held-out user is never annotated.

## Table II: encoder ablation (AdaBN + GRL, `--protocol main`, ±50 ms)

| Encoder | Precision | Recall | F1 | MAE (ms) | Averaged F1 |
|---|---|---|---|---|---|
| CNN | 0.949 ± 0.021 | 0.724 ± 0.081 | 0.798 ± 0.085 | 13.1 ± 0.7 | 0.753 ± 0.079 |
| CNN + GRU | 0.951 ± 0.046 | 0.787 ± 0.096 | 0.853 ± 0.081 | 13.7 ± 2.0 | 0.802 ± 0.078 |
| CNN + GRU + attention | 0.945 ± 0.051 | 0.797 ± 0.061 | 0.858 ± 0.062 | 14.0 ± 1.5 | 0.806 ± 0.053 |

## Table III: per-event F1 and timing MAE at ±50 ms

| Event | Source only F1 | MAE (ms) | ProsGaitNet F1 | MAE (ms) | JS (100 %) F1 | MAE (ms) |
|---|---|---|---|---|---|---|
| HS (heel strike) | 0.855 ± 0.059 | 11.0 | **0.955** ± 0.026 | 13.2 | 0.953 ± 0.032 | 10.6 |
| P1 (max. downward accel.) | 0.892 ± 0.025 | 15.9 | **0.936** ± 0.033 | 14.0 | 0.929 ± 0.041 | 8.8 |
| P2 (foot-flat) | 0.860 ± 0.049 | 19.4 | 0.849 ± 0.140 | 19.7 | **0.906** ± 0.071 | 21.8 |
| P3 (heel rise) | 0.423 ± 0.171 | 21.0 | **0.659** ± 0.139 | 20.8 | 0.603 ± 0.132 | 18.6 |
| P4 (max. upward accel.) | 0.676 ± 0.173 | 8.8 | 0.971 ± 0.013 | 10.0 | **0.986** ± 0.019 | 7.0 |
| TO (toe-off) | 0.494 ± 0.068 | 10.2 | 0.956 ± 0.024 | 9.7 | **0.957** ± 0.046 | 6.2 |
| Mean of six | 0.700 ± 0.070 | 14.4 | 0.887 ± 0.033 | 14.6 | 0.889 ± 0.039 | 12.2 |

## Personalization transfer across speeds and prostheses (RQ3, Fig. 6)

Mean change in F1 at ±50 ms from one 10-s personalization walk, relative to no personalization
(non-personalized F1 0.828):

| Walk recorded on | Same speed | Different speed |
|---|---|---|
| the test prosthesis | **+6.5** points | **+5.6** points |
| a different prosthesis | −2.8 points | −3.8 points |

The gain was largest on the PHHP prototype, where the non-personalized model was weakest. Personalization
should therefore be repeated whenever the prosthesis changes.

![Personalization transfer](../figures/fig6_personalization_transfer.png)

## Forecast horizon (Fig. 8, 10–100-ms lead band, 90-s personalization)

| Model horizon | F1 ±50 | Averaged F1 | MAE (ms) |
|---|---|---|---|
| 100 ms | 0.888 | 0.833 | 13.8 |
| 200 ms | 0.872 | 0.812 | 14.8 |
| 300 ms | 0.855 | 0.789 | 16.8 |
| 500 ms | 0.738 | 0.672 | 21.6 |

Longer horizons reduce accuracy even for imminent events, so the horizon should match the device latency rather
than be maximized.

![Horizon](../figures/fig8_forecast_horizon.png)

## Paired contrasts (Fig. 5)

![Paired contrasts](../figures/fig5_paired_contrasts.png)

Selected contrasts (F1 at ±50 ms, points; 95 % paired hierarchical-bootstrap CI):

| Contrast | Gain | 95 % CI |
|---|---|---|
| AdaBN + GRL vs source only | +15.9 | 7.1 to 28.4 |
| GRL added to AdaBN | +11.4 | 7.7 to 16.2 |
| 90-s personalization of AdaBN + GRL | +2.9 | 1.1 to 5.0 |
| ProsGaitNet vs source only | +18.8 | 9.5 to 31.6 |
| ProsGaitNet vs JS (100 % labels) | −0.2 | −2.2 to 1.9 |
| JS vs target only (10 % labels) | +46.1 | 41.0 to 51.4 |
| ProsGaitNet + 10 % vs JS (10 % labels) | +6.1 | 3.6 to 9.1 |
| ProsGaitNet + 50 % vs JS (50 % labels) | +1.7 | −0.3 to 4.1 |
| ProsGaitNet + 100 % vs JS (100 % labels) | +1.3 | −1.0 to 4.0 |

ProsGaitNet + *b* % is the full pipeline trained with the same labels as JS: JS + AdaBN + GRL with *b* % of the
training users' labels, followed by 90-s personalization. The bootstrap notebook does not contain these three
contrasts; they were reproduced by adding them to its RQ4 family with the same procedure
([reproducibility.md](reproducibility.md)).
