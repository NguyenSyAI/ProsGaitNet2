# Figures

| File | Content | Source |
|---|---|---|
| `fig1_overview.png` | ProsGaitNet overview (graphical abstract) | manuscript Fig. 1 |
| `fig2_imu_placement_and_events.png` | IMU placement and gait-event definitions | manuscript Fig. 2 |
| `fig3_prostheses.png` | the three prostheses and sensor placement (participant 1) | manuscript Fig. 3 |
| `fig4_methods_overview.png` | data per fold, model, research questions, decoding example | manuscript Fig. 4 |
| `fig5_paired_contrasts.png` | paired contrasts with bootstrap CIs | manuscript Fig. 5 (statistics: notebook `ProsGaitNet_Figure5_Headline_Crossed_Bootstrap`) |
| `fig6_personalization_transfer.png` | effect of a 10-s personalization walk on each test prosthesis | manuscript Fig. 6 (Run 7 results) |
| `fig7_tolerance_sensitivity.png` | F1 and MAE versus matching tolerance | manuscript Fig. 7 |
| `fig8_forecast_horizon.png` | 100/200/300/500-ms horizons by lead band | manuscript Fig. 8 (results: `Run10_Horizon_Personalized`) |
| `data_pipeline.png` | raw CSV → `prepared_100hz` → splits → model | `python scripts/make_pipeline_figure.py` |
| `example_inference.png` | IMU, forecast probabilities and triggers for one recording | `python scripts/inference.py ... --plot` |

The manuscript figures were converted from the article's PDF figures to PNG (170 dpi) for display on GitHub.
The final layouts of Figs. 5–8 were drawn outside the publication notebooks (Matplotlib 3.10.9, according to the
PDF metadata). Their numbers come from the saved outputs of the runs and notebooks named above, except the three
"ProsGaitNet + *b* %" contrasts of Fig. 5 (see `docs/reproducibility.md`).
