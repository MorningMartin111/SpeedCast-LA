# METR-LA final test deliverables

The final comparison uses the five frozen forecasts from the team's formal test handoff under protocol v1.0. All five methods share the same 6,844 test origins, 207 sensors and observed target mask. The learned runs use seed 42. Persistence is deterministic. The data ID is `sha256:61a74eeffbe6f6c22d44ed1dbf02f3032ccd14ea88c09c61aa753f427e494219`. [Shared protocol](../../docs/protocol.md)

## Results and figures

| Artifact | Contents |
| --- | --- |
| [Results and Discussion](results-and-discussion.md) | Overall scores, spatial ablation, congestion scenarios, a fixed test example and literature context |
| [Official test metrics](test_metrics.csv) | 20 rows for five methods at 15, 30 and 60 minutes and pooled across all 12 steps |
| [Official scenario metrics](scenario_results.csv) | 30 rows for five methods, three leads and two observed endpoint scenarios |
| [Sustained-condition metrics](no_jam_metrics.csv) | 40 rows for five frozen methods, two interval groups with complete observations and four lead settings including all12 |
| [No-jam analysis](no_jam.py) | CPU analysis of sustained free flow and no congestion using the matching data bundle and frozen forecasts |
| [Validation metrics](validation_metrics.csv) | 20 rows for cross-split comparison |
| [Ablation comparison](ablation_results.csv) and [transition error shares](transition_shares.csv) | Summaries derived from the unrounded scores |
| [Prediction ranges](prediction_ranges.csv) | Count of nonpositive and above-training-maximum outputs before masking |
| [Run index](run_index.csv) | Five run records with data ID, source code revisions, prediction paths and SHA-256 values |
| [Speed curve](speed_curve.png) | Rolling 30-minute forecasts for sensor 717468 on June 4, 2012, marking the 07:30 target |
| [Congestion map](congestion_map.png) | Observed and forecast states at that same 07:30 target |
| [Forecast errors](forecast_errors.png) | Five-model MAE by lead and pooled across all 12 steps |
| [Transition detail](congestion_transition.png) | The concentration of STAEformer error on transitions and the fixed slowdown example |
| [Traffic-condition comparison](traffic_condition_comparison.png) | Five-model MAE and RMSE at 30 minutes in sustained free flow, no congestion and free-to-congested groups |
| [Spatial ablation by condition](spatial_ablation_by_condition.png) | Time-only minus full STGCN MAE at 15, 30 and 60 minutes for those three groups |
| [Case metadata](case.json), [curve rows](curve.csv) and [map points](map_points.csv) | One sensor-day of 226 rolling origins and one target snapshot of 207 sensors per panel |

The `horizon_step` values `3`, `6` and `12` correspond to 15, 30 and 60 minutes. In the [overall test table](test_metrics.csv), each method's `all12` row pools 14,940,228 observed forecast–target pairs across all 12 steps. The interval-specific `all12` rows in [no_jam_metrics.csv](no_jam_metrics.csv) pool only pairs that meet the condition through each horizon. At a single lead, `n` counts valid sensor–origin pairs. For `all12`, it counts the pooled forecast–target pairs. Errors are in mph and bias is forecast minus observed speed.

## Rebuild the figures

Run from the repository root with Python 3.11 or later. The renderer reads only the published CSV and JSON files and creates all six PNGs in the selected output directory. It needs no GPU, model weights, METR-LA download or private prediction archive. Choose a fresh output directory to preserve earlier figures.

```sh
python -m pip install "numpy>=1.26,<3" "matplotlib>=3.8,<4"
python -m reports.final.render_figures --out runs/final-figures
```

The original four figures were checked with Python 3.11.13, NumPy 2.2.5 and Matplotlib 3.10.6. The committed case speed and map labels are used directly. The dotted line on the speed curve and the ring on each map panel mark the same target for sensor 717468. Every curve point is a separate forecast issued 30 minutes before its target. All map panels use the same sensor coordinates and state legend. Gray marks targets with unavailable observations or reference speeds. The case had zero missing station coordinates. The two added figures read the full-precision interval and endpoint CSVs through the same renderer.

## Traffic conditions and spatial ablation

The interval analysis was added after the presentation using the same frozen forecasts. Sustained free flow requires every observed speed from origin through target to reach 80% of that sensor's training-period P85. No congestion requires 50%, allowing slowing. Missing readings or invalid references exclude an interval. Sustained free flow is nested within no congestion. The free-to-congested group uses endpoint states. The three groups overlap and do not cover every valid target.

At 30 minutes the groups contain 905,368, 1,053,068 and 12,857 sensor-origin pairs, respectively. STAEformer has the lowest MAE in all three. Time-only STGCN has the lowest RMSE under sustained free flow. STAEformer has the lowest RMSE in the broader no-congestion and free-to-congested groups. The spatial ablation plot defines positive reduction as time-only MAE minus full STGCN MAE. Full STGCN's 30-minute reductions are only 0.0032 mph under sustained free flow and 0.0666 mph under no congestion, compared with 6.7121 mph on free-to-congested pairs. These descriptive comparisons cover one training seed and models with different parameter counts, which limits attribution of the observed differences to spatial aggregation.

The 40-row CSV also reports signed bias and pooled scores. Each all12 interval score applies the condition separately through each horizon before pooling valid errors. Recomputing that analysis requires the matching bundle and all five original prediction packages. Redrawing its two figures requires only the public CSVs.

```sh
python -m reports.final.no_jam --data data/metr-la-v1 --runs runs/final-audit/runs --out runs/final-audit/no_jam_metrics.csv
```

Keep the error-share denominators distinct. The 27.66% figure is the free-to-congested share of the net reduction in total 30-minute absolute error from time-only to full STGCN. The 21.02% figure is that endpoint group's share of STAEformer's total 30-minute squared error. Neither is a share of independent traffic events.

## Trace the official scores

The test, validation, scenario and range CSVs carry the full-precision handoff values. The two primary figures use the handoff's fixed case extracts. The transition shares and portable run index come from the companion Results Supplement. For the paired ablation table, the MAE reduction is the temporal model's MAE minus the full model's MAE. The percentage uses temporal MAE as its denominator.

The evaluation worktree was `15548d30c0b39c43e7406576d655d1452f54f8aa`. The shared scorer was introduced at `9c261442b8ff049e2dabc1c9a4bcf8c31054618f`. Index paths are relative to the extracted team test handoff. Each run directory contains its `run.json`, and the trained runs also include their effective `config.json`. The indexed prediction and checkpoint hashes identify the frozen artifacts. The Persistence seed and checkpoint fields are blank. [Run index](run_index.csv)

For access to the indexed archives, use the team handoff. To replay scoring with that handoff and the matching bundle, copy the handoff's `runs/` tree into `runs/final-audit/runs/`. The example below writes the scores for STAEformer into that copy and creates a separate scenario report from the five saved predictions. Use the other indexed run directories to repeat the per-model scoring step.

```sh
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/final-audit/runs/staeformer/seed42 --split test
python -m traffic.viz.report --data data/metr-la-v1 --runs runs/final-audit/runs --split test --out runs/final-audit/case
```

The formal replay requires the project dependencies and the prepared METR-LA bundle. The final documentation and plots were assembled from the scored handoff. A fixture example is available for a small public check of the reporting pipeline. [Complete dependencies](../../requirements.txt) · [METR-LA bundle](../../docs/data.md) · [Fixture example](../demo/)

## Contributions

- Martin Zhang prepared the shared METR-LA data, trained STGCN and its temporal ablation, executed the locked STAEformer training, exported the three test forecasts and used the shared scorer for all five methods. [STGCN record](../models/stgcn.md)
- Alvin Chang provided the shared scorer and the saved DCRNN and Persistence test forecasts. [DCRNN and Persistence record](../models/dcrnn-persistence.md)
- David Lin implemented STAEformer and its training notebook, independently checked the formal validation result and locked the checkpoint with Martin. David implemented the congestion grouping and reporting, verified the final handoff tables and prepared these figures and discussion. [STAEformer record](../models/staeformer.md)
