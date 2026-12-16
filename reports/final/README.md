# METR-LA final test deliverables

The final comparison uses the five frozen forecasts from the team's formal test handoff under protocol v1.0. All five methods share the same 6,844 test origins, 207 sensors and observed target mask. The learned runs use seed 42. Persistence is deterministic. The data ID is `sha256:61a74eeffbe6f6c22d44ed1dbf02f3032ccd14ea88c09c61aa753f427e494219`. [Shared protocol](../../docs/protocol.md)

## Results and figures

| Artifact | Contents |
| --- | --- |
| [Results and Discussion](results-and-discussion.md) | Overall scores, spatial ablation, congestion scenarios, a fixed test example and literature context |
| [Official test metrics](test_metrics.csv) | 20 rows for five methods at 15, 30 and 60 minutes and pooled across all 12 steps |
| [Official scenario metrics](scenario_results.csv) | 30 rows for five methods, three leads and two observed endpoint scenarios |
| [Validation metrics](validation_metrics.csv) | 20 rows for cross-split comparison |
| [Ablation comparison](ablation_results.csv) and [transition error shares](transition_shares.csv) | Summaries derived from the unrounded scores |
| [Prediction ranges](prediction_ranges.csv) | Count of nonpositive and above-training-maximum outputs before masking |
| [Run index](run_index.csv) | Five run records with data ID, source code revisions, prediction paths and SHA-256 values |
| [Speed curve](speed_curve.png) and [congestion map](congestion_map.png) | The 30-minute test example for sensor 717468 at 07:30 local time on June 4, 2012 |
| [Forecast errors](forecast_errors.png) and [transition detail](congestion_transition.png) | Supporting plots for the pooled comparison and abrupt congestion analysis |
| [Case metadata](case.json), [curve rows](curve.csv) and [map points](map_points.csv) | One sensor-day of 226 rolling origins and one target snapshot of 207 sensors per panel |

In the official CSVs, `horizon_step` values `3`, `6` and `12` correspond to 15, 30 and 60 minutes. The `all12` row pools all observed target values across the 12 steps for each method. It contains 14,940,228 values per method. Each score is in mph and `n` is the number of valid sensor–origin pairs at a single lead. Bias is forecast minus observed speed.

## Rebuild the figures

Run from the repository root with Python 3.11 or later. The renderer reads the published CSVs and creates all four PNGs in the selected output directory.

```sh
python -m pip install "numpy>=1.26,<3" "matplotlib>=3.8,<4"
python -m reports.final.render_figures --out runs/final-figures
```

Figure rendering was checked with Python 3.11.13, NumPy 2.2.5 and Matplotlib 3.10.6. The committed case speed and map labels are used directly. The dotted line on the speed curve and the ring on each map panel mark the same target for sensor 717468. Every curve point is a separate forecast issued 30 minutes before its target. All map panels use the same sensor coordinates and state legend. Gray marks targets with unavailable observations or reference speeds. The case had zero missing station coordinates.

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
