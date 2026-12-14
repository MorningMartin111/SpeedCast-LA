# STAEformer and congestion analysis

The model follows Liu et al.'s STAEformer design. Three temporal attention blocks mix the historical steps of each sensor, and three spatial blocks mix sensors within each historical step. A joint projection of the 12 encoded history steps predicts the 12 future speeds at each sensor. The model uses a learned time-by-sensor embedding for sensor identity and spatial attention for cross-sensor information. [CIKM 2023 paper](https://arxiv.org/abs/2308.10425)

The implementation uses PyTorch multi-head attention and references the upstream model and METR-LA configuration at revision `fc49d39b2f1a8e3cf37b6289d7240680e1690f3f`. It projects standardized speed alone and embeds A's two calendar channels separately. It recovers time-of-day with `round(288 * tod)` and checks the slot and weekday ranges. The spatial blocks learn from the ordered sensor axis. Coordinates are used for the maps. [Upstream model](https://github.com/XDZhelheim/STAEformer/blob/fc49d39b2f1a8e3cf37b6289d7240680e1690f3f/model/STAEformer.py) · [Upstream METR-LA config](https://github.com/XDZhelheim/STAEformer/blob/fc49d39b2f1a8e3cf37b6289d7240680e1690f3f/model/STAEformer.yaml)

| Stage | Shape |
| --- | --- |
| Input history | `[B,12,N,3]` |
| Concatenated speed, time-of-day, weekday, and adaptive embeddings | `[B,12,N,152]` with widths `24 + 24 + 24 + 80` |
| Temporal attention input and output | `[B*N,12,152]` |
| Spatial attention input and output | `[B*12,N,152]` |
| Standardized head and inverse-scaled forecast | `[B,12,N]` |

The initial config has four attention heads, feed-forward width 256, dropout 0.1, and Adam with learning rate 0.001 and weight decay 0.0003. The learning rate is multiplied by 0.1 after epochs 20 and 30. The team budget is 60 epochs with patience 10 and an initial seed of 42. Training and checkpoint selection use masked MAE in mph across all 12 forecast steps. The notebook records the observed scalar counts, measured time, device, and effective options. [Configuration](../../configs/staeformer.json) · [Shared protocol](../../docs/protocol.md)

On supported CUDA hardware, the notebook accepts `TRAIN_PRECISION = "bfloat16"` for faster training. The MAE loss, checkpoint validation, and exported predictions use float32. CUDA attention temporarily zero-pads head features to a multiple of eight and preserves the original attention scale and model parameter shapes.

## Reproduce the synthetic fixture

From the repository root, use the following commands with the same Python environment as the notebook kernel. The notebook generates the default fixture if needed and writes the new run to `runs/fixture/staeformer/seed42`. For another training run, choose a fresh run directory in the notebook or set `SPEEDCAST_STAEFORMER_RUN_DIR` before starting it.

```powershell
python -m pip install -r requirements-c.txt
python -m nbconvert --to notebook --execute notebooks/train_staeformer.ipynb --output train_staeformer_fixture --output-dir runs/notebooks --ExecutePreprocessor.timeout=150
python -m traffic.data.check --data data/fixture-v1 --fixture
python -m traffic.models.staeformer.predict --data data/fixture-v1 --run-dir runs/fixture/staeformer/seed42 --split val --check-only
python -m traffic.models.staeformer.predict --data data/fixture-v1 --run-dir runs/fixture/staeformer/seed42 --split test --check-only
python -m traffic.viz.report --data data/fixture-v1 --runs runs/fixture --split test --out runs/fixture-report --fixture
python -m unittest discover -s tests -p test_staeformer.py -v
python -m unittest discover -s tests -p test_congestion.py -v
```

The fixture report combines a repeated origin speed, an oracle that copies observed synthetic targets, and the reloaded STAEformer when a fixture checkpoint is present. It shares a single run index across the example, figures and source CSVs. The chart uses local target times and gaps at missing measurements. Every map panel uses the same sensor order and scale. Gray marks a missing target observation or unavailable reference speed. Stations with unavailable coordinates are omitted from the map, and both classifications and raw model predictions are retained in the CSV.

The case is selected at horizon 6 by ranking geocoded stations on validation `free_to_congested` counts, breaking ties by sensor ID, and selecting the first matching test target at the chosen station. Both scenarios use observed endpoints and the training-period 85th percentile of each station. The other scenario is `free_to_free`. The CSV includes the valid count, MAE, RMSE and signed bias for each model and horizon. A separate range summary counts nonpositive predictions and predictions above the maximum observed training speed. Scores and plots use the original finite forecasts.

## Verified fixture run

Commit `75a554f` ran the notebook from committed training sources on Windows with Python 3.11.13, NumPy 2.2.5, and PyTorch 2.5.1+cu121. The CPU float32 run used seed 42, 1,063,092 parameters, and one epoch across 61 training windows. Reloading the best checkpoint reproduced the validation all12 MAE of **7.368841807 mph** over 36 observed targets. Predictions preserved the fixture sensor order and had shapes `[1,12,3]` for validation and `[13,12,3]` for test. [Run metadata](../demo/fixture_run.json) · [Training history](../demo/fixture_history.csv)

In a temporary checkout with B's `9c26144` evaluation package, the same checkpoint exported both complete splits and the shared scorer produced **7.368841277 mph** for validation all12. This differed from the notebook by less than `0.000001 mph`. The saved-package validation report also read those forecasts successfully. [B fixture scores](../demo/b_fixture_scores.csv)

The example selects `S03` at origin `2012-03-05 07:55:00` with target `08:25:00`. The fixture unit check at `o=96, h=3` assigns `S03` to `free_to_congested` and confirms a Persistence bias of `+30 mph`. The six C tests also cover time and sensor axes, batch size 1, a synthetic 207-node forward pass, tiny overfitting, future-label perturbation, threshold boundaries, and consistent missing readings on the maps. [Example selection](../demo/case.json) · [Run index](../demo/run_index.csv) · [Scenario scores](../demo/scenario_results.csv) · [Speed curve](../demo/speed_curve.png) · [Congestion map](../demo/congestion_map.png)

The local full suite passed 27 of 28 tests. The existing `test_legacy_byte_metadata_fallback_preserves_numeric_source` assertion expects the fallback reader, while pandas 2.3.2 reads that sample directly. Formal METR-LA training and team comparisons are pending the shared evaluation and model runs.

## METR-LA handoff

Prepare A's bundle and verify its `data_id`. Once B's evaluation package is available in the checkout, first smoke-test the real bundle using a separate run directory and small `MAX_TRAIN_BATCHES` and `MAX_VAL_BATCHES` values in the notebook. The exporter requires a complete split in bundle order, including for a smoke checkpoint. [Data preparation](../../docs/data.md) · [B's evaluation implementation](https://github.com/MorningMartin111/SpeedCast-LA/commit/9c261442b8ff049e2dabc1c9a4bcf8c31054618f)

For a formal run, set the notebook parameters to `DATA_DIR = "data/metr-la-v1"`, `RUN_DIR = "runs/staeformer/seed42"`, `DEVICE = "auto"`, and `MAX_EPOCHS = MAX_TRAIN_BATCHES = MAX_VAL_BATCHES = None`. Use `BATCH_SIZE` to reduce memory usage if needed. Save the parameter cell before running it to associate the recorded source fingerprint with the executed code. After training, produce and review validation forecasts using B's writer and scorer.

```powershell
python -m traffic.models.staeformer.predict --data data/metr-la-v1 --run-dir runs/staeformer/seed42 --split val --device auto
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/staeformer/seed42 --split val
python -m traffic.viz.report --data data/metr-la-v1 --runs runs --split val --out reports/demo/metr-la
```

Once the configuration is locked, repeat prediction and scoring with `--split test`. The test report requires the common-seed STGCN, DCRNN, STAEformer and STGCN temporal ablation predictions, along with deterministic Persistence. The report verifies B's metadata and ordered axes and scores its groups with B's `masked_scores`. The all-model main table and spatial ablation summary depend on the team's final handoff.

```powershell
python -m traffic.models.staeformer.predict --data data/metr-la-v1 --run-dir runs/staeformer/seed42 --split test --device auto
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/staeformer/seed42 --split test
python -m traffic.viz.report --data data/metr-la-v1 --runs runs --split test --out reports/final
```
