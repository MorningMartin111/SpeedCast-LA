# SpeedCast-LA architecture and reproduction guide

[Project overview](../README.md) · [Run the CPU demo](../README.md#quick-start) · [Final results](../reports/final/README.md)

## What can I reproduce?

| Goal | Required inputs | Output |
| --- | --- | --- |
| Run the [CPU demo](../traffic/demo.py) | Code, core dependencies and the archived case in this repository | A new synthetic forecast and a comparison with a saved METR-LA forecast |
| [Redraw the four figures](../reports/final/README.md#rebuild-the-figures) | Published CSV and JSON files, NumPy and Matplotlib | Four PNGs in a directory you choose |
| Train and evaluate a model | METR-LA source files, the prepared data bundle and the model configuration | Your own checkpoint, forecasts and metrics |
| [Rescore the original forecasts](../reports/final/README.md#trace-the-official-scores) | Matching METR-LA bundle and the team's original prediction archives | Scores for the frozen forecasts |

A clean clone supports the first two tasks after installation. The team keeps full prediction arrays and trained weights outside Git. The [run index](../reports/final/run_index.csv) records hashes and paths relative to the team's archive. Training a model again creates a new run and may produce slightly different results.

## How a forecast moves through the project

1. **Prepare the sensor data.** [Data preparation](../traffic/data/prepare.py) aligns speeds and coordinates to the road graph's sensor order. The [bundle builder](../traffic/data/bundle.py) creates chronological splits and calculates normalization and per-sensor reference speeds from training observations.
2. **Build an input window.** The [dataset](../traffic/data/dataset.py) returns 12 five-minute observations through the forecast origin. For 207 sensors the input has shape `[12, 207, 3]`. The features are speed, time of day and day of week. The target is the next 12 speeds at each sensor, with a separate observation mask.
3. **Forecast in mph.** The [prediction writer](../traffic/eval/io.py) saves the forecasts (`pred_mph`), split, origin indices, origin timestamps and sensor IDs in `val.npz` or `test.npz`. The adjacent `run.json` records the data fingerprint (`data_id`). For each method, the METR-LA test array has shape `[6844, 12, 207]`.
4. **Score the same targets.** The [evaluator](../traffic/eval/run.py) reads measured speeds and masks from the bundle. It reports steps 3, 6 and 12, then pools all valid pairs across the 12 steps. [Metric definitions](../traffic/eval/metrics.py) use forecast minus measurement for signed bias.
5. **Inspect errors during congestion.** [Scenario selection](../traffic/viz/scenarios.py) uses observed conditions at the origin and target. [Report generation](../traffic/viz/report.py) combines prediction files for new analyses. The separate [figure renderer](../reports/final/render_figures.py) reads published extracts and needs no model checkpoints.

### Forecasting methods

| Method | How it uses the readings | Implementation and configuration |
| --- | --- | --- |
| Persistence | Repeats the latest available speed at each site. | [Baseline](../traffic/models/persistence.py) |
| STGCN | Combines gated temporal convolutions with graph convolutions on a symmetrized sensor network. Predicts 12 speeds per sensor in one pass. | [Model](../traffic/models/stgcn/model.py) and [configuration](../configs/stgcn.json) |
| Time-only STGCN | Replaces graph convolution with a projection applied separately at each site. | [Ablation configuration](../configs/stgcn_temporal.json) |
| DCRNN | Diffuses signals in both directions on the directed road graph. The recurrent decoder feeds its own predictions into later steps during training and inference. | [Model](../traffic/models/dcrnn/model.py) and [configuration](../configs/dcrnn.json) |
| STAEformer | Applies attention over time and across sensors using learned embeddings. It requires no fixed road graph. | [Model](../traffic/models/staeformer/model.py), [configuration](../configs/staeformer.json) and [training notebook](../notebooks/train_staeformer.ipynb) |

## Reproduction guide

Run commands from the repository root with the [virtual environment](../README.md#quick-start) active. Start new runs in empty directories and keep existing weights and prediction packages separate.

### Installation options

| File | Packages and intended use |
| --- | --- |
| [requirements.txt](../requirements.txt) | Complete project dependencies, including the data and notebook groups |
| [requirements-core.txt](../requirements-core.txt) | NumPy and PyTorch for the demo, models and scorer |
| [requirements-data.txt](../requirements-data.txt) | Core plus pandas and PyTables for data preparation and the [CI workflow](../.github/workflows/data-contract.yml) |
| [requirements-c.txt](../requirements-c.txt) | Core plus Matplotlib, ipykernel and nbconvert for visualization and notebook execution |

Version ranges allow different CPU and CUDA builds. The [environment record](../docs/environment.md) and individual model reports give the versions used during development and training.

### Verify the scoring pipeline on CPU

The quick demo deletes its temporary files. To inspect the generated files, run the same stages separately.

```sh
python -m traffic.data.fixture --out data/fixture-v1
python -m traffic.data.check --data data/fixture-v1 --fixture
python -m traffic.models.persistence --data data/fixture-v1 --run-dir runs/fixture/persistence/fixed --split test
python -m traffic.eval.run --data data/fixture-v1 --run-dir runs/fixture/persistence/fixed --split test
```

The synthetic dataset has 61 training origins, one validation origin and 13 test origins. The single hand check at origin 96, step 3 gives an MAE of 15.375 mph. In `runs/fixture/persistence/fixed/metrics_test.csv`, the `all12` row covers 463 observed targets and gives 7.156587 mph. See the [fixture checks](../docs/validation-a0.md) and [demo tests](../tests/test_demo.py).

### Prepare METR-LA

The [DCRNN authors](https://github.com/liyaguang/DCRNN#data-preparation) provide the speed measurements, graph and sensor coordinates. Downloading the source files requires network access. If the raw files are already present, skip the download.

```sh
python -m traffic.data.download --out data/raw
python -m traffic.data.prepare --raw-dir data/raw --out data/metr-la-v1
python -m traffic.data.check --data data/metr-la-v1
```

For the reported experiment, check that the bundle has 207 sensors, 34,272 time points and this data fingerprint.

```text
sha256:61a74eeffbe6f6c22d44ed1dbf02f3032ccd14ea88c09c61aa753f427e494219
```

The [source audit](../reports/data/metr-la-v1.json), [data guide](../docs/data.md) and [experiment protocol](../docs/protocol.md) document the files, time alignment, missing values and split boundaries.

### Train and score a new run

For example, with CUDA-enabled PyTorch and the prepared METR-LA bundle, train STGCN and evaluate the validation split. Use the same run directory in all three commands.

```sh
python -m traffic.models.stgcn.train --data data/metr-la-v1 --config configs/stgcn.json --seed 42 --run-dir runs/stgcn/seed42 --device cuda
python -m traffic.models.stgcn.predict --data data/metr-la-v1 --run-dir runs/stgcn/seed42 --split val --device cuda
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/stgcn/seed42 --split val
```

Use validation MAE to select the checkpoint. After fixing the model and configuration, set `--split test` in both the prediction and scoring commands. The default STAEformer notebook runs one CPU epoch on synthetic data. The METR-LA training settings differ.

| Run record | Selected epoch | Epochs trained |
| --- | ---: | ---: |
| [STGCN](../reports/models/stgcn.md) | 58 | 60 |
| [Time-only STGCN](../reports/models/stgcn-formal-runs.json) | 36 | 46 |
| [DCRNN](../reports/models/dcrnn-persistence.md) | 36 | 46 |
| [STAEformer](../reports/models/staeformer.md#metr-la-handoff) | 21 | 31 |

Persistence has no trainable parameters. To compare five new runs, create a fresh directory such as `runs/comparison-inputs/`. Copy the matching `run.json` and `test.npz` from each run into `<model>/seed42/` under that directory, or `persistence/fixed/` for the baseline. Use the model names in the [run index](../reports/final/run_index.csv). For example, copy the pair from `runs/dcrnn/repro-seed42/` to `runs/comparison-inputs/dcrnn/seed42/`. Keep the original runs intact.

```sh
python -m traffic.viz.report --data data/metr-la-v1 --runs runs/comparison-inputs --split test --out runs/test-report
```

## Reading the project records

The [team contributions](../README.md#team-contributions) link to each contributor's pull requests. The [initial task brief](../docs/tasks/A_DATA_STGCN.md) and [early handoff](../docs/handoff-a.md) document the development sequence. For the completed experiment, use the [final analysis](../reports/final/results-and-discussion.md) and [test metrics](../reports/final/test_metrics.csv).

The [experiment snapshot](https://github.com/MorningMartin111/SpeedCast-LA/tree/ed9a66cd0f44ba6934e7d44c819375b8194b24a3) predates the [CPU demo and installation update](https://github.com/MorningMartin111/SpeedCast-LA/tree/0dedd6700896b3323cfa6f6b50d228c6b697ef4a). Both snapshots contain the same model code and experimental results.
