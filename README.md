# SpeedCast-LA

SpeedCast-LA uses the past hour of readings from **207 Los Angeles freeway sensors** to predict speeds every five minutes for the next hour. In this ECE1553 project, we ask when neighboring sensors improve forecasts and how well three neural networks anticipate congestion.

[Results and discussion](reports/final/results-and-discussion.md) · [All figures and tables](reports/final/) · [Experiment protocol](docs/protocol.md)

## METR-LA test results

**STAEformer achieved the lowest mean absolute error (MAE) at every reported lead.** Across all 12 steps, its MAE was **2.931 mph**, a **30.92%** reduction relative to Persistence. Its lead over DCRNN grew from 0.172 mph at 15 minutes to 0.424 mph at 60 minutes.

| Method | 15 min MAE | 30 min MAE | 60 min MAE | all12 MAE | all12 RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| STAEformer | **2.650** | **2.962** | **3.335** | **2.931** | **5.953** |
| DCRNN | 2.822 | 3.241 | 3.759 | 3.209 | 6.460 |
| STGCN | 2.901 | 3.356 | 3.920 | 3.322 | 6.637 |
| STGCN temporal ablation | 3.006 | 3.607 | 4.445 | 3.594 | 7.284 |
| Persistence | 3.499 | 4.206 | 5.380 | 4.243 | 8.191 |

MAE and root mean squared error (RMSE) are in mph. Lower values indicate better forecasts. The `all12` scores pool 14,940,228 valid forecast–target pairs across the full 12 steps. Each method uses the same observed targets. [Full-precision MAE, RMSE and bias](reports/final/test_metrics.csv) · [Error by forecast lead](reports/final/forecast_errors.png)

### When do neighboring sensors help?

STGCN combines graph convolution across sensors with gated temporal convolutions. We trained a second version that replaces graph convolution with a projection applied independently at each sensor. Full STGCN reduced pooled MAE by **7.58%** relative to this temporal ablation.

At a 30-minute lead, full STGCN reduced MAE by **6.712 mph** when traffic went from free flow to congestion. When traffic flowed freely at both endpoints, the temporal model had a **0.009 mph** advantage. Nearby sensors may give advance warning of a slowdown. Model capacity could also explain part of the difference, since full STGCN has 27,276 parameters and the temporal model has 23,180. [Paired ablation results](reports/final/ablation_results.csv)

### What happens when congestion develops?

In the 30-minute forecasts, **12,857 of 1,245,022** valid sensor–time pairs went from free flow to congestion. These transitions accounted for **1.03%** of valid targets, **7.55%** of STAEformer's total absolute error and **21.02%** of its total squared error. On this subset, STAEformer overestimated speed by **20.80 mph** on average. Several pairs can describe the same slowdown.

![At a 30-minute lead, transitions account for 1.03% of targets and 21.02% of STAEformer's squared error. At sensor 717468, the forecast stays high as measured speed drops.](reports/final/congestion_transition.png)

At sensor `717468` on June 4, 2012, speed fell from 66.0 mph at 07:00 to 24.625 mph at 07:30 local time. The STAEformer forecast issued at 07:00 was 64.547 mph. Each forecast point in the plot was issued 30 minutes before its target time.

[Speed curve](reports/final/speed_curve.png) · [Congestion map](reports/final/congestion_map.png) · [Scenario scores](reports/final/scenario_results.csv) · [Error shares](reports/final/transition_shares.csv)

## Models and evaluation

- **Persistence** repeats the latest available speed at each sensor for all 12 steps. It provides a baseline for how well current conditions predict the next hour.
- **STGCN** uses a symmetrized road graph and predicts all 12 future speeds at each sensor in one pass.
- **DCRNN** models diffusion in both directions on the directed road graph. Its recurrent decoder feeds back its own predictions during training and inference.
- **STAEformer** uses separate attention blocks over time and across sensors. It learns relationships between sensors without a fixed adjacency matrix.

METR-LA contains 34,272 five-minute timestamps. The chronological 70/10/20 split yields **23,967 training, 3,416 validation and 6,844 test origins**. All 12 targets in each window belong to one split. The neural networks use speed, time of day and day of week. Missing speeds are forward-filled for input, with the training mean as a fallback. Normalization uses training observations. The [shared evaluator](traffic/eval/run.py) checks the data fingerprint, forecast origins and sensor order, then scores observed targets only.

For each sensor, `r` is speed divided by the 85th percentile of its observed training speeds. Free flow means `r >= 0.80`, slowing means `0.50 <= r < 0.80`, and congestion means `r < 0.50`. [Scenario groups](reports/final/results-and-discussion.md#free-to-congested-and-free-to-free-scenarios) use observations at both endpoints.

We selected checkpoints by the lowest [validation MAE across all 12 steps](reports/final/validation_metrics.csv), with a 60-epoch limit and early stopping patience of 10 epochs. Each learned model used seed 42. Persistence is deterministic. The comparison covers one network and one training seed. Parameter counts and training precision also differed across models.

## Reproduce the results

Run commands from the repository root in a Python 3.11+ virtual environment. Use new output directories to keep earlier runs intact.

### Install dependencies

Install the complete environment for data preparation, models, figures and the STAEformer notebook with the root requirements file. For a CPU environment, install CPU PyTorch first.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python -m pip check
```

For GPU use, install a PyTorch build compatible with your hardware and drivers before running the requirements install. Choose a smaller requirements file when you only need part of the project.

| Requirements | Includes |
| --- | --- |
| [Core](requirements-core.txt) | NumPy and PyTorch for the models, scorer and CPU demo |
| [Data](requirements-data.txt) | Core plus pandas and PyTables for METR-LA preparation |
| [Visualization and notebook](requirements-c.txt) | Core plus Matplotlib, IPython kernel support and notebook conversion |

### Run the offline CPU demo

```sh
python -m traffic.demo
```

The demo scores a synthetic Persistence forecast in a temporary directory. The METR-LA section displays archived 30-minute predictions and observed speeds for one station from the published 207-sensor experiment.

Selected output from the demo

```text
Origin 96 at 2012-03-05 08:00:00 to target 2012-03-05 08:15:00 (step 3)
Single forecast has 2 observed targets and MAE 15.375000 mph (missing targets excluded).
Full fixture all12 has 463 observed targets and MAE 7.156587 mph.
Archived METR-LA case for one station from the 207-sensor experiment.
Forecast issued at 2012-06-04 07:00:00 to target 2012-06-04 07:30:00 (30-minute lead).
Observed at origin 66.000 mph, observed at target 24.625 mph.
Archived STAEformer forecast 64.547 mph.
```

### Redraw all four figures

This step uses only the published CSV and JSON files. It requires no GPU, model weights or METR-LA download.

```sh
python -m pip install "numpy>=1.26,<3" "matplotlib>=3.8,<4"
python -m reports.final.render_figures --out runs/final-figures
```

### Check the scoring pipeline on CPU

The three-sensor fixture provides 61 training origins, one validation origin and 13 test origins. [Environment notes](docs/environment.md)

```sh
python -m pip install -r requirements-core.txt
python -m traffic.data.fixture --out data/fixture-v1
python -m traffic.data.check --data data/fixture-v1 --fixture
python -m traffic.models.persistence --data data/fixture-v1 --run-dir runs/fixture/persistence/fixed --split test
python -m traffic.eval.run --data data/fixture-v1 --run-dir runs/fixture/persistence/fixed --split test
```

- **Single forecast.** At origin 96 (08:00), the 15-minute Persistence forecast has a hand-checked MAE of **15.375 mph** across two observed sensors.
- **Full fixture.** In `runs/fixture/persistence/fixed/metrics_test.csv`, the `all12` row covers **463** valid pairs across all 13 test origins. Its MAE rounds to **7.156587 mph**.

### Train on METR-LA or replay saved forecasts

1. Follow the [data guide](docs/data.md) to prepare the bundle and verify its fingerprint.
2. For training and validation, use the [model configurations](configs/) and the guides for [STGCN and its ablation](reports/models/stgcn.md), [DCRNN and Persistence](reports/models/dcrnn-persistence.md), and [STAEformer](reports/models/staeformer.md#metr-la-handoff). The [STAEformer notebook](notebooks/train_staeformer.ipynb) defaults to one CPU epoch on the fixture. The reported STAEformer run used a CUDA GPU with BF16 support.
3. To rescore the original test predictions, use the matching data bundle and the team's saved prediction archives. The repository contains lightweight extracts and metrics. The team keeps full predictions and weights separately. See the [replay instructions](reports/final/README.md#trace-the-official-scores) and [run index with checksums](reports/final/run_index.csv).

## Contributions

| Member | Contributions | Pull requests |
| --- | --- | --- |
| A · Martin (MorningMartin111) | Prepared the shared data, implemented and trained both STGCN variants, ran the formal STAEformer training, exported those three test forecasts and verified all five methods with the shared scorer. | [#1](https://github.com/MorningMartin111/SpeedCast-LA/pull/1) · [#2](https://github.com/MorningMartin111/SpeedCast-LA/pull/2) · [#3](https://github.com/MorningMartin111/SpeedCast-LA/pull/3) · [#4](https://github.com/MorningMartin111/SpeedCast-LA/pull/4) |
| B · 20ac134 | Built the shared evaluator and Persistence baseline, implemented and trained DCRNN, and supplied both sets of forecasts. | [#5](https://github.com/MorningMartin111/SpeedCast-LA/pull/5) · [#6](https://github.com/MorningMartin111/SpeedCast-LA/pull/6) |
| C · Zainnn24 | Implemented STAEformer and the notebook, independently verified validation results and locked the checkpoint with A. Developed the congestion analysis, checked the test results and produced the figures and discussion. | [#7](https://github.com/MorningMartin111/SpeedCast-LA/pull/7) · [#8](https://github.com/MorningMartin111/SpeedCast-LA/pull/8) |

## References

- Yu, Yin, and Zhu. [Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting](https://www.ijcai.org/proceedings/2018/0505.pdf). IJCAI 2018.
- Li, Yu, Shahabi, and Liu. [Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting](https://arxiv.org/abs/1707.01926). ICLR 2018.
- Liu et al. [STAEformer: Spatio-Temporal Adaptive Embedding Makes Vanilla Transformer SOTA for Traffic Forecasting](https://arxiv.org/abs/2308.10425). CIKM 2023.
