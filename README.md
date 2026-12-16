# SpeedCast-LA

University of Toronto · ECE 1553 Applied Deep Learning · Fall 2026

**Group 18** · Martin Zhang, Alvin Chang and David Lin

Can a traffic model anticipate congestion while cars are still moving freely? SpeedCast-LA uses the past hour of readings from 207 Los Angeles freeway sensors to forecast speed every five minutes for the next hour.

**STAEformer had the lowest test error.** Its mean absolute error (MAE) was **30.92%** lower than that of Persistence, which repeats the latest available speed. At a 30-minute lead, transitions from free flow to congestion accounted for only **1.03%** of scored targets and **21.02%** of STAEformer's squared error.

[Run the demo](#quick-start) · [Test results](#metr-la-test-results) · [Project architecture](doc/README.md) · [Figures and tables](reports/final/README.md) · [Contributions](#team-contributions)

## Quick start

The CPU demo runs offline after installation. It needs no METR-LA download, trained weights or GPU. Use Python 3.11 or later. The team verified the CPU demo with Python 3.13.

```sh
git clone https://github.com/MorningMartin111/SpeedCast-LA.git
cd SpeedCast-LA
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Run the remaining commands from the repository root.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -r requirements.txt
python -m pip check
python -m traffic.demo
```

For GPU training, choose a compatible CUDA build of PyTorch in place of the CPU installation above. For the demo alone, use [requirements-core.txt](requirements-core.txt) in place of [requirements.txt](requirements.txt).

### Expected output

The [demo](traffic/demo.py) first generates a three-sensor example in a temporary directory. Persistence repeats the latest available speed. At 08:00 the forecast for 08:15 is `[64, 60, 50]` mph. The measured speeds are `[64.75, missing, 20]`. Excluding the missing target gives `(0.75 + 30) / 2 = 15.375` mph.

```text
Single forecast has 2 observed targets and MAE 15.375000 mph (missing targets excluded).
Full fixture all12 has 463 observed targets and MAE 7.156587 mph.
```

The second part reads an **archived STAEformer forecast** from [the published sensor trace](reports/final/curve.csv). It shows the 12 observations available through 07:00 and compares the saved forecast with the measurement at 07:30. This step runs no neural network.

```text
Observed at origin 66.000 mph, observed at target 24.625 mph.
Archived STAEformer forecast 64.547 mph.
```

### Run the tests and redraw the figures

With the complete dependencies installed, run the test suite and rebuild the four figures from the published CSV and JSON files. Choose a fresh output directory for subsequent runs.

```sh
python -m unittest discover -s tests -v
python -m reports.final.render_figures --out runs/final-figures
```

On a CPU-only machine, the CUDA attention test skips automatically. See the [reproduction guide](doc/README.md#reproduction-guide) for individual checks, training and scoring.

## METR-LA test results

We compared three neural architectures, a time-only version of STGCN and a Persistence baseline. All errors are in miles per hour. Lower values indicate more accurate forecasts.

| Method | 15 min MAE | 30 min MAE | 60 min MAE | Pooled MAE | Pooled RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| STAEformer | **2.650** | **2.962** | **3.335** | **2.931** | **5.953** |
| DCRNN | 2.822 | 3.241 | 3.759 | 3.209 | 6.460 |
| STGCN | 2.901 | 3.356 | 3.920 | 3.322 | 6.637 |
| Time-only STGCN | 3.006 | 3.607 | 4.445 | 3.594 | 7.284 |
| Persistence | 3.499 | 4.206 | 5.380 | 4.243 | 8.191 |

The pooled scores (`all12`) use the same **14,940,228 observed forecast–target pairs** across all 12 steps for each method. We compute root mean squared error (RMSE) after pooling the squared errors. STAEformer's MAE advantage over DCRNN grew from 0.172 mph at 15 minutes to 0.424 mph at 60 minutes. See the [full-precision scores](reports/final/test_metrics.csv) and [forecast errors by lead time](reports/final/forecast_errors.png).

### When did neighboring sensors help?

Full STGCN had **7.58% lower pooled MAE** than the time-only version. At 30 minutes, full STGCN's MAE was **6.712 mph lower** when traffic changed from free flow to congestion. When traffic stayed free-flowing, the time-only version led by **0.009 mph**. The full model also had more parameters (27,276 versus 23,180), so the comparison cannot isolate the effect of sharing information between sensors. [Paired results](reports/final/ablation_results.csv)

### A slowdown the best model missed

At sensor `717468` on June 4, 2012, traffic was moving at 66.0 mph at 07:00 local time. STAEformer predicted 64.547 mph for 07:30. The sensor recorded just 24.625 mph. Each point on the forecast curve represents a separate prediction issued 30 minutes before its target time.

![The measured speed drops sharply before the forecast catches up. Free-flow to congestion transitions account for 1.03% of scored targets and 21.02% of squared error at 30 minutes.](reports/final/congestion_transition.png)

Across the network, 12,857 of 1,245,022 valid 30-minute targets went from free flow to congestion. On these targets, STAEformer overestimated speed by **20.80 mph** on average. They accounted for **7.55%** of its total absolute error at that lead. Multiple sensor–time pairs can describe the same slowdown.

[Speed curve](reports/final/speed_curve.png) · [Congestion map](reports/final/congestion_map.png) · [Scenario scores](reports/final/scenario_results.csv) · [Error shares](reports/final/transition_shares.csv)

## Experiment design

STGCN uses a symmetrized road graph and predicts all 12 speeds at once. DCRNN uses a directed graph and feeds its predictions into later steps. STAEformer learns relationships across time and sensors without a fixed graph. All three take speed, time of day and day of week as inputs. [Model implementations and configurations](doc/README.md#forecasting-methods)

We split the 34,272 timestamps in [METR-LA](https://github.com/liyaguang/DCRNN#data-preparation) chronologically into 70% training, 10% validation and 20% testing. This gives us **23,967 training, 3,416 validation and 6,844 test origins**. All 12 targets in a window belong to one split. We forward-filled missing input speeds, used the training mean as a fallback and fitted normalization on observed training speeds. Only observed targets count toward the scores.

For each sensor, we divide speed by its 85th percentile speed during training. A ratio of at least 0.80 indicates free flow, 0.50 to below 0.80 indicates slowing, and below 0.50 indicates congestion. We group transitions by the **observed** traffic state at both endpoints.

We selected each neural model's checkpoint by validation MAE across all 12 steps, with a 60-epoch limit and patience of 10 epochs. The results cover one road network and one seed (42). Model size and training precision differed. [Experiment protocol](docs/protocol.md) and [discussion of limitations](reports/final/results-and-discussion.md#literature-context-and-limits).

## Repository guide

| Location | What to look for |
| --- | --- |
| [Project architecture](doc/README.md) and [technical notes](docs/) | Data flow, setup options, training commands and the shared protocol |
| [Data](traffic/data/), [models](traffic/models/) and [configurations](configs/) | Dataset preparation, forecasting methods and training parameters |
| [Evaluation](traffic/eval/) and [visualization](traffic/viz/) | Forecast alignment, error metrics, congestion groups and plots |
| [Notebook](notebooks/train_staeformer.ipynb) and [tests](tests/) | STAEformer training example and automated checks |
| [Model records](reports/models/), [synthetic examples](reports/demo/) and [final results](reports/final/) | Training logs, example outputs and the METR-LA comparison |

The public files support the CPU demo and figure reproduction. Training requires the [METR-LA data](docs/data.md). Recomputing the original scores requires the matching data bundle and the team's saved prediction archives. We keep full predictions and checkpoints outside Git. The [run index](reports/final/run_index.csv) lists their identifiers and checksums.

## Team contributions

| Contributor | Work | Merged pull requests |
| --- | --- | --- |
| [Martin Zhang](https://github.com/MorningMartin111) | Prepared the shared data, built and trained both STGCN variants, ran the locked STAEformer training, exported three test forecasts and verified all five scores. Integrated the README, installation instructions and CPU demo. | [#1](https://github.com/MorningMartin111/SpeedCast-LA/pull/1), [#2](https://github.com/MorningMartin111/SpeedCast-LA/pull/2), [#3](https://github.com/MorningMartin111/SpeedCast-LA/pull/3), [#4](https://github.com/MorningMartin111/SpeedCast-LA/pull/4), [#9](https://github.com/MorningMartin111/SpeedCast-LA/pull/9), [#10](https://github.com/MorningMartin111/SpeedCast-LA/pull/10) |
| [Alvin Chang](https://github.com/20ac134) | Built the shared prediction format and scorer, implemented Persistence and DCRNN, trained DCRNN and supplied both sets of forecasts. | [#5](https://github.com/MorningMartin111/SpeedCast-LA/pull/5), [#6](https://github.com/MorningMartin111/SpeedCast-LA/pull/6) |
| [David Lin](https://github.com/Zainnn24) | Implemented STAEformer and its notebook. Independently verified validation results, locked the configuration with Martin and produced the congestion analysis, figures and discussion. | [#7](https://github.com/MorningMartin111/SpeedCast-LA/pull/7), [#8](https://github.com/MorningMartin111/SpeedCast-LA/pull/8) |

## References

- Yu, Yin, and Zhu. [Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting](https://www.ijcai.org/proceedings/2018/0505.pdf). IJCAI 2018.
- Li, Yu, Shahabi, and Liu. [Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting](https://arxiv.org/abs/1707.01926). ICLR 2018.
- Liu et al. [STAEformer: Spatio-Temporal Adaptive Embedding Makes Vanilla Transformer SOTA for Traffic Forecasting](https://arxiv.org/abs/2308.10425). CIKM 2023.
