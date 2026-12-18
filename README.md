# SpeedCast-LA

University of Toronto · ECE 1553 Applied Deep Learning · Fall 2026

**Group 18** · Martin Zhang, Alvin Chang and David Lin

Can a traffic model anticipate congestion while cars are still moving freely? SpeedCast-LA uses the past hour of readings from 207 Los Angeles freeway sensors to forecast speed every five minutes for the next hour.

**STAEformer had the lowest pooled test MAE and RMSE.** Its mean absolute error (MAE) was **30.92%** lower than that of Persistence, which repeats the latest available speed. At a 30-minute lead, transitions from free flow to congestion accounted for only **1.03%** of scored targets and **21.02%** of STAEformer's squared error.

[Run the demo](#quick-start) · [Test results](#metr-la-test-results) · [Model comparison](#model-comparison) · [No-jam results](#forecasts-without-observed-congestion) · [Project architecture](doc/README.md) · [Figures and tables](reports/final/README.md) · [Contributions](#team-contributions)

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

With the complete dependencies installed, run the test suite and rebuild the six figures from the published CSV and JSON files. Choose a fresh output directory for subsequent runs.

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

The pooled scores (`all12`) use the same **14,940,228 observed forecast–target pairs** across all 12 steps for each method. We compute root mean squared error (RMSE) after pooling the squared errors. See the [full-precision scores](reports/final/test_metrics.csv) and [forecast errors by lead time](reports/final/forecast_errors.png).

### Model comparison

**How much does history help?** Persistence repeats each sensor's latest available speed. Its MAE rose from 3.499 mph at 15 minutes to 5.380 mph at 60 minutes. Time-only STGCN uses gated temporal convolutions to learn from the past hour at each sensor. It reduced pooled MAE by 15.28% relative to Persistence. The model can use recent trends and calendar features even without neighboring sensors.

**When does the road graph help?** Full STGCN mixes information across sensors using graph convolution on a symmetrized road network. The time-only variant applies a shared 1×1 projection independently at each sensor. Both predict all 12 steps at once. Full STGCN achieved **7.58% lower pooled MAE** than the time-only variant. The gap widened from 0.105 mph at 15 minutes to 0.525 mph at 60 minutes. Nearby sensors may give advance warning of a slowdown. The full model also has more parameters (27,276 versus 23,180), which limits how much of the gain we can attribute to the graph. [Paired results](reports/final/ablation_results.csv)

**How do the two strongest models differ?** DCRNN propagates information in both directions along the directed road graph. Its recurrent decoder feeds each prediction into the next step. DCRNN reduced pooled MAE by 3.38% relative to STGCN. STAEformer learns relationships over time and across sensors through attention, without a fixed road graph. It predicts all 12 steps together and led DCRNN by 0.172 mph at 15 minutes and 0.424 mph at 60 minutes. Direct forecasts avoid feeding earlier errors into later steps, which could help at longer leads. STAEformer also has 1,258,932 parameters versus 94,497 for DCRNN. A single run per model cannot separate the effects of model size, training settings, attention and decoding strategy. [Model details](doc/README.md#forecasting-methods)

### Free flow at both endpoints

For each lead, we selected sensor–origin pairs where observed speed reached at least 80% of that sensor's training-period 85th percentile at both the origin and the target. Intermediate readings can include slowdowns or gaps. All five methods use the same pairs at each lead. Each cell gives **MAE / RMSE in mph**. Bold marks the lowest value for each metric and lead. We use unrounded scores for all differences.

| Method | 15 min (n = 987,633) | 30 min (n = 968,500) | 60 min (n = 938,433) |
| --- | ---: | ---: | ---: |
| STAEformer | **1.607** / 2.497 | **1.697** / 2.844 | **1.810** / 3.282 |
| DCRNN | 1.659 / 2.470 | 1.742 / 2.739 | 1.889 / 3.183 |
| STGCN | 1.672 / 2.491 | 1.747 / 2.658 | 1.867 / 2.913 |
| Time-only STGCN | 1.652 / **2.406** | 1.738 / **2.524** | 1.899 / **2.757** |
| Persistence | 2.085 / 2.984 | 2.174 / 3.096 | 2.330 / 3.282 |

**The choice of metric changes the ranking.** STAEformer had the lowest MAE at all three leads. Time-only STGCN had the lowest RMSE at all three. At 30 minutes, STAEformer's MAE was 0.042 mph lower than the time-only model's, while its RMSE was 0.320 mph higher. RMSE gives larger misses more weight. [All scenario scores](reports/final/scenario_results.csv)

**The graph advantage depends on traffic conditions.** At 30 minutes, full STGCN's MAE was 0.009 mph higher than the time-only model's on these free-to-free pairs and 6.712 mph lower on free-to-congested pairs. Those 12,857 sensor–origin pairs accounted for **27.66% of the net reduction in total absolute error** across all 1,245,022 valid 30-minute targets. We calculated this share by multiplying each MAE gap (time-only minus full) by its sample count and dividing the transition total by the all-target total. Other traffic states also contribute to the overall difference.

### Forecasts without observed congestion

We re-scored the saved test forecasts using every five-minute observation at the same sensor from issue time through the target. **Sustained free flow** requires every speed to reach at least 80% of the sensor's training-period 85th percentile. **No congestion** uses 50%, allowing slowing. The second group includes the first. Missing readings or invalid reference speeds disqualify an interval. All models use identical groups. We assigned groups after forecasting, using observations through each target.

At 30 minutes, 905,368 pairs met the stricter rule and 1,053,068 met the broader one. Each interval required seven observed readings. We scored only the forecast for the final reading. Errors are in mph.

| Method | Free flow MAE | Free flow RMSE | No congestion MAE | No congestion RMSE |
| --- | ---: | ---: | ---: | ---: |
| STAEformer | **1.600** | 2.632 | **2.103** | **3.747** |
| DCRNN | 1.656 | 2.571 | 2.212 | 3.837 |
| STGCN | 1.662 | 2.511 | 2.241 | 3.846 |
| Time-only STGCN | 1.665 | **2.416** | 2.308 | 3.962 |
| Persistence | 2.099 | 2.996 | 2.888 | 4.769 |

![MAE and RMSE for five methods at a 30-minute lead under sustained free flow, no congestion and free-to-congested conditions.](reports/final/traffic_condition_comparison.png)

At 30 minutes, STAEformer had the lowest MAE in all three groups. Time-only STGCN had the lowest RMSE under sustained free flow, while STAEformer had the lowest RMSE in the other two groups. The metric therefore still changes the ranking when all intermediate observations remain free-flowing. Sustained free flow is a subset of no congestion. Free-to-congested is defined by the two endpoints. These groups are neither mutually exclusive nor exhaustive. Requiring complete observations may also change which locations and times are represented. This is a descriptive analysis of conditions observed after the forecasts were issued.

The [interval scores](reports/final/no_jam_metrics.csv) include counts, MAE, RMSE and signed bias at 15, 30 and 60 minutes. Each pooled score (all12) combines all qualifying pairs from all 12 leads, using the interval up to each target. For example, a slowdown at minute 40 cannot change which 15-minute forecasts qualify. The groups can therefore differ across leads.

To [repeat this analysis](reports/final/no_jam.py), use the matching METR-LA bundle and the original five test archives with their run metadata. The [run index](reports/final/run_index.csv) gives the path layout and required checksums. Use a fresh output filename.

```sh
python -m reports.final.no_jam --data data/metr-la-v1 --runs runs --out runs/no_jam_metrics.csv
```

### Does spatial information matter equally across traffic conditions?

![The MAE reduction from Time-only STGCN to full STGCN is small under sustained free flow and no congestion, and larger on free-to-congested pairs. Positive values favor full STGCN.](reports/final/spatial_ablation_by_condition.png)

The plotted reduction is time-only MAE minus full STGCN MAE, calculated from the unrounded scores. Under sustained free flow, the time-only model led by 0.0162 mph at 15 minutes. Full STGCN led by just 0.0032 mph at 30 minutes and 0.0608 mph at 60 minutes. At 30 minutes its RMSE was still 0.0953 mph higher. Under the broader no-congestion rule, full STGCN's MAE was lower by 0.0300, 0.0666 and 0.1400 mph at the three leads.

On free-to-congested pairs, the full model's larger MAE reductions were 4.419, 6.712 and 9.142 mph. Neighboring sensors may provide useful warning when conditions change, while a sensor's own history may suffice during stable flow. The comparison reflects differences in both spatial aggregation and capacity, with 27,276 parameters in the full model and 23,180 in the time-only model, on one road network and one training seed. These limits and the small free-flow gaps call for cautious, descriptive interpretation.

### A slowdown the best model missed

At sensor `717468` on June 4, 2012, traffic was moving at 66.0 mph at 07:00 local time. STAEformer predicted 64.547 mph for 07:30. The sensor recorded just 24.625 mph. Each point on the forecast curve represents a separate prediction issued 30 minutes before its target time.

![The measured speed drops sharply before the forecast catches up. Free-flow to congestion transitions account for 1.03% of scored targets and 21.02% of squared error at 30 minutes.](reports/final/congestion_transition.png)

Across the network, 12,857 of 1,245,022 valid 30-minute targets went from free flow to congestion. On these targets, STAEformer overestimated speed by **20.80 mph** on average. They accounted for **7.55%** of its total absolute error at that lead. Multiple sensor–time pairs can describe the same slowdown.

[Speed curve](reports/final/speed_curve.png) · [Congestion map](reports/final/congestion_map.png) · [Scenario scores](reports/final/scenario_results.csv) · [Error shares](reports/final/transition_shares.csv)

## Experiment design

All four neural models take speed, time of day and day of week as inputs. They use the same history, forecast horizons and test targets.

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
