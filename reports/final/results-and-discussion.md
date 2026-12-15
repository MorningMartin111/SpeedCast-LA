# Results and Discussion

## Overall METR-LA test accuracy

STAEformer had the lowest MAE and RMSE at all three reported leads. Its MAE advantage over DCRNN widened from 0.172 mph at 15 minutes to 0.280 mph at 30 minutes and 0.424 mph at 60 minutes. Across all 12 steps, STAEformer reduced MAE by 30.92% relative to Persistence, 11.78% relative to STGCN and 8.69% relative to DCRNN.

The five methods share 6,844 rolling test origins at 207 sensors. The same observed-target mask applies to each method. The pooled columns combine all 14,940,228 valid forecast–target pairs across the 12 steps. The table summarizes scores in mph. Bias is forecast speed minus observed speed. The 20-row source table includes counts, MAE, RMSE and bias at each lead. [Official test metrics](test_metrics.csv)

| Method | 15 min MAE | 30 min MAE | 60 min MAE | Pooled MAE | Pooled RMSE | Pooled bias |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| STAEformer | 2.650 | 2.962 | 3.335 | 2.931 | 5.953 | +0.546 |
| DCRNN | 2.822 | 3.241 | 3.759 | 3.209 | 6.460 | +0.818 |
| STGCN | 2.901 | 3.356 | 3.920 | 3.322 | 6.637 | +0.911 |
| STGCN temporal ablation | 3.006 | 3.607 | 4.445 | 3.594 | 7.284 | +0.928 |
| Persistence | 3.499 | 4.206 | 5.380 | 4.243 | 8.191 | +0.004 |

![MAE at 15, 30 and 60 minutes and pooled MAE for the five methods.](forecast_errors.png)

## Spatial aggregation in STGCN

The full STGCN reduced pooled test MAE by 0.273 mph (7.58%) compared with the temporal ablation. The reduction grew from 0.105 mph (3.51%) at 15 minutes to 0.251 mph (6.95%) at 30 minutes and 0.525 mph (11.81%) at 60 minutes. On free-to-congested pairs, it reduced MAE by 4.419, 6.712 and 9.142 mph at those leads. On free-to-free pairs, the absolute difference between the two variants was below 0.033 mph at all three leads. At 30 minutes, the full model improved the transition MAE by 18.20%, and the temporal model held a 0.009 mph advantage on free-to-free pairs. [Paired ablation results](ablation_results.csv)

The full model uses graph convolution between gated temporal convolutions. The original STGCN paper evaluated leads up to 45 minutes on BJER4 and PeMSD7. The project version produces 12-step forecasts on METR-LA. Its ablation replaces graph aggregation with a channel projection applied independently at each sensor. Both variants used the same input windows and training settings at seed 42. The larger differences during transitions are consistent with other stations providing advance information about a slowdown. The ablation also reduces the trainable parameter count from 27,276 to 23,180, which limits attribution to spatial aggregation alone. [STGCN run details](../models/stgcn.md) · [Yu et al., IJCAI 2018](https://www.ijcai.org/proceedings/2018/0505.pdf)

## Free-to-congested and free-to-free scenarios

Each sensor's reference speed is the 85th percentile of its observed training speeds. Let `r` denote speed divided by that reference. Free flow is `r >= 0.80`, slowing is `0.50 <= r < 0.80`, and congestion is `r < 0.50`. Scenario membership requires observed speeds at both the origin and target and a valid reference. The two groups use observed endpoint states and cover a subset of the valid targets. Counts are sensor–origin pairs, so a single slowdown can contribute several pairs. [Scenario metrics](scenario_results.csv)

| Lead | All valid targets | Free-to-congested | Free-to-free |
| --- | ---: | ---: | ---: |
| 15 min | 1,245,040 | 6,372 | 987,633 |
| 30 min | 1,245,022 | 12,857 | 968,500 |
| 60 min | 1,244,986 | 24,181 | 938,433 |

STAEformer had the lowest MAE in both groups at each reported lead. At 30 minutes the best and worst transition MAEs differed by 15.492 mph, compared with 0.477 mph on free-to-free pairs. All five methods overestimated speeds on average during 30-minute transitions into congestion. STAEformer's mean signed error was +20.798 mph on those transitions and −0.013 mph on free-to-free pairs. The 30-row scenario table gives the same sample counts for each method and includes RMSE, MAE and signed bias for both groups at all three leads.

| Method at 30 minutes | Transition MAE | Transition bias | Free-to-free MAE | Free-to-free bias |
| --- | ---: | ---: | ---: | ---: |
| STAEformer | 21.667 | +20.798 | 1.697 | −0.013 |
| DCRNN | 26.369 | +26.009 | 1.742 | +0.077 |
| STGCN | 30.173 | +30.101 | 1.747 | +0.225 |
| STGCN temporal ablation | 36.885 | +36.885 | 1.738 | +0.149 |
| Persistence | 37.159 | +37.159 | 2.174 | +0.016 |

Transitions accounted for 1.03% of valid 30-minute targets, 7.55% of STAEformer's total absolute error and 21.02% of its total squared error. For a scenario with `n` pairs among `N` valid targets at the same lead, its shares are `(n/N) × (scenario MAE / overall MAE)` and `(n/N) × (scenario RMSE / overall RMSE)²`, respectively. The denominators include all valid targets at that lead, and the calculations use the unrounded scores. [Error shares at all three leads](transition_shares.csv)

![STAEformer's error shares and its 30-minute forecast around the observed speed drop.](congestion_transition.png)

## Fixed example of an abrupt slowdown

Sensor 717468 recorded 111 observed free-to-congested pairs at a 30-minute lead on validation. It ranked first among geocoded sensors by that count. The first observed test transition at that sensor ran from 07:00 to 07:30 local time on June 4, 2012. Speed dropped from 66.0 to 24.625 mph, below the sensor's 32.83 mph congestion boundary. The 07:00 forecasts for 07:30 remained in free flow at 65.184 mph for STGCN, 64.769 mph for DCRNN and 64.547 mph for STAEformer. [Case metadata](case.json)

The speed curve places each prediction at its target time. The dotted line marks the map's 07:30 snapshot. The map rings the same sensor and shows the observed and forecast state at all geocoded sensors, using the same coordinates and legend in each panel. This observed-endpoint example illustrates a missed slowdown under the fixed thresholds. The analysis estimates speed errors conditional on the endpoint states. It leaves the exact onset minute and event detection rate unmeasured. [Curve values](curve.csv) · [Map values and states](map_points.csv)

![The 30-minute rolling speed curve with the focal 07:30 target marked.](speed_curve.png)

![Observed and forecast congestion for the same 07:30 target at all 207 sensors.](congestion_map.png)

## Literature context and limits

Li et al. used scheduled sampling to train DCRNN. Our implementation uses bidirectional graph diffusion and a recurrent decoder that starts with a zero input and feeds back its own predictions during both training and inference. STAEformer mixes historical time steps and sensors using separate attention blocks, a learned time-by-sensor embedding and calendar features. Its ability to learn cross-sensor relationships without a fixed adjacency matrix offers one possible explanation for its longer-lead advantage. STAEformer had 1,258,932 trainable parameters, compared with 94,497 for DCRNN and 27,276 for STGCN. The comparison varies both architecture and capacity. [Li et al., ICLR 2018](https://arxiv.org/abs/1707.01926) · [Liu et al., CIKM 2023](https://arxiv.org/abs/2308.10425) · [Project STAEformer implementation](../models/staeformer.md)

Liu et al.'s Table 1 reports 15/30/60-minute METR-LA MAEs of 2.65/2.97/3.34 for STAEformer, 2.67/3.12/3.54 for DCRNN and 2.75/3.15/3.60 for STGCN. In both experiments STAEformer led DCRNN by a wider margin at 60 minutes than at 15 minutes. The project comparison uses its own chronological 70/10/20 split, missing-value rules, run configurations and validation-selected checkpoints. The paper's numbers provide context for the trend. [Published Table 1](https://arxiv.org/pdf/2308.10425#page=3) · [Project protocol](../../docs/protocol.md)

All five methods had higher pooled MAE on test than on validation. The increase was 0.194 mph for STAEformer, 0.312 mph for DCRNN and 0.310 mph for STGCN. Persistence increased by 0.388 mph despite having no fitted parameters, illustrating how the difficulty of the chronological splits can affect this gap. Each trained model used seed 42. Training precision, hardware and stopping epochs differed. The observed ranking describes one run per model on a single network. [Validation metrics](validation_metrics.csv) · [Run index](run_index.csv)

The official scorer used the saved forecasts at their original values. Among 17,000,496 forecasts per method before masking, STGCN produced 55 nonpositive values and its temporal ablation produced 33. Several methods also produced forecasts above the observed training maximum. The prediction-range counts cover all forecasts, while the score denominators use valid targets. [Prediction ranges](prediction_ranges.csv)
