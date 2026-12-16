# Martin 的数据与 STGCN 交接记录

本页记录公共接口交付时的验证情况，以及后续的模型集成结果。最新安装步骤见[项目首页](../README.md#quick-start)，完整复现流程见[英文指南](../doc/README.md)，最终模型比较见[正式测试结果](../reports/final/README.md)。

## 公共接口与训练记录

早期公共代码合并到 `main` 时的提交为 `9900a3d06b5327b527b69082f255144201603b9d`。正式验证记录通过 `feat/a-training-results` 分支交付。

| PR | Martin 的交付内容 |
| --- | --- |
| [#1](https://github.com/MorningMartin111/SpeedCast-LA/pull/1) | 公共协议、模拟数据与读取接口。最初的共同起点为 `7b281b4efb68de5bdc8a555625dec783dd989ef1`。 |
| [#2](https://github.com/MorningMartin111/SpeedCast-LA/pull/2) | METR-LA 文件校验、站点对齐、数据准备与审计。 |
| [#3](https://github.com/MorningMartin111/SpeedCast-LA/pull/3) | STGCN、纯时间消融、训练、推理与联调测试。 |
| [#4](https://github.com/MorningMartin111/SpeedCast-LA/pull/4) | 种子 42 的正式训练日志、配置、最佳轮次与校验值。 |
| [#9](https://github.com/MorningMartin111/SpeedCast-LA/pull/9) | 整合项目首页、正式结果入口和可移植的运行命令。 |
| [#10](https://github.com/MorningMartin111/SpeedCast-LA/pull/10) | 完整依赖入口、离线 CPU 演示与回归测试。 |

## 可重复核对的输入

- `traffic.data.dataset.load_bundle` 读取约定格式的数据包。模拟数据的训练、验证、测试起点数为 `61/1/13`，传感器顺序为 `S02,S01,S03`。起点 96 对应 08:00，第 3 步对应 08:15，两个有效目标的手算 MAE 为 15.375 mph。详见[模拟数据检查](validation-a0.md)。
- METR-LA 包含 34,272 个时间点和 207 个站点。图的前三个站点 ID 为 `773869,767541,767542`。训练、验证和测试的起点数分别为 23,967、3,416 和 6,844。原始文件的来源及校验值见[数据说明](data.md)。
- 正式数据指纹为 `sha256:61a74eeffbe6f6c22d44ed1dbf02f3032ccd14ea88c09c61aa753f427e494219`。团队在同一站点顺序和数据指纹下导出并评分。

## 训练阶段与后续验证

- A0 和 A1 阶段分别完成 9 项数据接口测试和 5 项数据准备测试。加入模型后，当时的 22 项测试通过。历史 CPU 联调证据见[运行记录](../reports/models/stgcn-runs.json)和[逐轮记录](../reports/models/stgcn-history.csv)。
- A2 和 A3 阶段采用种子 42、最多 60 轮和早停耐心 10。完整版有 27,276 个参数，训练 60 轮，最佳第 58 轮的验证 MAE 为 3.0121139473 mph。纯时间版有 23,180 个参数，训练 46 轮，最佳第 36 轮的验证 MAE 为 3.2402696340 mph。验证差值为 0.2281556867 mph。正式比较只使用种子 42。
- A4 阶段记录了[正式配置与校验值](../reports/models/stgcn-formal-runs.json)和[逐轮日志](../reports/models/stgcn-formal-history.csv)。两版最佳权重分别保存在 `runs/stgcn/seed42/best.pt` 和 `runs/stgcn_temporal/seed42/best.pt`。完整权重和预测文件由团队单独保存。

Alvin 提供了 DCRNN、Persistence 和[统一评分器](../traffic/eval/run.py)。David 实现了 STAEformer、训练 notebook 与[拥堵场景分析](../traffic/viz/scenarios.py)。Martin 执行 STAEformer 正式训练，David 独立复核验证结果，两人确认最佳权重和配置。

Martin 导出两版 STGCN 和 STAEformer 的预测，并与 Alvin 提供的两组预测一起评分。五组验证和测试预测的形状分别为 `[3416,12,207]` 和 `[6844,12,207]`。David 完成了五组预测的可视化与讨论。详见[验证指标](../reports/final/validation_metrics.csv)、[测试指标](../reports/final/test_metrics.csv)和[场景结果](../reports/final/scenario_results.csv)。
