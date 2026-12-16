# Alvin 的 DCRNN 与 Persistence 正式实验

## 数据与实现

两种方法使用同一份 METR-LA 数据包，遵循协议 v1.0。数据指纹为 `sha256:61a74eeffbe6f6c22d44ed1dbf02f3032ccd14ea88c09c61aa753f427e494219`，包含 34,272 个时间点、207 个站点。训练、验证和测试分别有 23,967、3,416 和 6,844 个预测起点。每个起点用 12 个历史时间步预测未来 12 步，每步间隔 5 分钟。统一评测器从数据包读取真实车速和观测掩码，并校验预测的起点、站点顺序和 mph 单位。[公共实验协议](../../docs/protocol.md) · [数据说明](../../docs/data.md)

- **Persistence** 在每个站点重复预测起点时最近可用的速度，共 12 步。这是确定性基线，直接生成预测和指标。
- **DCRNN** 使用双向有向图扩散和两层扩散卷积 GRU。隐藏宽度为 32，扩散阶数为 2，共 94,497 个可训练参数。解码器逐步生成 12 个预测，再用数据包的 scaler 还原为 mph。[DCRNN 论文](https://arxiv.org/abs/1707.01926) · [项目实现](../../traffic/models/dcrnn/model.py)

## 正式训练与配置锁定

DCRNN 的训练提交为 `9361c882a043884767d43410d04a4ec023ea1459`，运行记录标记 `code_dirty=false`。种子为 42，优化器为 Adam，学习率为 `0.001`，权重衰减为 `0`，batch size 为 `32`。训练上限为 60 epochs，早停耐心为 10。训练使用 Python 3.12.7、NumPy 1.26.4、PyTorch `2.9.0+cu128` 和 CUDA 12.8。包含验证、checkpoint 保存和重载复核的总耗时为 3,889 秒。

按验证集 `all12` MAE 选择了第 36 轮的 checkpoint。第 46 轮触发早停，训练结束时记录的最佳验证 MAE 为 2.8971271921 mph。正式测试使用训练结束时已保存的配置和同一份 checkpoint。第 36 轮是逐轮验证记录中的最优轮次，且配置、权重和训练记录在测试预测文件生成前均已写入。本次交接重载该 checkpoint，逐项复现了已保存的验证和测试预测，并对两个模型的指标重新核算。所交付的测试结果对应这一固定配置和 checkpoint，全程沿用验证集选出的权重。[运行索引与校验值](dcrnn-persistence-formal-runs.json) · [DCRNN 逐轮训练记录](dcrnn-formal-history.csv)

Persistence 的运行元数据保留了最初生成时的 `code_dirty=true`。训练提交 `9361c88` 与 Persistence 记录的提交 `9c26144` 之间，基线实现、数据模块和评测模块的已提交内容一致。本次复核确认两个 split 的基线预测逐项等于各站点在预测起点的最近可用速度。

## 正式评测结果

MAE 和 RMSE 单位均为 mph，数值越低表示误差越小。15、30、60 分钟分别对应第 3、6、12 步。`all12` 汇总所有 12 步的有效预测与实测配对。两个模型在每个 split 和 horizon 使用相同的有效样本数。完整精度、样本数及有符号偏差见 [正式指标 CSV](dcrnn-persistence-formal-metrics.csv)。

| Split | 预测时距 | 有效配对数 | Persistence MAE | DCRNN MAE | Persistence RMSE | DCRNN RMSE |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 验证 | 15 分钟 | 657,752 | 3.225 | 2.575 | 6.033 | 4.964 |
| 验证 | 30 分钟 | 657,743 | 3.830 | 2.924 | 7.544 | 5.946 |
| 验证 | 60 分钟 | 657,751 | 4.806 | 3.359 | 9.627 | 7.031 |
| 验证 | all12 | 7,892,981 | 3.854 | 2.897 | 7.663 | 5.913 |
| 测试 | 15 分钟 | 1,245,040 | 3.499 | 2.822 | 6.418 | 5.375 |
| 测试 | 30 分钟 | 1,245,022 | 4.206 | 3.241 | 8.052 | 6.502 |
| 测试 | 60 分钟 | 1,244,986 | 5.380 | 3.759 | 10.344 | 7.712 |
| 测试 | all12 | 14,940,228 | 4.243 | 3.209 | 8.191 | 6.460 |

在正式测试集上，DCRNN 的 `all12` MAE 比 Persistence 低 1.033 mph，降幅为 24.4%。在 15、30、60 分钟三个时距上，MAE 分别下降 19.3%、22.9%、30.1%。DCRNN 数据来自种子 42 的单次正式训练。

## 复现命令

从包含 DCRNN 实现的仓库根目录运行。数据准备步骤适用于尚未生成数据包的环境。已有数据包时，运行 `traffic.data.check` 核对数据指纹即可。DCRNN 的 CUDA 命令需要支持 CUDA 的 PyTorch 构建。使用团队已核验的 `best.pt`、`config.json` 和 `run.json` 可以直接复现推理与评分。

```powershell
python -m pip install -r requirements-data.txt
python -m traffic.data.download --out data/raw
python -m traffic.data.prepare --raw-dir data/raw --out data/metr-la-v1
python -m traffic.data.check --data data/metr-la-v1
```

从随机权重训练时，以下示例使用新目录 `runs/dcrnn/repro-seed42`。**训练、验证和测试必须指向同一目录。** 如果使用团队保存的原始权重，请跳过训练，并把后面 DCRNN 导出与评分命令中的 `runs/dcrnn/repro-seed42` 替换为 `runs/dcrnn/seed42`。

```powershell
python -m traffic.models.dcrnn.train --data data/metr-la-v1 --config configs/dcrnn.json --seed 42 --run-dir runs/dcrnn/repro-seed42 --device cuda
```

验证集导出与评分。

```powershell
python -m traffic.models.dcrnn.predict --data data/metr-la-v1 --run-dir runs/dcrnn/repro-seed42 --split val --device cuda
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/dcrnn/repro-seed42 --split val
python -m traffic.models.persistence --data data/metr-la-v1 --run-dir runs/persistence/fixed --split val
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/persistence/fixed --split val
```

配置和 checkpoint 锁定后，运行测试集导出与评分。

```powershell
python -m traffic.models.dcrnn.predict --data data/metr-la-v1 --run-dir runs/dcrnn/repro-seed42 --split test --device cuda
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/dcrnn/repro-seed42 --split test
python -m traffic.models.persistence --data data/metr-la-v1 --run-dir runs/persistence/fixed --split test
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/persistence/fixed --split test
```

Git 中的报告、指标、训练记录和运行索引供团队查阅。完整预测与运行文件通过团队私下交接，ZIP 保留 `runs/dcrnn/seed42/` 和 `runs/persistence/fixed/` 路径。DCRNN 的 `best.pt` 随此前单独提供的 checkpoint 包分发。各文件名及 SHA-256 见 [运行索引](dcrnn-persistence-formal-runs.json)。其中 `history.csv` 的校验值对应 ZIP 内含原始换行符的训练记录。
