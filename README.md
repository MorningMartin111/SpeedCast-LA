# SpeedCast LA

ECE1553 多站点交通速度预测项目：在同一份 METR-LA 数据、时间切分和掩码约定上比较 Persistence、STGCN、DCRNN、STAEformer，并展示拥堵分布。A 负责公共数据、STGCN 和空间消融；B 负责统一评测与 DCRNN；C 负责 STAEformer、场景分组、可视化及最终报告。

公共实验约定见 [docs/protocol.md](docs/protocol.md)，A 的任务范围见 [docs/tasks/A_DATA_STGCN.md](docs/tasks/A_DATA_STGCN.md)。

从仓库根目录运行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m traffic.data.fixture --out data/fixture-v1
python -m traffic.data.check --data data/fixture-v1 --fixture
python -m unittest discover -s tests -p "test_data.py" -v
```

Linux/macOS 激活方式为 `source .venv/bin/activate`。本机验证环境见 [docs/environment.md](docs/environment.md)。

公共读取入口：

```python
from torch.utils.data import DataLoader
from traffic.data.dataset import load_bundle

bundle = load_bundle("data/fixture-v1")
batch = next(iter(DataLoader(bundle.dataset("test"), batch_size=4)))
print(bundle.data_id, bundle.sensor_ids)
print({name: tuple(value.shape) for name, value in batch.items()})
```

fixture 固定 120 行、3 个站点，节点轴 `S02,S01,S03`，训练/验证/测试起点数 `61/1/13`。输入 `x[B,12,N,3]`，标签 `y_mph[B,12,N]`。起点 `o=96` 为 08:00，第 3 步为 08:15；Persistence 的该步有效目标数为 2，MAE 为 15.375 mph。

原始数据、生成的数据包、完整预测与模型权重通过复现命令生成，默认不提交 Git。B、C 可先接入 fixture，随后同步正式数据包的 `data_id`。

### Persistence 与统一评分

在项目根目录执行以下命令，生成 fixture 的预测文件和指标表：

```powershell
python -m traffic.models.persistence --data data/fixture-v1 --run-dir runs/fixture/persistence/fixed --split test
python -m traffic.eval.run --data data/fixture-v1 --run-dir runs/fixture/persistence/fixed --split test
python -m unittest discover -s tests -p "test_eval*.py" -v
```

第一条命令把每站点起点时的 `last_mph` 重复到 12 步，生成 `run.json` 和 `test.npz`。第二条命令从数据包读取原始标签和掩码，校验预测的单位、数据指纹及起点和站点顺序，然后生成 `metrics_test.csv`。表中的 `3`、`6`、`12` 各自只统计该步，`all12` 汇总全部有效元素。起点 `96` 的手算结果由测试单独验证，CSV 汇总完整 split。

正式 Persistence 使用 `--data data/metr-la-v1 --run-dir runs/persistence/fixed`。先生成并评分 `--split val`，配置锁定后再处理 `--split test`。

正式 METR-LA 数据已验证，可从 DCRNN 作者来源重建：

```powershell
python -m pip install -r requirements-data.txt
python -m traffic.data.download --out data/raw
python -m traffic.data.prepare --raw-dir data/raw --out data/metr-la-v1
python -m traffic.data.check --data data/metr-la-v1
```

实测 `T=34272,N=207`，train/val/test 为 `23967/3416/6844` 个起点。正式 `data_id` 为 `sha256:61a74eeffbe6f6c22d44ed1dbf02f3032ccd14ea88c09c61aa753f427e494219`。来源、原文件 SHA-256、数据质量和时间摘要见 [docs/data.md](docs/data.md)。

STGCN 和纯时间消融已实现，先在 CPU 上运行小样本：

```powershell
python -m traffic.models.stgcn.train --data data/fixture-v1 --config configs/stgcn.json --seed 42 --run-dir runs/fixture/stgcn/seed42 --device cpu --max-epochs 1
python -m traffic.models.stgcn.predict --data data/fixture-v1 --run-dir runs/fixture/stgcn/seed42 --split val --check-only
python -m traffic.models.stgcn.train --data data/fixture-v1 --config configs/stgcn_temporal.json --seed 42 --run-dir runs/fixture/stgcn_temporal/seed42 --device cpu --max-epochs 1
python -m traffic.models.stgcn.predict --data data/fixture-v1 --run-dir runs/fixture/stgcn_temporal/seed42 --split val --check-only
python -m unittest discover -s tests -v
```

训练的运行目录必须为空。`--check-only` 在内存中验证完整 split 的形状、mph 单位、有限性及起点/节点顺序。去掉此标志时，`predict` 调用 `traffic.eval.io.write_predictions` 把预测导出到对应的 `val.npz` 或 `test.npz`。已有正式 checkpoint 时，可从项目根目录导出并评分验证集：

```powershell
python -m traffic.models.stgcn.predict --data data/metr-la-v1 --run-dir runs/stgcn/seed42 --split val
python -m traffic.eval.run --data data/metr-la-v1 --run-dir runs/stgcn/seed42 --split val
```

纯时间模型使用 `runs/stgcn_temporal/seed42` 作为运行目录，这两条命令的其他参数相同。

正式数据单批训练检查（用于验证接口，运行记录标记 `smoke_only`）：

```powershell
python -m traffic.models.stgcn.train --data data/metr-la-v1 --config configs/stgcn.json --seed 42 --run-dir runs/smoke/stgcn/seed42 --device cpu --max-epochs 1 --max-train-batches 1
python -m traffic.models.stgcn.predict --data data/metr-la-v1 --run-dir runs/smoke/stgcn/seed42 --split val --check-only
```

正式训练去掉 `--max-epochs` 和 `--max-train-batches`，使用新目录 `runs/stgcn/seed42`；默认最多 60 epochs、早停耐心 10 次。消融同时替换配置为 `configs/stgcn_temporal.json`、目录为 `runs/stgcn_temporal/seed42`，保持相同种子与预算。结构、引用、验收、完整命令和正式训练结果与待接入的统一评测见 [reports/models/stgcn.md](reports/models/stgcn.md)。

A 的 PR 顺序、可直接发给 B/C 的消息和下一步依赖见 [docs/handoff-a.md](docs/handoff-a.md)。

## STAEformer 与拥堵报告

用 Python 3.11 或更新版本安装 `requirements-c.txt`，在 [训练 notebook](notebooks/train_staeformer.ipynb) 中选择该环境并运行全部单元。默认在 CPU 上训练 3 站点 fixture 一轮，保存最佳 checkpoint、实际配置和验证日志。 [C 的复现与交接记录](reports/models/staeformer.md)
