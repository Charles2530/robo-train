# Robo-Train

**具身智能统一训练框架**（Universal Embodied Foundation Stack, UEFS）

Robo-Train 是一个面向具身智能研究的统一训练基础设施。它将多源机器人数据、机器人构型、动作语义、坐标系与场景信息先归一化为通用中间表示（Universal Embodied IR），再按 VLA、3D Policy、World Model 等模型家族切分训练视图，最后通过可插拔的训练框架后端（如 Kai0/OpenPI）执行真实训练。

核心目标：**数据协议统一、训练配置分层、框架后端可插拔**——新增数据集或训练后端时，不需要在统一 CLI 里堆叠 if/else 分支。

## 设计原则

| 原则 | 说明 |
| --- | --- |
| Protocol-first | 数据、机器人、动作、坐标系、场景在选模型之前先归一化 |
| 统一 IR，分叉在 DataView | VLA / 3D / WM 共享 Adapter 与 Processor，在 DataView 层分叉 |
| 分层配置 | 模型、数据集、框架后端、任务四层 YAML 组合，互不继承 |
| 框架插件化 | 每个训练后端实现 `FrameworkPlugin`，注册到 `FRAMEWORK_REGISTRY` |
| 路径在配置里 | 数据集、checkpoint、日志路径写在 YAML，不写死在 Python 代码中 |

## 架构概览

```text
DatasetManifest + ExperimentConfig
  → Adapter          # 外部数据 → Universal Embodied IR
  → Validator        # IR 校验（时间戳、模态、动作语义、机器人兼容性）
  → ProcessorPipeline # IR → EmbodiedBatch
  → TrainingProfile  # DataProfile / ModelFamily / LossProfile / EmbodimentProfile
  → DataView         # VLADataView / Policy3DDataView / WorldModelDataView
  → MixedEpisodeDataLoader + NormStats
  → AlgorithmRegistry + LossRegistry
  → UnifiedEmbodiedPolicy
  → TrainingArtifact # checkpoint、norm stats、processor stats
```

训练框架后端通过插件接入，不侵入数据基础设施：

```text
configs/（分层 YAML）
  → FrameworkPlugin（profile loader / config conversion / env / command / launch spec）
  → 统一 CLI: python -m robo_train.cli.train --framework <name> <profile>
  → 真实后端（如 Kai0 scripts/train.py）
```

更详细的架构说明见 [docs/architecture.md](docs/architecture.md) 与 [docs/framework_mapping.md](docs/framework_mapping.md)。

## 项目结构

```text
robo-train/
├── configs/
│   ├── base/model/              # 共享模型配置（如 pi05.yaml）
│   ├── datasets/                # 数据集 × 机器人构型（与框架无关）
│   └── frameworks/
│       ├── kai0/                # Kai0 后端：base + tasks
│       └── dreamzero/           # 预留占位
├── scripts/frameworks/kai0/     # 常用训练 shell 封装
├── src/frameworks/              # 训练后端插件（kai0、dreamzero 等）
│   ├── kai0/
│   └── dreamzero/
├── src/robo_train/
│   ├── schema/                  # Episode、RobotCard、ActionSemantics、FrameGraph 等 IR
│   ├── data/
│   │   ├── adapters/            # LeRobot、HDF5、RLDS/OXE 等格式适配
│   │   ├── validators/          # IR 校验器
│   │   ├── processors/          # 时间同步、归一化、batch 构建
│   │   ├── views/               # VLA / 3D / WM 训练视图
│   │   └── dataloader/          # 多数据集混合采样
│   ├── training/                # Trainer、Loss、Algorithm、Policy、Artifacts
│   ├── config/                  # 分层 YAML 加载（defaults + deep merge）
│   └── cli/train.py             # 统一训练入口
├── tests/
│   ├── shared/                  # 框架无关的协议与数据测试
│   └── frameworks/kai0/         # Kai0 兼容性测试
├── docs/                        # 架构与设计文档
└── adapt.md                     # 新增数据集 / 训练框架的扩展指南
```

## 快速开始

### 环境安装

```bash
# Python >= 3.10
pip install -e ".[dev]"
```

### 本地 MVP 演示

无需 GPU 和后端依赖，可运行数据到 mock 训练的完整链路：

```bash
PYTHONPATH=src python -m robo_train.scripts.run_local_demo
```

演示流程：合成数据 → Validator → Processor → MockTrainer 一个 epoch。

### 查看可用训练 Profile

```bash
PYTHONPATH=src python -m robo_train.cli.train --framework kai0 pi05_put_the_books_back_table30v2_joint --dry-run
```

### Dry-run 解析训练配置（推荐）

不启动真实训练，只解析 profile 并输出 payload：

```bash
PYTHONPATH=src python -m robo_train.cli.train \
  --framework kai0 \
  pi05_put_the_books_back_table30v2_joint \
  --dry-run --json
```

### 启动 Kai0 训练

**方式一：统一 CLI**

```bash
PYTHONPATH=src python -m robo_train.cli.train \
  --framework kai0 \
  pi05_put_the_books_back_table30v2_joint \
  --exp_name my-run \
  --batch_size 256 \
  --num_train_steps 50000
```

**方式二：Shell 封装（推荐日常使用）**

```bash
# 默认 8 卡 batch=256；单卡时自动降为 batch=8
bash scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh

# 仅查看解析结果
bash scripts/frameworks/kai0/train_put_the_books_back_table30v2_joint.sh --dry-run --json
```

Kai0 后端需要单独配置只读源码目录，默认路径在 `configs/frameworks/kai0/base/kai0_jax.yaml` 的 `launcher.source_root` 中声明。

## 配置分层

任务 Profile 通过 `defaults` 递归组合三层基础配置，再叠加任务专属覆盖：

```text
configs/base/model/pi05.yaml                          # 模型族
configs/datasets/robochallenge_table30v2/aloha_dual_arm.yaml  # 数据集 × 机器人
configs/frameworks/kai0/base/kai0_jax.yaml            # 框架后端（JAX / PyTorch）
configs/frameworks/kai0/tasks/<task>.yaml           # 任务路径、prompt、action 语义、run_name
```

示例任务配置片段：

```yaml
defaults:
  - ../../../base/model/pi05.yaml
  - ../../../datasets/robochallenge_table30v2/aloha_dual_arm.yaml
  - ../base/kai0_jax.yaml

profile:
  config_name: pi05_put_the_books_back_table30v2_joint
  task: put_the_books_back_table30v2_joint
  run_name: run1-put-books-back-table30v2-joint-50000step-8card-bs256

data:
  dataset_path: datasets/RoboChallenge_Table30v2_v2.1_pyav_g2/put_the_books_back
  default_prompt: Place the books back onto the bookshelf.

action:
  representation: joint_position
  action_dim: 14
  use_next_state_as_action: true
```

数据集配置与框架解耦，通过 `supported_frameworks` 声明兼容的后端；不兼容的组合在 profile 加载阶段即报错，而非启动后端后才失败。

## 已支持的数据集

| 数据集家族 | 机器人构型 | 格式 | 框架支持 |
| --- | --- | --- | --- |
| RoboChallenge Table30 | ARX5 单臂 | LeRobot v3 | Kai0 |
| RoboChallenge Table30v2 | ARX5 单臂 / ALOHA 双臂 | LeRobot v3 | Kai0 |
| xiaoyu Task A | AgileX 双臂 | — | Kai0 |
| LIBERO | generic | — | 预留 |

数据集配置说明见 [configs/datasets/README.md](configs/datasets/README.md)。

## 已接入的训练框架

| 框架 | 状态 | 后端 | 说明 |
| --- | --- | --- | --- |
| **Kai0** | 已接入 | JAX / PyTorch（OpenPI） | 通过 plugin 将分层 YAML 转为 `ExperimentConfig` 并启动 `scripts/train.py` |
| **DreamZero** | 预留 | WAM | 目录占位，待后端契约确定后注册 |

Kai0 插件职责划分见 [src/frameworks/kai0/README.md](src/frameworks/kai0/README.md)。

### Kai0 任务 Profile 一览

| Profile | 任务 |
| --- | --- |
| `pi05_arrange_flowers` | 插花（Table30） |
| `pi05_arrange_flowers_table30v2` | 插花（Table30v2） |
| `pi05_arrange_flowers_encode` | 插花视频编码预处理 |
| `pi05_arrange_flowers_sparse` | 插花稀疏采样 |
| `pi05_put_the_books_back_table30v2` | 放回书本（EEF pose） |
| `pi05_put_the_books_back_table30v2_joint` | 放回书本（关节空间，next-state action） |
| `pi05_put_the_books_back_table30v2_joint_delta` | 放回书本（关节 delta action） |
| `pi05_flatten_fold_awbc_torch` | 叠衣服（PyTorch 后端） |

## CLI 参数

```text
python -m robo_train.cli.train --framework <name> <profile> [options]

选项：
  --dry-run              只解析配置，不启动训练
  --json                 以 JSON 格式输出 dry-run payload
  --check-inputs         要求 dataset / checkpoint 路径存在
  --backend-option KEY=VALUE  传递框架专属后端选项（例如 source_root=...）
  --exp_name             实验名称（覆盖 run_name）
  --batch_size           批大小
  --num_train_steps      训练步数
  --num_workers          DataLoader worker 数
  --wandb-enabled        启用 W&B 日志
  --resume / --overwrite checkpoint 行为
```

## 扩展指南

- **新增数据集**：[adapt.md](adapt.md) →「新增数据集」
- **新增训练框架**：[adapt.md](adapt.md) →「新增训练框架」
- **新增模型家族 / Loss**：[adapt.md](adapt.md) →「新增模型家族或训练目标」

扩展时遵循边界：

- 数据适配 → `src/robo_train/data/`
- 框架适配 → `src/frameworks/<name>/`
- 任务与路径 → `configs/`
- 常用命令 → `scripts/frameworks/<name>/`

不要在 `cli/train.py` 中写框架或数据集名称判断。

## 测试

```bash
# 全量测试
pytest -q

# Kai0 profile dry-run 兼容性
python -m robo_train.cli.train --framework kai0 <profile> --dry-run --json
```

测试布局见 [tests/README.md](tests/README.md)。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | 架构边界与 Kai0 兼容策略 |
| [docs/framework_mapping.md](docs/framework_mapping.md) | 与 StarVLA、LeRobot、OpenVLA 等框架的设计对照 |
| [adapt.md](adapt.md) | 数据集与训练框架扩展手册 |
| [configs/datasets/README.md](configs/datasets/README.md) | 数据集配置规范 |
