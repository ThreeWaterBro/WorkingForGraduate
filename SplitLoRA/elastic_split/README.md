# ElasticSplit 异构设备联邦学习框架

<p align="center">
  <img src="../../figures/logo.jpg" width="30%" alt="ElasticSplit" />
</p>

<p align="center">
  <a href="../../README.md">English</a> |
  <a href="#">中文</a>
</p>

---

## 目录

- [概述](#概述)
- [特性](#特性)
- [快速开始](#快速开始)
- [命令行参数](#命令行参数)
- [运行示例](#运行示例)
- [预期输出](#预期输出)
- [架构说明](#架构说明)
- [日志分析](#日志分析)

---

## 概述

ElasticSplit 是一个异构设备联邦学习框架，支持 **FROZEN** 和 **ACTIVE** 两种客户端模式：

- **FROZEN 模式**: 设备端模型完全冻结，仅执行前向传播，输出激活值
- **ACTIVE 模式**: 设备端模型参与训练，执行 LoRA 微调

本框架实现了 **三服务器架构**：
1. **Central Server**: 负责 Additional Forward、损失计算、反向传播
2. **Aggregation Server**: 负责 LoRA 适配器的聚合与分发
3. **Elastic Server**: 统一调度器，协调客户端与服务器通信

---

## 特性

- ✅ **异构设备支持**: 不同客户端可根据设备能力分配不同层数
- ✅ **异构 LoRA 聚合**: 支持不同客户端使用不同 rank 的 LoRA (HSplitLoRA)
- ✅ **异步训练**: 客户端与服务器并行工作，提高效率
- ✅ **快照隔离**: 高效的并发控制，避免死锁
- ✅ **量化通信**: Frozen 客户端激活值量化传输，减少带宽
- ✅ **超时刷新**: 防止 Frozen 缓冲区阻塞

---

## 快速开始

### 安装依赖

```bash
cd SplitLoRA/examples
pip install -r requirements.txt
```

### 运行测试

```bash
# 基本测试
cd SplitLoRA
python -m elastic_split.main --num_clients 3 --num_rounds 5

# 异构测试
python -m elastic_split.main --num_clients 5 --frozen_ratio 0.4 --heterogeneous_ranks "4,8,12" --num_rounds 10

# 查看所有参数
python -m elastic_split.main --help
```

---

## 命令行参数

### 模型配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | `gpt2` | 模型名称 (gpt2, gpt2-medium, etc.) |
| `--cut_layer` | `3` | 客户端切割层数 (Client 层数) |
| `--lora_rank` | `8` | LoRA 秩 |
| `--lora_alpha` | `128` | LoRA alpha 参数 |
| `--lora_dropout` | `0.0` | LoRA dropout 率 |

### 服务器配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--aggregation_interval` | `5` | 聚合间隔 (每多少轮聚合一次) |
| `--enable_heterogeneous` | `True` | 启用异构 LoRA 聚合 (HSplitLoRA) |
| `--frozen_buffer_size` | `4` | Frozen 客户端缓冲区大小 |

### 客户端配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_clients` | `5` | 客户端数量 |
| `--frozen_ratio` | `0.4` | Frozen 客户端比例 (0.0-1.0) |
| `--local_steps` | `5` | 每轮本地训练步数 |
| `--heterogeneous_ranks` | `"4,8,12"` | 异构客户端的 LoRA 秩列表 |

### 训练配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_rounds` | `100` | 训练轮数 |
| `--batch_size` | `4` | 批次大小 |
| `--seq_len` | `128` | 序列长度 |
| `--learning_rate` | `5e-5` | 学习率 |
| `--weight_decay` | `0.01` | 权重衰减 |
| `--grad_clip` | `1.0` | 梯度裁剪阈值 |

### 运行配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--mode` | `single_node_test` | 运行模式 (single_node_test / distributed) |
| `--device` | `cuda` or `cpu` | 计算设备 |
| `--experiment_name` | `elastic_split_exp` | 实验名称 |
| `--log_interval` | `1` | 日志打印间隔 |
| `--save_interval` | `10` | 模型保存间隔 |
| `--seed` | `42` | 随机种子 |

---

## 运行示例

### 示例 1: 基本测试 (3 客户端)

```bash
python -m elastic_split.main \
    --num_clients 3 \
    --num_rounds 5 \
    --frozen_ratio 0.33 \
    --log_interval 1
```

### 示例 2: 异构 LoRA 测试

```bash
python -m elastic_split.main \
    --num_clients 5 \
    --num_rounds 20 \
    --frozen_ratio 0.4 \
    --heterogeneous_ranks "4,8,12" \
    --aggregation_interval 5 \
    --enable_heterogeneous
```

### 示例 3: 完整配置

```bash
python -m elastic_split.main \
    --model_name gpt2 \
    --cut_layer 3 \
    --lora_rank 8 \
    --num_clients 10 \
    --frozen_ratio 0.5 \
    --heterogeneous_ranks "4,8,12" \
    --num_rounds 100 \
    --batch_size 4 \
    --aggregation_interval 5 \
    --enable_heterogeneous \
    --device cpu \
    --experiment_name my_experiment \
    --log_interval 5
```

---

## 预期输出

### 正常运行输出

```
============================================================
Starting Single-Node Test Mode
============================================================
2026-03-16 10:30:00 - elastic_split.main - INFO - ElasticSplit Training Configuration:
2026-03-16 10:30:00 - elastic_split.main - INFO -   model_name: gpt2
2026-03-16 10:30:00 - elastic_split.main - INFO -   cut_layer: 3
2026-03-16 10:30:00 - elastic_split.main - INFO -   lora_rank: 8
2026-03-16 10:30:00 - elastic_split.main - INFO -   num_clients: 3
2026-03-16 10:30:00 - elastic_split.main - INFO -   frozen_ratio: 0.33
2026-03-16 10:30:00 - elastic_split.main - INFO -   num_rounds: 5
2026-03-16 10:30:00 - elastic_split.main - INFO -   aggregation_interval: 5
2026-03-16 10:30:00 - elastic_split.main - INFO - 
2026-03-16 10:30:00 - elastic_split.main - INFO - Initializing Central Server...
2026-03-16 10:30:00 - elastic_split.central_server - INFO - Central Server model initialized on cpu
2026-03-16 10:30:00 - elastic_split.main - INFO - Central Server: CentralServer(cut_layer=3, lora_rank=8, device=cpu)
2026-03-16 10:30:00 - elastic_split.main - INFO - Initializing Aggregation Server...
2026-03-16 10:30:00 - elastic_split.main - INFO - Aggregation Server: AggregationServer(version=0, total_aggregations=0, heterogeneous=True)
2026-03-16 10:30:00 - elastic_split.main - INFO - Created 3 clients: 1 FROZEN, 2 ACTIVE
2026-03-16 10:30:00 - elastic_split.main - INFO - Initializing client models...
2026-03-16 10:30:00 - elastic_split.main - INFO - Client 0 (FROZEN) initialized
2026-03-16 10:30:00 - elastic_split.main - INFO - Client 1 (ACTIVE) initialized
2026-03-16 10:30:00 - elastic_split.main - INFO - Client 2 (ACTIVE) initialized
2026-03-16 10:30:00 - elastic_split.main - INFO - ============================================================
2026-03-16 10:30:00 - elastic_split.main - INFO - Starting Training: 5 rounds
2026-03-16 10:30:00 - elastic_split.main - INFO - ============================================================
2026-03-16 10:30:05 - elastic_split.main - INFO - Round 1/5 | Time: 5.23s | Version: 0 | Central Loss: 3.4521
2026-03-16 10:30:10 - elastic_split.main - INFO - Round 2/5 | Time: 4.89s | Version: 0 | Central Loss: 3.1245
2026-03-16 10:30:15 - elastic_split.main - INFO - Round 3/5 | Time: 4.56s | Version: 0 | Central Loss: 2.9876
2026-03-16 10:30:20 - elastic_split.main - INFO - Round 4/5 | Time: 4.32s | Version: 0 | Central Loss: 2.6543
2026-03-16 10:30:25 - elastic_split.main - INFO - Round 5/5 | Time: 4.15s | Version: 0 | Central Loss: 2.4321
2026-03-16 10:30:25 - elastic_split.main - INFO - Training completed, flushing remaining updates...
2026-03-16 10:30:25 - elastic_split.main - INFO - ============================================================
2026-03-16 10:30:25 - elastic_split.main - INFO - Final Statistics
2026-03-16 10:30:25 - elastic_split.main - INFO - ============================================================
2026-03-16 10:30:25 - elastic_split.main - INFO - Central Server: {'total_requests': 5, 'average_loss': 2.9301, 'device': 'cpu', 'cut_layer': 3, 'lora_rank': 8}
2026-03-16 10:30:25 - elastic_split.main - INFO - Aggregation Server: {'current_version': 0, 'total_aggregations': 0, 'total_clients_served': 0, ...}
2026-03-16 10:30:25 - elastic_split.main - INFO - ElasticSplit Training Finished Successfully!
```

### 异构模式输出

```
============================================================
Starting Single-Node Test Mode
============================================================
...
2026-03-16 10:35:00 - elastic_split.main - INFO - Created 5 clients: 2 FROZEN, 3 ACTIVE
2026-03-16 10:35:00 - elastic_split.main - INFO - Heterogeneous ranks: [4, 8, 12]
...
2026-03-16 10:35:05 - elastic_split.main - INFO - Round 1/10 | Time: 6.12s | Version: 0 | Central Loss: 3.5214
2026-03-16 10:35:10 - elastic_split.main - INFO - Round 2/10 | Time: 5.87s | Version: 0 | Central Loss: 3.2156
2026-03-16 10:35:15 - elastic_split.main - INFO - Round 3/10 | Time: 5.64s | Version: 0 | Central Loss: 2.9843
2026-03-16 10:35:20 - elastic_split.main - INFO - Round 4/10 | Time: 5.45s | Version: 0 | Central Loss: 2.7654
2026-03-16 10:35:25 - elastic_split.main - INFO - Round 5/10 | Time: 5.32s | Version: 1 | Central Loss: 2.5432
                         ↑ 聚合触发
2026-03-16 10:35:25 - elastic_split.aggregation_server - DEBUG - Aggregation completed in 125.43ms, version=1, clients=3
2026-03-16 10:35:30 - elastic_split.main - INFO - Round 6/10 | Time: 5.28s | Version: 1 | Central Loss: 2.3876
...
```

---

## 架构说明

### 三服务器架构

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ElasticSplit                                │
│                                                                     │
│  ┌─────────────┐     ┌─────────────────┐     ┌──────────────────┐ │
│  │   Client    │     │   Central       │     │   Aggregation    │ │
│  │             │     │   Server        │     │   Server         │ │
│  │ ┌─────────┐ │     │                 │     │                  │ │
│  │ │ FROZEN  │─┼────►│ Additional     │     │ LoRA 聚合        │ │
│  │ └─────────┘ │     │ Forward +       │     │ (HSplitLoRA)     │ │
│  │ ┌─────────┐ │     │ Backward        │     │                  │ │
│  │ │ ACTIVE  │─┼────►│                 │◄────┤                  │ │
│  │ └─────────┘ │     └────────┬────────┘     └────────┬─────────┘ │
│  └──────┬──────┘              │                       │            │
│         │                     │                       │            │
│         │    ┌────────────────┴───────────────────────┘           │
│         │    │                                                    │
│         ▼    ▼                                                    │
│  ┌─────────────────────────────────────────────┐                  │
│  │           Elastic Server (调度器)            │                  │
│  │  - Frozen Buffer (支持超时刷新)              │                  │
│  │  - 路由策略 (FROZEN→Central, ACTIVE→Agg)   │                  │
│  │  - 版本控制 (快照隔离)                       │                  │
│  └─────────────────────────────────────────────┘                  │
└─────────────────────────────────────────────────────────────────────┘
```

### 训练流程

```
┌─────────────────────────────────────────────────────────────┐
│                    初始化阶段                                │
│  1. CentralServer 加载基础模型 + Server 侧 LoRA           │
│  2. AggregationServer 初始化                               │
│  3. 创建多个 Clients (FROZEN + ACTIVE)                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    每轮训练 (Round N)                       │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Phase 1: 并行计算                                    │   │
│  │   - Frozen Clients: Forward → Quantize → Upload    │   │
│  │   - Active Clients: Sync LoRA → Forward → Backward │   │
│  └──────────────────────────────────────────────────────┘   │
│                              │                               │
│                              ▼                               │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Phase 2: 服务器处理                                  │   │
│  │   - Central: Additional Forward + Loss + Backward  │   │
│  │   - ElasticServer: 路由到 Central 处理 Frozen        │   │
│  │   - 支持超时刷新 Frozen Buffer (避免阻塞)           │   │
│  └──────────────────────────────────────────────────────┘   │
│                              │                               │
│                              ▼                               │
│  ┌──────────────────────────────────────────────────────┐   │
│  │ Phase 3: 聚合 (每 aggregation_interval 轮)           │   │
│  │   - Aggregation: 收集 Active Clients 的 LoRA 更新   │   │
│  │   - 异构聚合: 拼接矩阵 (HSplitLoRA)                 │   │
│  │   - 同步到 CentralServer                           │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    结束阶段                                 │
│  flush_frozen_buffer() - 确保所有 Frozen 更新处理完毕       │
└─────────────────────────────────────────────────────────────┘
```

---

## 日志分析

### 使用 ExperimentLogger

```python
from elastic_split import ExperimentLogger, ClientUpdateLog, AggregationLog

# 创建日志记录器
logger = ExperimentLogger(
    experiment_name='my_experiment',
    log_dir='./logs'
)

# 记录客户端更新
update_log = ClientUpdateLog(
    client_id=0,
    client_type='ACTIVE',
    round=1,
    timestamp=time.time(),
    forward_time_ms=100.0,
    transmission_time_ms=50.0,
    grad_norm=0.5,
    loss=2.5
)
logger.log_client_update(update_log)

# 记录聚合事件
agg_log = AggregationLog(
    round=1,
    timestamp=time.time(),
    num_frozen_updates=2,
    num_active_updates=3,
    global_loss=2.3,
    avg_staleness=0.5
)
logger.log_aggregation(agg_log)

# 生成报告
logger.print_summary()
logger.save_report()
```

### 输出指标

| 指标类型 | 说明 |
|----------|------|
| **收敛指标** | final_loss, convergence_round, loss_curve |
| **公正性指标** | grad_norm_ratio (Frozen/Active 梯度范数比) |
| **延迟指标** | forward_time_ms, transmission_time_ms |
| **Staleness 指标** | avg_staleness, max_staleness |

---

## 常见问题

### Q1: 如何选择合适的 frozen_ratio？

- 资源受限设备多 → 提高 frozen_ratio
- 参与设备性能较好 → 降低 frozen_ratio

### Q2: 异构模式什么时候启用？

当客户端设备能力差异较大时启用，例如：
- 树莓派 (rank=4)
- Jetson Nano (rank=8)
- 桌面 GPU (rank=12)

### Q3: 聚合间隔 (aggregation_interval) 如何设置？

- 值越小 → 聚合越频繁，收敛越快，但通信开销大
- 值越大 → 聚合越少，通信开销小，但可能影响收敛速度

建议值：3-10

---

## 参考

- [SplitFM 主 README](../../README.md)
- [SplitLoRA 论文](https://arxiv.org/abs/2407.00952)
- [SplitFrozen 论文](https://arxiv.org/abs/2503.18986)

---

## License

MIT License
