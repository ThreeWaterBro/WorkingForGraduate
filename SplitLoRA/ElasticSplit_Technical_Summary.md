# ElasticSplit 技术总结文档

> **文档版本**: v1.0  
> **创建日期**: 2026-03-12  
> **项目路径**: `SplitLoRA/`  
> **核心框架**: 基于 SplitLoRA 框架，融合 SplitFrozen 核心思想

---

## 一、整体开发概述

### 1.1 项目背景与目标

ElasticSplit 是一个面向**异构设备场景**的联邦学习微调框架，其核心设计理念如下：

| 特性 | SplitLoRA (原始) | ElasticSplit (本文档) |
|------|-----------------|---------------------|
| 客户端模型 | 所有客户端层数相同 | **支持异构层数分配** |
| 客户端训练 | LoRA 微调（需要梯度） | **冻结客户端，仅推理** |
| 服务端训练 | 剩余层 + LoRA | **完整层 + LoRA + Additional Forward** |
| Non-IID 处理 | 无 | **Activation Shuffling** |
| 并行方式 | 两阶段 | **三阶段流水线并行** |

### 1.2 核心功能特性

```text
┌─────────────────────────────────────────────────────────────────┐
│                      ElasticSplit 核心架构                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐       │
│  │  Client 1   │    │  Client 2   │    │  Client 3   │       │
│  │ (3 Layers)  │    │ (2 Layers)  │    │ (1 Layer)   │       │
│  │  Frozen ✱   │    │  Frozen ✱   │    │  Frozen ✱   │       │
│  └──────┬──────┘    └──────┬──────┘    └──────┬──────┘       │
│         │                  │                  │                │
│         ▼                  ▼                  ▼                │
│  ┌──────────────────────────────────────────────────────┐       │
│  │          Activation Shuffling (可选)                  │       │
│  │    聚合 → 打乱 → 重新分割 → 缓解 Non-IID 问题          │       │
│  └──────────────────────────┬───────────────────────────┘       │
│                             │                                    │
│                             ▼                                    │
│  ┌──────────────────────────────────────────────────────┐       │
│  │              Server (Additional Forward)               │       │
│  │  • Client 1: 直接使用 hidden_states                    │       │
│  │  • Client 2: 前向 1 层 → hidden_states               │       │
│  │  • Client 3: 前向 2 层 → hidden_states               │       │
│  │  • 所有客户端: 剩余层 + LoRA 微调                      │       │
│  └──────────────────────────────────────────────────────┘       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 二、基于 SplitFrozen/SplitLoRA 的迭代背景

### 2.1 SplitFrozen 核心继承点

| 核心特性 | 实现位置 | 论文描述 |
|---------|---------|---------|
| **客户端冻结** | `freeze_client_model()` 函数 | 设备端模型层完全冻结，仅执行前向传播，不计算梯度 |
| **Additional Forward** | `GPT2Model_Server.forward()` | 服务器执行额外前向传播，补偿客户端层数差异 |
| **LoRA 集中化** | `lora.mark_only_lora_as_trainable()` | 所有 LoRA 参数仅在服务器端更新 |
| **Activation Shuffling** | `train_validate()` 函数 | 聚合并打乱所有设备激活，缓解 Non-IID 数据分布 |

### 2.2 SplitLoRA 迭代修改点

| 修改点 | 原始 SplitLoRA | ElasticSplit |
|-------|---------------|--------------|
| 客户端优化器 | 每个客户端独立优化器 | **SplitFrozen 模式下为 None** |
| 客户端梯度反向传播 | 每个客户端执行 backward | **SplitFrozen 模式下跳过** |
| 客户端 LoRA 聚合 | 每 100 步聚合 | **SplitFrozen 模式下跳过** |
| 动态客户端数量 | 硬编码 3 个 | **可配置 `num_clients`** |
| 层数分配 | 统一 3 层 | **异构 `client_layers`** |

---

## 三、完整开发工作内容

### 3.1 需求梳理与方案设计

1. **异构设备层数分配**
   - 强设备: 3 层 (Client 1)
   - 中等设备: 2 层 (Client 2)
   - 弱设备: 1 层 (Client 3)

2. **冻结客户端模型**
   - 所有客户端参数 `requires_grad = False`
   - 仅保留嵌入层和 Transformer 层的前向推理能力

3. **服务器 Additional Forward**
   - 客户端层数 < `cut_layer` 时，服务器执行补偿前向
   - 确保不同层数客户端的输出能正确对接

4. **Activation Shuffling**
   - 收集所有客户端的 `hidden_states`
   - 沿着 batch 维度拼接 → 随机打乱 → 重新分割

5. **三阶段流水线并行** (可选)
   - Stage 1: 设备端前向传播
   - Stage 2: 激活传输
   - Stage 3: 服务器训练

6. **动态客户端数量支持**
   - 可配置 `num_clients` 参数
   - 动态创建数据加载器

### 3.2 代码开发模块

| 模块 | 文件路径 | 功能描述 |
|-----|---------|---------|
| 训练入口 | `examples/src/gpt2_ft_sfl.py` | 主训练脚本，支持 SplitLoRA/SplitFrozen 模式切换 |
| 模型定义 | `examples/src/splitmodel.py` | 客户端/服务器模型实现，含 Additional Forward |
| 数据处理 | `examples/src/data_utils.py` | 数据集加载与预处理 |
| 优化器 | `examples/src/optimizer.py` | 优化器与学习率调度器创建 |
| 分布式 | `examples/src/gpu.py` | 分布式训练支持函数 |

### 3.3 缺陷修复与优化

| 问题 | 原因 | 解决方案 |
|-----|------|---------|
| `freeze_client_model` 返回 None | 函数未返回模型 | 添加 `return client_model` |
| `RandomSampler.set_epoch` 报错 | RandomSampler 无此方法 | 条件判断跳过 |
| 梯度丢失 | 冻结模型输出无梯度 | `hidden_states.requires_grad_(True)` |
| 日志格式错误 | Header 与数据列不匹配 | 修正为 `epoch,step,lr,loss,client_layers` |
| 客户端数量固定 | 硬编码 3 个 | 动态 `create_train_data_loaders` |

---

## 四、代码修改详情

### 4.1 `examples/src/gpt2_ft_sfl.py` (主训练脚本)

#### 4.1.1 新增命令行参数

```python
# 文件路径: SplitLoRA/examples/src/gpt2_ft_sfl.py

# 新增参数 (行 142-182)
parser.add_argument(
    "--train_mode",
    type=str,
    default="splitlora",
    choices=["splitlora", "splitfrozen"],
    help="Training mode: splitlora (original) or splitfrozen (frozen client)"
)

parser.add_argument(
    "--cut_layer",
    type=int,
    default=3,
    help="Server cut layer index (default: 3)"
)

parser.add_argument(
    "--client_layers",
    type=str,
    default="3,3,3",
    help="Comma-separated list of client layer counts (e.g., '1,2,3')"
)

parser.add_argument(
    "--num_clients",
    type=int,
    default=3,
    help="Number of clients for federated learning (default: 3)"
)

parser.add_argument(
    "--enable_activation_shuffle",
    action="store_true",
    help="Enable activation shuffling to handle Non-IID data"
)

parser.add_argument(
    "--enable_pipeline",
    action="store_true",
    help="Enable three-stage pipeline parallelism"
)
```

#### 4.1.2 客户端冻结函数

```python
# 文件路径: SplitLoRA/examples/src/gpt2_ft_sfl.py (行 313-317)

def freeze_client_model(client_model):
    """
    冻结客户端模型的所有参数
    
    说明: SplitFrozen 模式下，客户端仅执行前向传播，
    不参与梯度计算和参数更新
    """
    for param in client_model.parameters():
        param.requires_grad = False
    return client_model  # 必须返回模型！
```

#### 4.1.3 三阶段流水线并行类

```python
# 文件路径: SplitLoRA/examples/src/gpt2_ft_sfl.py (行 323-451)

class SplitFrozenPipeline:
    """
    三阶段流水线并行实现
    
    特性:
    - Stage 1: 设备端前向传播 (并行)
    - Stage 2: 激活传输 (可压缩)
    - Stage 3: 服务器训练 (LoRA 更新)
    """
    
    def __init__(self, max_queue_size: int = 10):
        self.forward_queue = Queue(maxsize=max_queue_size)
        self.transmit_queue = Queue(maxsize=max_queue_size)
        self.train_queue = Queue(maxsize=max_queue_size)
        self.stop_event = threading.Event()
    
    def device_forward_stage(self, client_model, input_data, client_idx: int):
        """Stage 1: 客户端设备前向传播"""
        hidden_states, presents, w_client = client_model(input_data)
        return {
            'client_idx': client_idx,
            'hidden_states': hidden_states,
            'presents': presents,
            'client_layer_count': client_model.num_layers,
        }
    
    def server_training_stage(self, server_model, transmit_result, ...):
        """Stage 3: 服务器训练"""
        # Additional Forward + LoRA 更新
        ...
```

#### 4.1.4 动态数据加载器创建

```python
# 文件路径: SplitLoRA/examples/src/gpt2_ft_sfl.py (行 890-948)

def create_train_data_loaders(args, num_clients):
    """
    动态创建训练数据加载器列表
    
    Args:
        args: 命令行参数
        num_clients: 客户端数量
    
    Returns:
        train_data_list: 训练数据列表
        train_loader_list: 训练数据加载器列表
    
    示例:
        num_clients=3 时，创建 train_data0, train_data1, train_data2
    """
    train_data_paths = []
    for i in range(num_clients):
        path_attr = f'train_data{i}'
        if hasattr(args, path_attr):
            train_data_paths.append(getattr(args, path_attr))
        else:
            train_data_paths.append(args.train_data0)
    
    # 创建数据集和加载器
    train_data_list = []
    for data_path in train_data_paths:
        train_data = FT_Dataset(data_path, args.train_batch_size, ...)
        train_data_list.append(train_data)
    
    # 创建 DataLoader 列表
    train_loader_list = []
    for train_data in train_data_list:
        loader = DataLoader(train_data, batch_size=...)
        train_loader_list.append(loader)
    
    return train_data_list, train_loader_list
```

#### 4.1.5 Activation Shuffling 实现

```python
# 文件路径: SplitLoRA/examples/src/gpt2_ft_sfl.py (行 634-666)

# Activation Shuffling: 收集所有设备的激活，聚合后打乱
if args.enable_activation_shuffle and args.train_mode == "splitfrozen":
    # 存储当前客户端的激活
    activation_buffer.append(client_hidden_states)
    labels_buffer.append(_target)
    
    # 收集完所有客户端后执行打乱
    if len(activation_buffer) == args.num_clients:
        # 沿着 batch 维度拼接: [batch_size*num_clients, seq_len, hidden_dim]
        all_hidden = torch.cat(activation_buffer, dim=0)
        
        # 随机打乱
        perm = torch.randperm(batch_size_total)
        all_hidden = all_hidden[perm]
        
        # 重新分割回各个客户端
        hidden_states_list = torch.split(all_hidden, client_hidden_states.size(0), dim=0)
        client_hidden_states = hidden_states_list[i]
        
        # 清空 buffer
        activation_buffer = []
        labels_buffer = []
```

#### 4.1.6 优化器步骤统一函数

```python
# 文件路径: SplitLoRA/examples/src/gpt2_ft_sfl.py (行 296-311)

def optimizer_step(_lm_loss, optimizer_server, model_server, optimizer_client, ...):
    """
    统一的优化器步骤函数
    
    说明: 根据 train_mode 决定是否执行客户端反向传播
    """
    _lm_loss.backward()
    optimizer_server.step()
    optimizer_server.zero_grad()
    
    # SplitLoRA 模式: 执行客户端反向传播
    # SplitFrozen 模式: 跳过客户端反向传播
    if args.train_mode == "splitlora" and optimizer_client is not None:
        hidden_states.backward(dfx_client)
        optimizer_client.step()
        optimizer_client.zero_grad()
    # SplitFrozen 模式不执行客户端反向传播
```

### 4.2 `examples/src/splitmodel.py` (模型定义)

#### 4.2.1 GPT2Model_Client 异构层数支持

```python
# 文件路径: SplitLoRA/examples/src/splitmodel.py (行 221-234)

class GPT2Model_Client(nn.Module):
    def __init__(self, config, num_layers: int = 3):
        """
        初始化 GPT2 客户端模型，支持指定层数
        
        Args:
            config: GPT2 配置对象
            num_layers: 客户端包含的 Transformer 层数 (默认: 3)
        
        示例:
            num_layers=3: 强设备
            num_layers=2: 中等设备  
            num_layers=1: 弱设备
        """
        super(GPT2Model_Client, self).__init__()
        self.num_layers = num_layers  # 存储层数信息
        
        # 嵌入层
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        
        # 可变数量的 Transformer 块
        block = Block(config.n_ctx, config, scale=True)
        self.h = nn.ModuleList([copy.deepcopy(block) for _ in range(num_layers)])
```

#### 4.2.2 GPT2Model_Server Additional Forward

```python
# 文件路径: SplitLoRA/examples/src/splitmodel.py (行 291-359)

class GPT2Model_Server(nn.Module):
    def __init__(self, config, cut_layer: int = 3):
        """服务器模型，支持 Additional Forward"""
        self.cut_layer = cut_layer  # 存储切割层
        
        # 服务器包含所有层 (用于 Additional Forward + 剩余层)
        self.h = nn.ModuleList([copy.deepcopy(block) for _ in range(config.n_layer)])
    
    def forward(self, hidden_states, presents, input_shape, 
                client_layer_count: int = None, ...):
        """
        前向传播，支持 Additional Forward
        
        核心逻辑:
        1. 如果 client_layer_count < cut_layer，执行 Additional Forward
        2. 从 client_layer_count 前向到 cut_layer
        3. 继续执行剩余层的 LoRA 训练
        """
        start_layer = 0
        
        # Additional Forward: 补偿客户端缺失的层
        if client_layer_count is not None and client_layer_count < self.cut_layer:
            start_layer = client_layer_count
            for i in range(client_layer_count, self.cut_layer):
                hidden_states, present = self.h[i](hidden_states, ...)
                presents.append(present)
        
        # 继续服务器端剩余层 (带 LoRA)
        for i in range(start_layer, len(self.h)):
            hidden_states, present = self.h[i](hidden_states, ...)
            presents.append(present)
        
        return hidden_states, presents
```

#### 4.2.3 GPT2LMModel_Client 异构包装

```python
# 文件路径: SplitLoRA/examples/src/splitmodel.py (行 414-425)

class GPT2LMModel_Client(nn.Module):
    def __init__(self, config, num_layers: int = 3):
        """
        客户端语言模型，支持异构层数
        """
        super(GPT2LMModel_Client, self).__init__()
        self.transformer_Client = GPT2Model_Client(config, num_layers=num_layers)
        self.num_layers = num_layers  # 存储元数据，用于传输
```

---

## 五、当前代码架构

### 5.1 整体架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                         ElasticSplit 训练流程                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. 初始化阶段                                                        │
│     ├── 加载 GPT2 预训练权重                                           │
│     ├── 创建 Server 模型 (含 LoRA, cut_layer=3)                       │
│     ├── 创建 N 个 Client 模型 (层数异构: 3,2,1)                        │
│     ├── SplitFrozen 模式: freeze_client_model()                      │
│     └── 创建优化器 (Server: 有, Client: 无)                            │
│                                                                      │
│  2. 训练循环 (per epoch)                                              │
│     ┌──────────────────────────────────────────────────────────┐       │
│     │ for each batch:                                         │       │
│     │   for each client i:                                     │       │
│     │     ├── Client Forward (frozen, no grad)                │       │
│     │     ├── Get hidden_states + layer_count                 │       │
│     │     ├── [Activation Shuffle] (可选)                      │       │
│     │     ├── Server Forward + Additional Forward              │       │
│     │     ├── Compute Loss                                     │       │
│     │     ├── Server Backward + LoRA Update                   │       │
│     │     └── (Skip Client Backward in SplitFrozen)          │       │
│     └──────────────────────────────────────────────────────────┘       │
│                                                                      │
│  3. 日志与保存                                                        │
│     ├── 实时日志: epoch, step, lr, loss, client_layers                │
│     ├── 训练日志文件: trained_models/xxx/train_log_*.txt             │
│     └── Checkpoint: Server 权重 + LoRA                               │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.2 模块依赖关系

```
gpt2_ft_sfl.py (主入口)
    │
    ├── splitmodel.py (模型定义)
    │   ├── GPT2Model_Client (异构层数)
    │   ├── GPT2Model_Server (Additional Forward)
    │   ├── GPT2LMModel_Client
    │   └── GPT2LMModel_Server
    │
    ├── data_utils.py (数据处理)
    │   └── FT_Dataset
    │
    ├── optimizer.py (优化器)
    │   ├── create_optimizer_scheduler()
    │   └── create_adam_optimizer_from_args()
    │
    ├── gpu.py (分布式)
    │   ├── distributed_opt()
    │   ├── distributed_sync()
    │   └── cleanup()
    │
    └── loralib (LoRA 库)
        ├── mark_only_lora_as_trainable()
        └── MergedLinear
```

### 5.3 关键参数说明

| 参数 | 类型 | 默认值 | 说明 |
|-----|------|-------|------|
| `--train_mode` | str | "splitlora" | 训练模式: splitlora 或 splitfrozen |
| `--num_clients` | int | 3 | 客户端数量 |
| `--cut_layer` | int | 3 | 服务器切割层索引 |
| `--client_layers` | str | "3,3,3" | 各客户端层数列表 |
| `--enable_activation_shuffle` | flag | False | 启用 Activation Shuffling |
| `--enable_pipeline` | flag | False | 启用三阶段流水线 |

---

## 六、迁移复用指南

### 6.1 快速运行命令

#### 6.1.1 SplitFrozen 模式 (3 客户端异构)

```powershell
python SplitLoRA/examples/src/gpt2_ft_sfl.py `
    --train_data0 SplitLoRA/examples/data/e2e/train0.jsonl `
    --train_data1 SplitLoRA/examples/data/e2e/train1.jsonl `
    --train_data2 SplitLoRA/examples/data/e2e/train2.jsonl `
    --valid_data SplitLoRA/examples/data/e2e/valid.jsonl `
    --train_batch_size 4 `
    --valid_batch_size 4 `
    --seq_len 512 `
    --model_card gpt2.md `
    --init_checkpoint SplitLoRA/examples/pretrained_checkpoints/gpt2-medium-pytorch_model.bin `
    --platform single `
    --clip 0.0 `
    --lr 0.0002 `
    --weight_decay 0.01 `
    --correct_bias `
    --adam_beta2 0.999 `
    --scheduler linear `
    --warmup_step 500 `
    --max_epoch 5 `
    --save_interval 400000 `
    --lora_dim 4 `
    --lora_alpha 32 `
    --lora_dropout 0.1 `
    --label_smooth 0.1 `
    --work_dir ./trained_models/GPT2_M/e2e `
    --random_seed 40 `
    --train_mode splitfrozen `
    --num_clients 3 `
    --cut_layer 3 `
    --client_layers "3,2,1" `
    --enable_activation_shuffle
```

#### 6.1.2 SplitLoRA 模式 (原始)

```powershell
python SplitLoRA/examples/src/gpt2_ft_sfl.py `
    --train_data0 SplitLoRA/examples/data/e2e/train0.jsonl `
    --train_data1 SplitLO RA/examples/data/e2e/train1.jsonl `
    --train_data2 SplitLoRA/examples/data/e2e/train2.jsonl `
    --valid_data SplitLoRA/examples/data/e2e/valid.jsonl `
    --train_batch_size 4 `
    --valid_batch_size 4 `
    --seq_len 512 `
    --model_card gpt2.md `
    --init_checkpoint SplitLoRA/examples/pretrained_checkpoints/gpt2-medium-pytorch_model.bin `
    --platform single `
    --lr 0.0002 `
    --max_epoch 5 `
    --lora_dim 4 `
    --lora_alpha 32 `
    --lora_dropout 0.1 `
    --work_dir ./trained_models/GPT2_M/e2e `
    --train_mode splitlora
```

### 6.2 二次开发入口

#### 6.2.1 添加新的客户端层数配置

修改 `client_layers` 参数即可:

```powershell
--client_layers "4,3,2,1"  # 4个客户端，层数分别为 4,3,2,1
```

#### 6.2.2 自定义 Additional Forward 逻辑

在 `splitmodel.py` 的 `GPT2Model_Server.forward()` 中修改:

```python
# 文件: SplitLoRA/examples/src/splitmodel.py

def forward(self, ..., client_layer_count: int = None):
    # 在此添加自定义逻辑
    if client_layer_count is not None and client_layer_count < self.cut_layer:
        # 自定义 Additional Forward 行为
        ...
```

#### 6.2.3 添加新的 Activation Shuffle 策略

在 `gpt2_ft_sfl.py` 中修改 Activation Shuffling 部分:

```python
# 文件: SplitLoRA/examples/src/gpt2_ft_sfl.py

# 现有实现: 随机打乱
perm = torch.randperm(batch_size_total)
all_hidden = all_hidden[perm]

# 可替换为:
# 1. 按标签分层打乱
# 2. 按客户端ID循环移位
# 3. 自定义打乱策略
```

### 6.3 依赖环境

| 依赖 | 版本要求 | 说明 |
|-----|---------|------|
| Python | 3.10+ | 推荐 3.10 或更高 |
| PyTorch | 2.0+ | 需要 CUDA 支持 |
| transformers | 最新版 | GPT2 模型加载 |
| loralib | 本地 | LoRA 实现 |
| tqdm | - | 进度条 (可选) |
| pandas | - | 日志保存 |

---

## 七、关键注意事项

### 7.1 核心设计要点

1. **客户端冻结是单向的**: SplitFrozen 模式下，客户端模型始终冻结，不参与梯度计算

2. **Additional Forward 必要性**: 当客户端层数 < `cut_layer` 时，必须执行 Additional Forward，否则服务器无法正确处理不同层数客户端的输出

3. **Activation Shuffling 时机**: 仅在收集完所有客户端的激活后才执行打乱，确保数据一致性

4. **LoRA 参数位置**: 
   - 客户端: 在 Attention 的 `c_attn` 中 (虽然冻结，但保留结构)
   - 服务器: 在所有 Transformer 层的 Attention 中

### 7.2 常见问题排查

| 问题 | 可能原因 | 解决方案 |
|-----|---------|---------|
| 显存不足 | batch_size 过大 | 减小 `train_batch_size` |
| 训练不收敛 | 学习率过大 | 减小 `lr` |
| 客户端层数不匹配 | `client_layers` 与 `cut_layer` 冲突 | 确保 max(client_layers) >= cut_layer |
| 梯度丢失 | 未设置 `requires_grad_(True)` | 在服务器前向时设置 |
| 日志文件不存在 | 工作目录无写权限 | 检查 `work_dir` 路径 |

### 7.3 与原始 SplitLoRA 的兼容性

- **完全兼容**: 使用 `--train_mode splitlora` 可运行原始 SplitLoRA 逻辑
- **参数兼容**: 原有参数 (如 `lora_dim`, `lora_alpha`) 仍然有效
- **模型兼容**: 预训练权重加载逻辑保持不变

---

## 八、附录

### A. 文件清单

```
SplitLoRA/
├── examples/
│   ├── src/
│   │   ├── gpt2_ft_sfl.py          # 主训练脚本 (核心修改)
│   │   ├── splitmodel.py            # 模型定义 (核心修改)
│   │   ├── data_utils.py            # 数据处理
│   │   ├── optimizer.py              # 优化器
│   │   ├── gpu.py                    # 分布式
│   │   └── ...
│   ├── data/e2e/                     # 示例数据
│   │   ├── train0.jsonl
│   │   ├── train1.jsonl
│   │   ├── train2.jsonl
│   │   └── valid.jsonl
│   └── pretrained_checkpoints/      # 预训练权重
│       └── gpt2-medium-pytorch_model.bin
├── loralib/                          # LoRA 库
└── setup.py
```

### B. 日志格式

```
# 文件: trained_models/GPT2_M/e2e/train_log_*.txt

================================================================================
Training Log - 20260311_193645
================================================================================
Train Mode: splitfrozen
Num Clients: 3
Client Layers: [3, 2, 1]
Cut Layer: 3
Activation Shuffle: True
Learning Rate: 0.0002
Max Epoch: 5
================================================================================
epoch,step,lr,loss,client_layers
1,1_1,4.0e-07,5.6520,3
1,2_2,8.0e-07,6.8612,2
1,3_3,1.2e-06,6.0634,1
...
```

---

> **文档结束**
