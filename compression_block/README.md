# FedSA Compression Block

> 联邦微调参数压缩模块 —— 基于 Tensor Train 分解与信息瓶颈理论的通信压缩

## 📋 项目概述

本模块实现了一套针对 **联邦学习 Adapter 微调参数压缩** 的完整方案，核心思想是：

1. **TT Compression (Tensor Train Compression)**: 使用 TT 启发的自编码器压缩 LLM Adapter 参数更新（ΔW）
2. **IB Compression (Information Bottleneck)**: 基于 FrankenSplit 的互信息理论，设计瓶颈压缩模块

> 本模块是从 [FedSA-LoRA](https://github.com/your-repo/FedSA-LoRA) 项目中提取的压缩核心代码，基于论文 **"Selective Aggregation for Low-Rank Adaptation in Federated Learning" (ICLR 2025)**。

---

## 🏗️ 目录结构

```
compression_block/
├── README.md                     # 本文件
├── requirements.txt              # 依赖包
│
├── models/                       # 核心压缩模型
│   ├── __init__.py
│   ├── tt_linear.py              # TT 线性层 & TT 自编码器
│   └── authentic_tt.py           # (可选) TT 实现变体
│
├── misc/                         # 信息瓶颈压缩
│   ├── __init__.py
│   └── ib_grad_codec.py          # IB 梯度编解码器
│
├── data_generator/               # 训练数据生成
│   ├── __init__.py
│   └── generate_delta_w_dataset.py  # ΔW 数据集生成脚本
│
├── configs/                      # 配置文件
│   ├── test_tt.yaml              # TT 压缩实验配置
│   └── test_ib.yaml              # IB 压缩实验配置
│
├── train_compressor_final.py     # TT 自编码器训练脚本
├── test_tt_compression.py        # TT 压缩功能测试
│
└── experiments/                  # 训练输出目录
```

---

## 🔬 核心设计思路

### 1. TT Compression — Tensor Train 分解压缩

**设计背景**：
- 在联邦微调中，每次通信需要传输 Adapter 参数更新 ΔW = θ_local - θ_global
- 典型的 Bottleneck Adapter 层参数可达 65K+ 维度（e.g., 64×1024）
- 直接传输原始梯度通信开销大

**解决方案**：
```
原始 ΔW (65K+ 维)
    ↓
TT 自编码器压缩
    ↓
瓶颈 z (64 维) + Decoder 参数
    ↓
传输给服务器
    ↓
Decoder 解码
    ↓
重建 ΔW'

压缩比：~1000x (67M → 67K 参数)
```

**核心类**：`TTAutoencoderFinal`
- 架构：`Encoder(65536→512→64) → Decoder(64→512→65536)`
- 训练损失：`MSE Loss + Cosine Loss`（保持数值精度 + 方向相似性）

### 2. IB Compression — 信息瓶颈压缩

**设计背景**（来自你的描述）：
- 参考 FrankenSplit 的互信息理论设计损失方程
- 目标：减少传输数据量的同时不影响精度

**核心公式**：
```
L_IB = γ1·L_recon(加权) + γ2·(I(Z;G) - β·KL(q(Z|G)||p(Z))) + γ3·L_reg
     = γ1·L_distortion + γ2·L_task + β·L_kl + γ3·L_reg
```

- **L_distortion**: 重构损失（原始梯度 vs 重建梯度）
- **L_task**: 任务相关性损失（原始梯度与重建梯度的余弦相似度）
- **L_kl**: KL 散度（约束压缩率，q(Z|G) vs 标准高斯先验 p(Z)）
- **L_reg**: 汇聚权重 L1 正则（避免权重坍缩）

**核心类**：`LearnableGradIBCodec`
- 自适应维度设计（根据 Adapter 配置自动调整）
- 可学习汇聚权重（自动学习各层梯度重要性）
- FrankenSplit 模式：只传输潜在变量 z + 解码器参数

---

## 🚀 快速开始

### 依赖安装

```bash
pip install torch>=2.0.0 numpy>=1.21.0 tntorch>=1.5.0 matplotlib>=3.5.0 tqdm>=4.62.0
```

### Step 1: 生成 ΔW 训练数据

```bash
python generate_delta_w_dataset.py \
    --cfg your_config.yaml \
    --output_dir ./delta_w_dataset \
    --num_steps 2000 \
    --data_subset_ratio 0.3
```

### Step 2: 训练 TT 压缩器

```bash
python train_compressor_final.py \
    --data_dir ./delta_w_dataset \
    --target_param "model.layers.0.adapter.down.weight" \
    --epochs 20 \
    --bottleneck_dim 64 \
    --hidden_dim 512 \
    --output_dir ./experiments/tt_final
```

### Step 3: 测试压缩效果

```bash
python test_tt_compression.py
```

---

## 📊 核心类 API

### TTAutoencoderFinal

```python
from compression_block.models.tt_linear import TTAutoencoderFinal

# 初始化
model = TTAutoencoderFinal(
    param_shape=(64, 1024),    # 目标参数形状
    bottleneck_dim=64,          # 瓶颈维度（压缩后）
    tt_ranks=[8, 8, 8],         # TT 秩
    hidden_dim=512              # 隐藏层维度
)

# 前向传播
compressed, reconstructed = model(delta_w)

# 保存/加载
model.save_for_deploy("./tt_autoencoder.pth")
model = TTAutoencoderFinal.load_for_deploy("./tt_autoencoder.pth")
```

### LearnableGradIBCodec

```python
from compression_block.misc.ib_grad_codec import LearnableGradIBCodec

# 初始化（自适应维度）
codec = LearnableGradIBCodec(
    cfg_ib={'method': 'learnable', 'quant_bits': 8, 'lr': 1e-3},
    adapter_config={'adapter_method': 'bottleneck', 'reduction_factor': 32}
)

# FrankenSplit 模式压缩
payload, total_bytes = codec.encode_latent(grads_by_layer)

# 服务端解码
decoded_grads = LearnableGradIBCodec.decode_latent(payload)

# 计算 IB 损失
losses = codec.compute_losses_per_layer(Z_global, z_list, grads_by_layer, ...)
# losses = {'L_ib': ..., 'L_distortion': ..., 'L_task': ..., 'L_kl': ..., 'L_reg': ...}
```

---

## 🔧 配置文件说明

### TT 压缩配置 (test_tt.yaml)

```yaml
train:
  tt_grad:
    use: true                           # 启用 TT 压缩
    encoder_path: "./experiments/.../final_tt_autoencoder.pth"
    online_adapt: false                 # 是否在线微调压缩器
    finetune_lr: 0.00001
    finetune_steps: 10
```

### IB 压缩配置 (test_ib.yaml)

```yaml
train:
  ib_grad:
    use: True                          # 启用 IB 压缩
    train: True                        # 启用 IB 编码器训练
    method: 'learnable'                # 可学习压缩
    beta: 0.001                        # KL 权重（压缩率约束）
    gamma1: 0.8                        # 重构损失权重
    gamma2: 0.15                       # IB 损失权重
    gamma3: 0.01                       # 汇聚正则权重
```

---

## 📈 性能指标

| 指标 | TT 压缩 | IB 压缩 |
|------|---------|---------|
| 压缩比 | ~1000x | 可调 (β 控制) |
| 重构质量 | MSE + Cosine Loss | KL + Distortion + Task |
| 通信开销 | 仅传输 z + Decoder | 仅传输 z + Decoder |
| 自适应维度 | 否 | 是 |

---

## 📚 参考论文

1. **FedSA-LoRA**: Selective Aggregation for Low-Rank Adaptation in Federated Learning (ICLR 2025)
2. **FrankenSplit**: Communication-Efficient Federated Deep Learning via Information Bottleneck Theory

---

## 📝 License

MIT License
