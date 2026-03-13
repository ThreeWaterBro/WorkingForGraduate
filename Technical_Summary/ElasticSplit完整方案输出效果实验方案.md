# ElasticSplit 完整方案输出效果实验方案

> **版本**: v1.0  
> **制定日期**: 2026-03-13  
> **实验周期**: 3个工作日（连续执行）  
> **配套工程**: ElasticSplit完整方案工程实施计划

---

## 一、实验目标

### 1.1 核心验证目标

| 目标ID | 目标描述 | 验证指标 | 预期结果 |
|-------|---------|---------|---------|
| O1 | 验证Frozen设备Lag存在性 | 前向时间差、传输时间差 | Frozen设备前向时间显著低于Active设备 |
| O2 | 确定最优Staleness阈值 | 收敛轮次、最终Loss | 找到收敛速度与精度的最佳平衡点 |
| O3 | 验证Frozen/Active公正性 | 梯度范数比 | Frozen/Active梯度范数比在[0.8, 1.2]区间 |
| O4 | 验证异步聚合有效性 | 端到端训练时间、收敛稳定性 | 异步模式训练时间减少≥20%，精度损失≤2% |

### 1.2 实验与工程目标映射

```
工程目标 ──────────────────────────→ 实验验证
├── 双模客户端(FROZEN/ACTIVE) ─────→ 实验1: Lag验证
├── Staleness机制 ─────────────────→ 实验2: Staleness容忍度
├── 公正性设计 ────────────────────→ 实验3: 公正性验证
└── 异步聚合 ──────────────────────→ 实验1+2+3综合验证
```

---

## 二、实验环境

### 2.1 硬件环境

| 组件 | 规格要求 | 数量 | 用途 |
|-----|---------|-----|-----|
| 服务器 | NVIDIA RTX 4090 (24GB) | 1台 | 全局LoRA聚合、Frozen批量处理 |
| Active客户端 | NVIDIA RTX 3080 (10GB) | 2台 | ACTIVE模式本地LoRA训练 |
| Frozen客户端 | NVIDIA GTX 1650 (4GB) | 2台 | FROZEN模式前向传播 |
| 弱Frozen设备 | Jetson Nano (4GB) | 1台 | 模拟边缘设备 |
| 网络 | 千兆以太网 | - | 设备间通信 |

**替代方案**（单机模拟）:
- 1× RTX 4090 (24GB) 服务器
- 使用CUDA_VISIBLE_DEVICES限制+进程隔离模拟多设备

### 2.2 软件环境

| 组件 | 版本 | 安装命令 |
|-----|-----|---------|
| Python | 3.10+ | `conda create -n elasticsplit python=3.10` |
| PyTorch | 2.0+ | `pip install torch==2.0.1+cu118` |
| Transformers | 最新 | `pip install transformers` |
| PEFT | 最新 | `pip install peft` |
| BitsAndBytes | 最新 | `pip install bitsandbytes` |
| ElasticSplit | 本地 | `pip install -e .` |

**环境配置文件** (`environment.yml`):
```yaml
name: elasticsplit
channels:
  - pytorch
  - nvidia
dependencies:
  - python=3.10
  - pytorch=2.0.1
  - cudatoolkit=11.8
  - pip
  - pip:
    - transformers>=4.35.0
    - peft>=0.6.0
    - bitsandbytes>=0.41.0
    - numpy>=1.24.0
    - pandas>=2.0.0
    - matplotlib>=3.7.0
    - tqdm>=4.65.0
    - scipy>=1.10.0
```

### 2.3 数据环境

| 数据集 | 来源 | 用途 | 数据量 |
|-------|-----|-----|-------|
| E2E NLG | `examples/data/e2e/` | 端到端训练验证 | train: 42K, valid: 4.6K |
| 合成Non-IID数据 | 脚本生成 | 公正性验证 | 按客户端切分 |

**数据准备命令**:
```bash
# 准备E2E数据集
python scripts/prepare_e2e_data.py --output_dir examples/data/e2e/

# 生成Non-IID切分
python scripts/split_non_iid.py --input examples/data/e2e/train.jsonl \
    --num_clients 5 --output_dir examples/data/e2e/
```

---

## 三、实验对照组设计

### 3.1 实验1: Lag验证对照组

| 组别 | 配置 | 变量控制 |
|-----|-----|---------|
| **基准组** | 同步聚合，所有设备等待最慢者 | 固定batch_size=4, seq_len=512 |
| **实验组A** | 异步聚合，max_staleness=2 | 同上 |
| **实验组B** | 异步聚合，max_staleness=5 | 同上 |

### 3.2 实验2: Staleness容忍度对照组

| 组别 | max_staleness | 衰减函数 | 实验目的 |
|-----|--------------|---------|---------|
| **基准组** | 0 (同步) | - | 无延迟基准 |
| **实验组1** | 1 | exponential | 低延迟容忍 |
| **实验组2** | 2 | exponential | 中等延迟容忍 |
| **实验组3** | 3 | exponential | 较高延迟容忍 |
| **实验组4** | 5 | exponential | 高延迟容忍 |
| **实验组5** | 2 | polynomial | 对比衰减函数 |
| **实验组6** | 2 | hinge | 对比衰减函数 |

### 3.3 实验3: 公正性验证对照组

| 组别 | Frozen设备数 | Active设备数 | 层数分配 | 实验目的 |
|-----|-------------|-------------|---------|---------|
| **基准组** | 3 | 2 | [1,2,3] vs [3,3] | 标准异构配置 |
| **实验组A** | 4 | 1 | [1,1,2,3] vs [3] | Frozen主导 |
| **实验组B** | 1 | 4 | [3] vs [2,3,3,3] | Active主导 |
| **实验组C** | 3 | 2 | [1,1,1] vs [3,3] | 极端Frozen |

---

## 四、实验流程

### 4.1 阶段1: 环境搭建与初始化

#### 步骤1.1: 环境安装
```bash
# 克隆仓库
git clone https://github.com/SplitLoRA/ElasticSplit.git
cd ElasticSplit

# 创建环境
conda env create -f environment.yml
conda activate elasticsplit

# 安装ElasticSplit
pip install -e .

# 验证安装
python -c "from elastic_split import ElasticClient, ElasticSplitServer; print('OK')"
```

#### 步骤1.2: 数据准备
```bash
# 准备E2E数据
python scripts/prepare_e2e_data.py

# 生成Non-IID切分（5客户端）
python scripts/split_non_iid.py --num_clients 5

# 验证数据
ls -la examples/data/e2e/
# 应输出: train0.jsonl, train1.jsonl, ..., train4.jsonl, valid.jsonl
```

#### 步骤1.3: 集群配置
```yaml
# 配置文件: configs/experiment_cluster.yaml
# 根据实际硬件修改设备IP和端口

server:
  host: "192.168.1.100"
  port: 8080
  device: "cuda:0"

clients:
  - id: 0
    type: "FROZEN"
    host: "192.168.1.101"
    device: "cuda:0"
    layers: 1
  - id: 1
    type: "FROZEN"
    host: "192.168.1.102"
    device: "cuda:0"
    layers: 2
  - id: 2
    type: "ACTIVE"
    host: "192.168.1.103"
    device: "cuda:0"
    layers: 3
  - id: 3
    type: "ACTIVE"
    host: "192.168.1.104"
    device: "cuda:0"
    layers: 3
  - id: 4
    type: "FROZEN"
    host: "192.168.1.105"
    device: "cuda:0"
    layers: 3

model:
  name: "gpt2-medium"
  cut_layer: 3
  lora_rank: 8
  lora_alpha: 32

training:
  batch_size: 4
  seq_len: 512
  max_epoch: 5
  lr: 0.0002
```

### 4.2 阶段2: 基准组测试

#### 实验1基准组: 同步聚合Lag测量
```bash
# 配置文件: configs/exp1_baseline.yaml
python experiments/experiment_lag.py \
    --config configs/exp1_baseline.yaml \
    --mode sync \
    --output results/exp1_baseline.jsonl

# 预期输出指标:
# - forward_time_ms (各设备)
# - transmission_time_ms
# - aggregation_time_ms
# - total_round_time_ms
```

#### 实验2基准组: 同步训练收敛
```bash
python experiments/experiment_staleness.py \
    --config configs/exp2_baseline.yaml \
    --max_staleness 0 \
    --output results/exp2_baseline.jsonl

# 预期输出指标:
# - convergence_round
# - final_loss
# - loss_curve
```

#### 实验3基准组: 标准异构配置
```bash
python experiments/experiment_fairness.py \
    --config configs/exp3_baseline.yaml \
    --frozen_clients 3 \
    --active_clients 2 \
    --output results/exp3_baseline.jsonl

# 预期输出指标:
# - grad_norm_frozen_avg
# - grad_norm_active_avg
# - grad_norm_ratio
```

### 4.3 阶段3: 实验组部署与测试

#### 实验1实验组: 异步聚合Lag测量
```bash
# 实验组A: max_staleness=2
python experiments/experiment_lag.py \
    --config configs/exp1_async_tau2.yaml \
    --mode async \
    --max_staleness 2 \
    --output results/exp1_async_tau2.jsonl

# 实验组B: max_staleness=5
python experiments/experiment_lag.py \
    --config configs/exp1_async_tau5.yaml \
    --mode async \
    --max_staleness 5 \
    --output results/exp1_async_tau5.jsonl
```

#### 实验2实验组: 不同Staleness阈值
```bash
# 批量执行所有实验组
for tau in 1 2 3 5; do
    python experiments/experiment_staleness.py \
        --config configs/exp2_tau${tau}.yaml \
        --max_staleness $tau \
        --output results/exp2_tau${tau}.jsonl
done

# 衰减函数对比
for func in exponential polynomial hinge; do
    python experiments/experiment_staleness.py \
        --config configs/exp2_func_${func}.yaml \
        --max_staleness 2 \
        --decay_func $func \
        --output results/exp2_func_${func}.jsonl
done
```

#### 实验3实验组: 不同设备配比
```bash
# 实验组A: Frozen主导
python experiments/experiment_fairness.py \
    --frozen_clients 4 --active_clients 1 \
    --output results/exp3_frozen_dom.jsonl

# 实验组B: Active主导
python experiments/experiment_fairness.py \
    --frozen_clients 1 --active_clients 4 \
    --output results/exp3_active_dom.jsonl

# 实验组C: 极端Frozen
python experiments/experiment_fairness.py \
    --frozen_clients 3 --active_clients 2 \
    --frozen_layers "1,1,1" --active_layers "3,3" \
    --output results/exp3_extreme_frozen.jsonl
```

### 4.4 阶段4: 数据清洗与对比分析

#### 步骤4.1: 数据合并
```bash
python scripts/merge_results.py \
    --input results/exp*.jsonl \
    --output results/merged_results.csv
```

#### 步骤4.2: 异常值剔除
```python
# scripts/clean_data.py
import pandas as pd
import numpy as np

def remove_outliers(df, column, threshold=3):
    """使用Z-score剔除异常值"""
    z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
    return df[z_scores < threshold]

# 应用清洗
df = pd.read_csv('results/merged_results.csv')
df_clean = remove_outliers(df, 'forward_time_ms')
df_clean = remove_outliers(df_clean, 'loss')
df_clean.to_csv('results/cleaned_results.csv', index=False)
```

#### 步骤4.3: 统计显著性检验
```python
# scripts/statistical_test.py
from scipy import stats

def paired_t_test(baseline, experiment):
    """配对t检验"""
    t_stat, p_value = stats.ttest_rel(baseline, experiment)
    return t_stat, p_value

def cohens_d(baseline, experiment):
    """计算效应量Cohen's d"""
    mean_diff = np.mean(experiment) - np.mean(baseline)
    pooled_std = np.sqrt((np.std(baseline)**2 + np.std(experiment)**2) / 2)
    return mean_diff / pooled_std

# 示例: 检验异步vs同步的收敛轮次差异
baseline_convergence = load_metric('exp2_baseline.jsonl', 'convergence_round')
async_convergence = load_metric('exp2_tau2.jsonl', 'convergence_round')
t_stat, p_value = paired_t_test(baseline_convergence, async_convergence)
effect_size = cohens_d(baseline_convergence, async_convergence)

print(f"t-statistic: {t_stat:.4f}")
print(f"p-value: {p_value:.4f}")
print(f"Cohen's d: {effect_size:.4f}")
```

### 4.5 阶段5: 结论输出

#### 报告模板
```markdown
# ElasticSplit 实验报告

## 实验1: Lag验证
- **结论**: [验证/未验证] Frozen设备Lag存在性
- **关键数据**: 
  - Frozen平均前向时间: X ms
  - Active平均前向时间: Y ms
  - 异步模式训练时间减少: Z%
- **聚合模式建议**: sync/async

## 实验2: Staleness容忍度
- **结论**: [验证/未验证] 最优Staleness阈值
- **关键数据**:
  - 最优max_staleness: X
  - 收敛速度损失: Y%
  - 最终精度损失: Z%
- **推荐配置**: max_staleness=X, decay_func=Y

## 实验3: 公正性验证
- **结论**: [验证/未验证] Frozen/Active公正性
- **关键数据**:
  - 平均梯度范数比: X
  - 公正性判定: [满足/不满足]
- **异常现象**: [如有]

## 优化建议
1. ...
2. ...
```

---

## 五、可复现性保证

### 5.1 操作命令清单

| 步骤 | 命令 | 预期输出 |
|-----|-----|---------|
| 环境安装 | `conda env create -f environment.yml` | 环境创建成功 |
| 数据准备 | `python scripts/prepare_e2e_data.py` | 数据文件生成 |
| 实验1 | `python experiments/experiment_lag.py --config ...` | JSONL日志 |
| 实验2 | `python experiments/experiment_staleness.py --config ...` | JSONL日志 |
| 实验3 | `python experiments/experiment_fairness.py --config ...` | JSONL日志 |
| 数据分析 | `python scripts/analyze_results.py` | 分析报告 |

### 5.2 配置文件模板

**完整配置文件库**位于 `configs/` 目录:
- `exp1_baseline.yaml`: 实验1基准组
- `exp1_async_tau2.yaml`: 实验1异步组
- `exp2_baseline.yaml`: 实验2基准组
- `exp2_tau*.yaml`: 实验2各阈值组
- `exp3_baseline.yaml`: 实验3基准组
- `exp3_*.yaml`: 实验3各配置组

### 5.3 测试用例

| 用例ID | 描述 | 验证内容 |
|-------|-----|---------|
| TC1 | 单机5客户端模拟 | 端到端训练通路 |
| TC2 | Frozen设备仅前向传播 | 无梯度计算 |
| TC3 | Active设备LoRA训练 | 梯度正常更新 |
| TC4 | 服务器聚合 | 版本递增，参数更新 |
| TC5 | Staleness衰减 | 权重按预期衰减 |

### 5.4 随机种子固定

```python
# 所有实验脚本中固定随机种子
def set_seed(seed=42):
    import random
    import numpy as np
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)
```

---

## 六、异常预案

### 6.1 实验执行异常

| 异常现象 | 可能原因 | 解决方案 |
|---------|---------|---------|
| OOM错误 | batch_size过大 | 减小batch_size至2或1；启用4bit量化 |
| 连接超时 | 网络不稳定 | 增加超时时间；检查防火墙设置 |
| 收敛失败 | 学习率过大 | 降低lr至1e-5；增加warmup步数 |
| 梯度爆炸 | 量化精度损失 | 切换到FP16；减小lora_rank |

### 6.2 数据异常

| 异常现象 | 可能原因 | 解决方案 |
|---------|---------|---------|
| 指标缺失 | 日志记录失败 | 检查logger配置；增加异常捕获 |
| 数据不一致 | 多机时钟不同步 | 使用NTP同步；记录相对时间 |
| 异常值过多 | 设备性能波动 | 增加重复实验次数；使用中位数 |

### 6.3 环境异常

| 异常现象 | 可能原因 | 解决方案 |
|---------|---------|---------|
| CUDA错误 | 驱动版本不匹配 | 更新CUDA驱动；使用Docker环境 |
| 依赖冲突 | 包版本不兼容 | 使用conda环境；固定版本号 |
| 权限错误 | 文件权限不足 | 修改目录权限；使用sudo |

### 6.4 回滚方案

```bash
# 如果实验失败，快速回滚到基准状态
./scripts/rollback.sh

# 脚本内容:
# 1. 停止所有进程
# 2. 清理临时文件
# 3. 重置日志目录
# 4. 恢复默认配置
```

---

## 七、实验交付物

| 交付物 | 路径 | 说明 |
|-------|-----|-----|
| 原始日志 | `results/raw/*.jsonl` | 各实验组原始数据 |
| 清洗数据 | `results/cleaned/*.csv` | 剔除异常值后的数据 |
| 分析报告 | `results/analysis/report.md` | 完整分析结论 |
| 可视化图表 | `results/analysis/figures/` | 收敛曲线、对比图等 |
| 配置文件 | `configs/` | 所有实验配置 |
| 复现脚本 | `scripts/reproduce.sh` | 一键复现脚本 |

---

## 八、附录：实验指标定义

### 8.1 实验1指标

| 指标名称 | 定义 | 单位 |
|---------|-----|-----|
| forward_time_ms | 客户端前向传播时间 | 毫秒 |
| transmission_time_ms | 激活值传输时间 | 毫秒 |
| aggregation_time_ms | 服务器聚合时间 | 毫秒 |
| total_round_time_ms | 单轮总时间 | 毫秒 |

### 8.2 实验2指标

| 指标名称 | 定义 | 单位 |
|---------|-----|-----|
| convergence_round | 达到目标loss所需的轮次 | 轮 |
| final_loss | 训练结束时的loss值 | - |
| loss_curve | 每轮loss变化曲线 | - |

### 8.3 实验3指标

| 指标名称 | 定义 | 单位 |
|---------|-----|-----|
| grad_norm_frozen_avg | Frozen设备平均梯度范数 | - |
| grad_norm_active_avg | Active设备平均梯度范数 | - |
| grad_norm_ratio | Frozen/Active梯度范数比 | - |

---

*文档版本: v1.0*  
*最后更新: 2026-03-13*
