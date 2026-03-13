# ElasticSplit 完整方案工程实施计划

> **版本**: v1.0  
> **制定日期**: 2026-03-13  
> **总工期**: 13个工作日  
> **代码基准**: 已实现2,537行，待实现2,230行  
> **编制依据**: 《ElasticSplit技术深度回复报告》+《ElasticSplit Technical Summary》

---

## 一、项目概述

### 1.1 项目背景

ElasticSplit是一个面向**异构设备场景**的联邦学习微调框架，基于SplitLoRA框架融合SplitFrozen核心思想，实现以下核心特性：

| 特性 | SplitLoRA (原始) | ElasticSplit (本方案) |
|------|-----------------|---------------------|
| 客户端模型 | 所有客户端层数相同 | **支持异构层数分配** |
| 客户端训练 | LoRA微调（需要梯度） | **冻结客户端，仅推理** |
| 服务端训练 | 剩余层 + LoRA | **完整层 + LoRA + Additional Forward** |
| Non-IID处理 | 无 | **Activation Shuffling** |
| 并行方式 | 两阶段 | **三阶段流水线并行** |

### 1.2 工作量基准

| 指标 | 数值 | 说明 |
|-----|-----|-----|
| 已实现代码行数 | 2,537行 | SplitLoRA框架 + ElasticSplit基础功能 |
| 待实现代码行数 | 2,230行 | 核心模块 + 实验模块 + 适配示例 |
| 功能模块数 | 16个已实现 + 13个待实现 | 含核心框架模块与ElasticSplit功能 |
| 开发周期估算 | 13个工作日 | 基于已完成工作量反推 |

---

## 二、已实现模块清单

### 2.1 SplitLoRA核心框架模块

| 模块名称 | 文件路径 | 功能描述 | 代码规模 | 完成度 |
|---------|---------|---------|---------|-------|
| LoRA核心库 | `loralib/layers.py` | LoRALayer、Embedding、Linear实现 | ~300行 | 100% |
| LoRA工具函数 | `loralib/utils.py` | LoRA参数标记、合并工具 | ~150行 | 100% |
| GPT-2训练脚本 | `examples/src/gpt2_ft_sfl.py` | 主训练脚本 | ~1000行 | 100% |
| 模型定义 | `examples/src/splitmodel.py` | Client/Server模型 | ~500行 | 100% |
| 数据处理 | `examples/src/data_utils.py` | FT_Dataset实现 | ~200行 | 100% |
| 优化器 | `examples/src/optimizer.py` | 优化器与调度器 | ~150行 | 100% |
| 分布式支持 | `examples/src/gpu.py` | 分布式训练函数 | ~100行 | 100% |

### 2.2 ElasticSplit已完成功能

| 功能点 | 实现位置 | 代码行数 | 完成度 |
|-------|---------|---------|-------|
| 双模训练模式切换 | `gpt2_ft_sfl.py:142-182` | ~40行 | 100% |
| 客户端冻结函数 | `gpt2_ft_sfl.py:313-317` | ~5行 | 100% |
| 三阶段流水线并行类 | `gpt2_ft_sfl.py:323-451` | ~130行 | 100% |
| 动态数据加载器 | `gpt2_ft_sfl.py:890-948` | ~60行 | 100% |
| Activation Shuffling | `gpt2_ft_sfl.py:634-666` | ~35行 | 100% |
| 优化器步骤统一函数 | `gpt2_ft_sfl.py:296-311` | ~20行 | 100% |
| 异构层数Client模型 | `splitmodel.py:221-234` | ~15行 | 100% |
| Server Additional Forward | `splitmodel.py:291-359` | ~70行 | 100% |
| 异构Client包装器 | `splitmodel.py:414-425` | ~12行 | 100% |

---

## 三、待实现模块清单

### 3.1 核心模块（elastic_split/目录）

| 模块名称 | 文件 | 功能描述 | 预估代码行数 | 依赖关系 |
|---------|-----|---------|------------|---------|
| 双模客户端 | `client.py` | ElasticClient: FROZEN/ACTIVE模式切换 | ~250行 | 无 |
| 服务器 | `server.py` | ElasticSplitServer: 异步聚合逻辑 | ~300行 | client.py |
| Staleness处理器 | `staleness.py` | StalenessHandler: 衰减权重计算 | ~150行 | 无 |
| 量化配置 | `quantization.py` | 8bit/4bit量化管理 | ~100行 | 无 |
| 模型适配器 | `model_adapter.py` | ModelAdapter: GPT-2/LLaMA/Qwen统一接口 | ~150行 | 无 |
| 设备分级器 | `device_classifier.py` | DeviceClassifier: GPU/CPU性能检测与分级 | ~120行 | 无 |
| 实验日志 | `logger.py` | ExperimentLogger: JSONL日志+指标分析 | ~200行 | 无 |

### 3.2 实验验证模块（experiments/目录）

| 模块名称 | 文件 | 功能描述 | 预估代码行数 | 依赖关系 |
|---------|-----|---------|------------|---------|
| Lag验证实验 | `experiment_lag.py` | 实验1: 聚合模式决策（sync/async） | ~150行 | server.py, logger.py |
| Staleness容忍度实验 | `experiment_staleness.py` | 实验2: 最优max_staleness值 | ~180行 | server.py, logger.py |
| 公正性验证实验 | `experiment_fairness.py` | 实验3: 梯度范数比+公正性判定 | ~150行 | server.py, logger.py |
| 实验工具函数 | `utils.py` | 公共实验工具 | ~80行 | 无 |

### 3.3 模型适配示例

| 示例 | 文件 | 功能描述 | 预估代码行数 | 依赖关系 |
|-----|-----|---------|------------|---------|
| LLaMA适配 | `examples/llama_example/finetune_llama.py` | LLaMA模型微调示例 | ~200行 | model_adapter.py |
| Qwen适配 | `examples/qwen_example/finetune_qwen.py` | Qwen模型微调示例 | ~200行 | model_adapter.py |

---

## 四、任务拆解与依赖关系

### 4.1 原子化任务清单

#### Phase 1: 基础框架搭建（Day 1-2）

| 任务ID | 任务名称 | 描述 | 预估工时 | 前置依赖 | 风险等级 |
|-------|---------|-----|---------|---------|---------|
| T1.1 | 开发环境搭建 | 配置SplitLoRA开发环境，Fork仓库创建elastic_split分支 | 0.5天 | 无 | 低 |
| T1.2 | 量化配置模块 | 实现`quantization.py`: 8bit/4bit量化配置 | 0.5天 | T1.1 | 中 |
| T1.3 | 设备分级器 | 实现`device_classifier.py`: GPU/CPU性能检测与分级 | 0.5天 | T1.1 | 低 |
| T1.4 | Staleness处理器 | 实现`staleness.py`: 衰减函数+自适应权重 | 0.5天 | T1.1 | 中 |
| T1.5 | 实验日志模块 | 实现`logger.py`: JSONL日志+指标分析 | 0.5天 | T1.1 | 低 |
| T1.6 | 模型适配器 | 实现`model_adapter.py`: GPT-2/LLaMA/Qwen统一接口 | 0.5天 | T1.1 | 中 |

#### Phase 2: 核心模块实现（Day 3-5）

| 任务ID | 任务名称 | 描述 | 预估工时 | 前置依赖 | 风险等级 |
|-------|---------|-----|---------|---------|---------|
| T2.1 | 双模客户端 | 实现`client.py`: ElasticClient FROZEN/ACTIVE模式 | 1天 | T1.2, T1.3 | 高 |
| T2.2 | 服务器实现 | 实现`server.py`: ElasticSplitServer聚合逻辑 | 1天 | T1.2, T1.4, T1.5 | 高 |
| T2.3 | 集成测试 | 单机多进程模拟，验证端到端通路 | 0.5天 | T2.1, T2.2 | 中 |
| T2.4 | 内存优化 | 服务器端批量处理+动态batch size | 0.5天 | T2.2 | 中 |

#### Phase 3: 实验验证模块（Day 6-8）

| 任务ID | 任务名称 | 描述 | 预估工时 | 前置依赖 | 风险等级 |
|-------|---------|-----|---------|---------|---------|
| T3.1 | Lag验证实验 | `experiment_lag.py`: 聚合模式决策 | 0.5天 | T2.3 | 低 |
| T3.2 | Staleness容忍度实验 | `experiment_staleness.py`: 最优τ_max | 0.5天 | T2.3 | 中 |
| T3.3 | 公正性验证实验 | `experiment_fairness.py`: 梯度范数比 | 0.5天 | T2.3 | 低 |
| T3.4 | 实验工具函数 | `utils.py`: 公共实验工具 | 0.5天 | T3.1-T3.3 | 低 |
| T3.5 | 实验执行与调优 | 运行3组实验，收集数据，参数调优 | 1.5天 | T3.1-T3.4 | 高 |

#### Phase 4: 模型适配与文档（Day 9-11）

| 任务ID | 任务名称 | 描述 | 预估工时 | 前置依赖 | 风险等级 |
|-------|---------|-----|---------|---------|---------|
| T4.1 | LLaMA适配示例 | `finetune_llama.py`: LLaMA模型微调 | 0.5天 | T1.6 | 中 |
| T4.2 | Qwen适配示例 | `finetune_qwen.py`: Qwen模型微调 | 0.5天 | T1.6 | 中 |
| T4.3 | 跨模型测试 | 验证LLaMA/Qwen与GPT-2行为一致性 | 0.5天 | T4.1, T4.2 | 中 |
| T4.4 | 技术文档 | API文档、使用指南、架构说明 | 1天 | T4.3 | 低 |

#### Phase 5: 集成测试与优化（Day 12-13）

| 任务ID | 任务名称 | 描述 | 预估工时 | 前置依赖 | 风险等级 |
|-------|---------|-----|---------|---------|---------|
| T5.1 | 端到端测试 | 完整流程测试（5客户端异构场景） | 0.5天 | T3.5, T4.3 | 高 |
| T5.2 | 性能压测 | 内存压力测试、并发性能测试 | 0.5天 | T5.1 | 高 |
| T5.3 | Bug修复 | 问题修复与回归测试 | 0.5天 | T5.2 | 中 |
| T5.4 | 代码评审 | 团队评审，规范检查 | 0.5天 | T5.3 | 低 |
| T5.5 | 最终交付 | 打包、发布、归档 | 0.5天 | T5.4 | 低 |

### 4.2 任务依赖关系图

```
Phase 1 (Day 1-2)
├── T1.1 环境搭建
│   ├──→ T1.2 量化配置 ──┐
│   ├──→ T1.3 设备分级 ──┼──→ Phase 2
│   ├──→ T1.4 Staleness ─┤
│   ├──→ T1.5 日志模块 ──┤
│   └──→ T1.6 模型适配 ──┘

Phase 2 (Day 3-5)
├── T2.1 客户端 ──┐
├── T2.2 服务器 ──┼──→ T2.3 集成测试 ──→ T2.4 内存优化

Phase 3 (Day 6-8)
├── T3.1 Lag实验 ──┐
├── T3.2 Staleness ─┼──→ T3.5 实验执行
├── T3.3 公正性 ────┤
└── T3.4 工具函数 ──┘

Phase 4 (Day 9-11)
├── T4.1 LLaMA ──┐
├── T4.2 Qwen ───┼──→ T4.3 跨模型测试 ──→ T4.4 文档

Phase 5 (Day 12-13)
├── T5.1 端到端 ──┐
├── T5.2 压测 ────┼──→ T5.3 Bug修复 ──→ T5.4 评审 ──→ T5.5 交付
```

---

## 五、风险点与应对预案

### 5.1 技术风险

| 风险ID | 风险描述 | 影响程度 | 发生概率 | 应对预案 |
|-------|---------|---------|---------|---------|
| R1 | BitsAndBytes量化与LoRA兼容性 | 高 | 中 | 备选方案：使用`peft`库内置量化；降级到FP16+梯度检查点 |
| R2 | 异步聚合收敛不稳定 | 高 | 中 | 备选方案：增大buffer_size；切换为FedBuffer模式；降低学习率 |
| R3 | LLaMA/Qwen模型分割点差异 | 中 | 高 | 预案：扩展ModelAdapter配置；增加自动分割点检测 |
| R4 | Frozen设备激活值内存爆炸 | 高 | 中 | 预案：动态batch size上限；激活值分页存储；梯度检查点 |
| R5 | Staleness阈值难以确定 | 中 | 中 | 预案：预设多组阈值实验；实现自适应阈值调整 |

### 5.2 跨模块协调风险

| 风险ID | 风险描述 | 协调方案 |
|-------|---------|---------|
| R6 | client.py与server.py接口不匹配 | 定义清晰的Update协议；单元测试先行 |
| R7 | 实验模块与核心模块版本不一致 | 使用版本标签；CI/CD自动集成测试 |
| R8 | 模型适配器与训练脚本冲突 | 保留原始接口；新增适配层而非修改 |

### 5.3 资源风险

| 风险ID | 风险描述 | 应对预案 |
|-------|---------|---------|
| R9 | GPU显存不足（<16GB） | 降低batch_size；启用4bit量化；使用CPU offloading |
| R10 | 多机测试环境不可用 | 单机多进程模拟；使用Docker容器模拟网络延迟 |

---

## 六、质量管控

### 6.1 各模块验收标准

| 模块 | 验收标准 | 测试方法 |
|-----|---------|---------|
| `quantization.py` | 8bit/4bit量化后模型可正常前向/反向传播，精度损失<2% | 单元测试：对比FP16与量化模型输出 |
| `device_classifier.py` | 正确分级GPU/CPU设备，分级结果符合预期 | 单元测试：模拟不同配置设备 |
| `staleness.py` | 衰减函数输出符合数学定义，权重和为1 | 单元测试：验证各衰减函数 |
| `client.py` | FROZEN模式仅前向传播，ACTIVE模式正常训练 | 集成测试：验证梯度计算 |
| `server.py` | 正确聚合Frozen/Active更新，版本递增正常 | 集成测试：多客户端模拟 |
| `experiment_*.py` | 实验可完整运行，输出指标符合预期格式 | 端到端测试：执行完整实验 |

### 6.2 代码评审流程

```
开发完成 ──→ 自测通过 ──→ 提交PR ──→ 自动化测试 ──→ 人工评审 ──→ 合并
                ↑                              ↓
                └────────── 修复问题 ←─────────┘
```

**评审检查清单**:
- [ ] 代码符合PEP8规范
- [ ] 关键函数有docstring
- [ ] 新增模块有单元测试
- [ ] 与现有代码无重复逻辑
- [ ] 无硬编码参数
- [ ] 异常处理完善

### 6.3 Bug修复闭环机制

| 阶段 | 动作 | 负责人 | 时限 |
|-----|-----|-------|-----|
| 发现 | 记录Bug到Issue Tracker | 发现者 | 即时 |
| 确认 | 复现Bug，标注优先级 | 模块负责人 | 4小时内 |
| 修复 | 开发修复代码 | 模块负责人 | 按优先级 |
| 验证 | 回归测试+代码评审 | QA/团队 | 修复后24小时内 |
| 关闭 | 合并修复，关闭Issue | 维护者 | 验证通过后 |

---

## 七、与已实现代码的兼容方案

### 7.1 接口适配

| 已有接口 | 适配方案 | 实现位置 |
|---------|---------|---------|
| `gpt2_ft_sfl.py`主入口 | 新增`--train_mode elastic`选项，保留原有逻辑 | `gpt2_ft_sfl.py` |
| `splitmodel.py`模型定义 | 复用GPT2Model_Client/Server，新增ModelAdapter包装 | `model_adapter.py` |
| `loralib` LoRA实现 | 完全复用，无需修改 | 无 |

### 7.2 数据迁移

| 数据类型 | 迁移方案 |
|---------|---------|
| 预训练权重 | 复用现有`pretrained_checkpoints/`目录 |
| 训练数据 | 复用现有`data/e2e/`格式 |
| 日志格式 | 新增JSONL格式，保留原有文本日志兼容 |

### 7.3 版本兼容

| 兼容项 | 策略 |
|-------|-----|
| SplitLoRA模式 | 保留`--train_mode splitlora`完整功能 |
| SplitFrozen模式 | 保留`--train_mode splitfrozen`完整功能 |
| 配置文件 | 新增参数有默认值，旧配置可正常运行 |

---

## 八、时间周期估算依据

### 8.1 基于已完成工作量的反推

```
已完成: 2,537行 / 16工作日 ≈ 158行/工作日
待实现: 2,230行 / 158行 ≈ 14工作日
考虑熟悉度提升系数 0.9 → 13工作日
```

### 8.2 各阶段工时分配

| 阶段 | 天数 | 占比 | 说明 |
|-----|-----|-----|-----|
| Phase 1 | 2天 | 15% | 基础模块，可并行 |
| Phase 2 | 3天 | 23% | 核心模块，有依赖 |
| Phase 3 | 3天 | 23% | 实验模块，依赖核心 |
| Phase 4 | 3天 | 23% | 适配与文档 |
| Phase 5 | 2天 | 16% | 测试与交付 |

---

## 九、交付物清单

| 交付物 | 路径 | 说明 |
|-------|-----|-----|
| elastic_split/核心模块 | `elastic_split/*.py` | 7个核心Python模块 |
| 实验验证模块 | `experiments/*.py` | 4个实验脚本 |
| 模型适配示例 | `examples/llama_example/`, `examples/qwen_example/` | 2个适配示例 |
| 技术文档 | `docs/` | API文档、使用指南 |
| 测试报告 | `tests/report.md` | 单元测试+集成测试报告 |
| 实验报告 | `experiments/results/` | 3组实验完整数据 |

---

## 十、附录：关键边界标注

### 10.1 已实现与待实现边界

| 边界点 | 已实现 | 待实现 |
|-------|-------|-------|
| 训练模式 | SplitLoRA/SplitFrozen切换 | FROZEN/ACTIVE动态分级 |
| 聚合方式 | 同步聚合 | 异步聚合+Staleness处理 |
| 量化支持 | 无 | 8bit/4bit分层量化 |
| 模型支持 | GPT-2 | LLaMA、Qwen多模型适配 |
| 实验日志 | 基础文本日志 | 结构化JSONL日志+指标分析 |
| 设备分级 | 手动配置层数 | 自动检测+动态分级 |

### 10.2 模块依赖关系

```
elastic_split/
├── client.py ─────┐
│   └── 依赖: quantization.py, device_classifier.py
├── server.py ─────┼──→ 被 experiments/* 依赖
│   └── 依赖: staleness.py, quantization.py, logger.py
├── staleness.py ──┤
├── quantization.py┤
├── model_adapter.py
├── device_classifier.py
└── logger.py ─────┘
```

---

*文档版本: v1.0*  
*最后更新: 2026-03-13*
