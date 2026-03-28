#  ------------------------------------------------------------------------------------------
#  ElasticSplit 双模客户端模块
#  功能: ElasticClient支持FROZEN/ACTIVE模式切换，实现异构设备联邦学习
#  ------------------------------------------------------------------------------------------

"""
双模客户端模块（SplitLoRA 协议实现）

ElasticClient支持两种模式，均遵循 Split Learning 设计：
- FROZEN模式: 设备端冻结前 N 层，前向传播输出 hidden_states → Central Server 计算 loss
- ACTIVE模式: 设备端前 N 层 + Client LoRA，前向传播输出 hidden_states → Central Server
  计算 loss 并 backward → 梯度回传更新 Client LoRA

两种模式均只部署部分模型（前 split_point 层），loss 计算统一在 Central Server 完成。
Client LoRA 和 Server LoRA 是独立的两套参数。

功能:
- 静态分级：启动时判定FROZEN/ACTIVE模式
- 量化加载：根据模式选择8bit/4bit量化
- LoRA同步：Active模式训练前同步最新版本
- Split Learning：hidden_states 传递到 Central Server，梯度回传更新 Client LoRA
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple
import time

from .quantization import (
    get_quantization_config,
    quantize_activations,
    dequantize_activations,
    ActivationQuantizer
)
from .device_classifier import DeviceClassifier
from .model_adapter import ModelAdapter
from .logger import ClientUpdateLog


class ElasticClient:
    """
    ElasticSplit双模客户端

    Attributes:
        client_id: 客户端唯一标识
        mode: 设备模式 ('FROZEN' 或 'ACTIVE')
        device: 计算设备
        split_point: 模型分割点（Frozen层数）
    """

    def __init__(
        self,
        client_id: int,
        model_name: str,
        device: Optional[str] = None,
        split_point: int = 3,
        lora_rank: int = 8,
        lora_alpha: int = 128,
        auto_classify: bool = True,
        central_server=None,
        aggregator_server=None,
        learning_rate: float = 2e-4,
    ):
        """
        初始化ElasticClient

        Args:
            client_id: 客户端唯一标识
            model_name: ModelScope 模型 ID，例如 "Qwen/Qwen3-0.6B"
            device: 计算设备，默认为cuda或cpu
            split_point: 模型分割点（Frozen层数）
            lora_rank: LoRA秩（用于异构场景）
            lora_alpha: LoRA alpha参数
            auto_classify: 是否自动分级设备
            central_server: CentralServer实例 (负责Additional Forward)
            aggregator_server: AggregationServer实例 (负责LoRA聚合)
            learning_rate: 学习率

        Example:
            >>> client = ElasticClient(0, 'Qwen/Qwen3-0.6B', split_point=3, lora_rank=8)
            >>> print(client.mode)  # 'FROZEN' or 'ACTIVE'
        """
        self.client_id = client_id
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.split_point = split_point
        self.lora_rank = lora_rank  # 存储LoRA秩，用于异构场景
        self.lora_alpha = lora_alpha
        self.learning_rate = learning_rate
        # True 表示实际使用了 GPT2LMModel_Client/Server (splitmodel.py 路径)
        # False 表示使用了 ClientSubModel (model_loader / PEFT 路径)
        # 用于 _frozen_forward / _active_training 中的 forward 签名路由，
        # 不可用 'gpt2' in model_name 代替——因为 fallback 可能导致模型类型与名称不一致
        self._is_splitmodel = False

        # 服务器引用 (三服务器架构)
        self.central_server = central_server  # Central Server
        self.aggregator_server = aggregator_server  # Aggregation Server

        # 设备分级
        if auto_classify:
            classifier = DeviceClassifier()
            self.mode, self.device_capacity = classifier.classify_device(self.device)
        else:
            # 手动指定模式
            self.mode = 'ACTIVE'
            self.device_capacity = {}

        # 版本追踪
        self.current_version = 0
        self.local_step_count = 0
        self.local_data_size = 0  # 本地数据集大小 (用于加权聚合)

        # 日志记录器
        import logging
        self.logger = logging.getLogger(f"ElasticClient_{client_id}")

        # 性能统计
        self.forward_time_ms = 0.0
        self.transmission_time_ms = 0.0

        # 模型适配器
        self.adapter = ModelAdapter(model_name)

        # 模型和量化器（延迟初始化）
        self.model = None
        self.client_layers = None
        self.quantizer = None

        # Active模式需要optimizer（延迟初始化）
        self.optimizer = None

    def init_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化模型

        Args:
            base_model: 基础模型，如果为None则从model_name加载

        Example:
            >>> client.init_model()
        """
        # 根据模式选择量化配置
        quant_config = get_quantization_config(self.mode)

        if self.mode == 'FROZEN':
            # Frozen模式：加载前split_point层
            self._init_frozen_model(base_model)
            # 初始化8bit量化器
            self.quantizer = ActivationQuantizer(bits=8)
        else:
            # Active模式：加载前split_point层 + Client LoRA
            self._init_active_model(base_model)
            # 初始化4bit量化器
            self.quantizer = ActivationQuantizer(bits=4)
            # Active模式需要本地optimizer来更新LoRA参数
            self._init_optimizer()

    def _init_frozen_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化Frozen模式模型

        复用splitmodel.py中的GPT2LMModel_Client类，支持动态层数

        Args:
            base_model: 基础模型
        """
        if base_model is not None:
            # 从基础模型提取客户端层
            self.client_layers = self.adapter.get_layers(base_model)[:self.split_point]
            # 冻结所有参数
            for param in self.client_layers.parameters():
                param.requires_grad = False
            self.client_layers.eval()
        else:
            # 复用splitmodel.py中的GPT2Model_Client
            self._init_model_from_splitmodel()

    def _init_active_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化Active模式模型（部分层 + Client LoRA）

        遵循 SplitLoRA 论文设计：
        - ACTIVE 客户端只部署前 split_point 层 + Client LoRA
        - 前向传播产生 hidden_states，发送到 Central Server
        - Central Server 完成剩余层 + LM Head → 计算 loss → backward
        - 梯度回传到 Client，更新 Client LoRA

        Args:
            base_model: 基础模型（可选，用于从已有模型提取层）
        """
        if base_model is not None:
            self.model = base_model
        else:
            # 非 GPT-2 模型使用 load_active_client_model
            is_gpt2 = 'gpt2' in self.model_name.lower()
            if is_gpt2:
                # GPT-2 路径：复用 _init_model_from_splitmodel()
                # 该方法的 ACTIVE 分支已正确创建部分层 + LoRA + train()
                self._init_model_from_splitmodel()
            else:
                # 非 GPT-2：加载部分模型（前 split_point 层）+ 可训练 LoRA
                from .model_loader import load_active_client_model

                try:
                    self.model = load_active_client_model(
                        model_name=self.model_name,
                        lora_rank=self.lora_rank,
                        lora_alpha=self.lora_alpha,
                        cut_layer=self.split_point,
                        device=self.device,
                    )
                    self.logger.info(
                        f"Client {self.client_id} (ACTIVE): "
                        f"Loaded partial model ({self.split_point} layers) "
                        f"with LoRA rank={self.lora_rank}"
                    )
                except Exception as e:
                    self.logger.error(
                        f"Failed to load ACTIVE client model: {e}"
                    )
                    raise

    def _init_model_from_splitmodel(self):
        """
        从splitmodel模块或model_loader加载模型

        复用examples/src/splitmodel.py中的GPT2LMModel_Client类
        参考gpt2_ft_sfl.py:540-548的模型初始化逻辑

        对于非GPT-2模型，使用model_loader加载

        Raises:
            ImportError: 如果splitmodel模块不可用
        """
        # 检测是否为非GPT-2模型
        is_gpt2 = 'gpt2' in self.model_name.lower()

        if not is_gpt2:
            # 非 GPT-2 模型使用 model_loader
            # 注意: ACTIVE 非 GPT-2 由 _init_active_model() 直接调用
            # load_active_client_model()，此处仅处理 FROZEN 模式
            try:
                from .model_loader import load_client_model

                client_model = load_client_model(
                    model_name=self.model_name,
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                    cut_layer=self.split_point,
                    device=self.device,
                )

                self.client_layers = client_model

                self.logger.info(
                    f"Client {self.client_id} ({self.mode}): "
                    f"Loaded {self.model_name} via model_loader"
                )
                return

            except Exception as e:
                raise RuntimeError(
                    f"Failed to load {self.model_name} via model_loader: {e}\n"
                    "Hint: Qwen3 requires transformers >= 4.51.0. "
                    "Please run: pip install 'transformers>=4.51.0'"
                ) from e

        # 纯 GPT-2 路径：使用 splitmodel.py
        try:
            import sys
            import os

            # 添加examples/src到路径
            src_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'examples', 'src')
            if src_path not in sys.path:
                sys.path.insert(0, src_path)

            from splitmodel import GPT2LMModel_Client, GPT2Config

            # 创建GPT2配置
            config = GPT2Config(
                vocab_size_or_config_json_file=50257,
                n_positions=1024,
                n_ctx=1024,
                n_embd=768,
                n_layer=12,
                n_head=12,
                lora_attn_dim=self.lora_rank,  # 使用实例的lora_rank
                lora_attn_alpha=self.lora_alpha,
                lora_dropout=0.0
            )

            # splitmodel 路径确认为 GPT-2 架构
            self._is_splitmodel = True
            # 预训练权重只对真正的 GPT-2 模型名称有意义
            gpt2_model_name = self.model_name if is_gpt2 else 'gpt2'

            if self.mode == 'FROZEN':
                self.client_layers = GPT2LMModel_Client(config, num_layers=self.split_point)
                try:
                    from .model_loader import load_gpt2_pretrained_weights
                    load_gpt2_pretrained_weights(self.client_layers, gpt2_model_name)
                except Exception as e:
                    self.logger.warning(f"Could not load GPT-2 pretrained weights: {e}")
                self.client_layers.to(self.device)
                for param in self.client_layers.parameters():
                    param.requires_grad = False
                self.client_layers.eval()
            else:
                self.model = GPT2LMModel_Client(config, num_layers=self.split_point)
                try:
                    from .model_loader import load_gpt2_pretrained_weights
                    load_gpt2_pretrained_weights(self.model, gpt2_model_name)
                except Exception as e:
                    self.logger.warning(f"Could not load GPT-2 pretrained weights: {e}")
                self.model.to(self.device)
                self.model.train()

                try:
                    import loralib as lora
                    lora.mark_only_lora_as_trainable(self.model)
                except ImportError:
                    self.logger.warning("loralib not installed; skipping mark_only_lora_as_trainable")

        except ImportError as e:
            raise ImportError(
                f"Failed to import splitmodel: {e}. "
                f"Please ensure examples/src is in PYTHONPATH. "
                f"Or provide base_model explicitly."
            )

    def _init_optimizer(self):
        """
        初始化Active模式的优化器

        为LoRA参数创建AdamW优化器，仅优化可训练参数
        """
        if self.model is None:
            return

        # 仅优化LoRA参数
        lora_params = []
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                lora_params.append(param)

        if lora_params:
            self.optimizer = torch.optim.AdamW(
                lora_params,
                lr=self.learning_rate,
                weight_decay=0.01,
                betas=(0.9, 0.999),
                eps=1e-8
            )

    def set_central_server(self, central_server):
        """
        绑定Central Server

        Args:
            central_server: CentralServer实例
        """
        self.central_server = central_server

    def set_aggregator_server(self, aggregator_server):
        """
        绑定Aggregation Server

        Args:
            aggregator_server: AggregationServer实例
        """
        self.aggregator_server = aggregator_server

    def set_local_data_size(self, data_size: int):
        """
        设置本地数据集大小（用于加权聚合）

        Args:
            data_size: 本地数据集样本数量
        """
        if data_size <= 0:
            raise ValueError(f"data_size must be positive, got {data_size}")
        self.local_data_size = data_size
        self.logger.info(f"Client {self.client_id}: Set local_data_size = {data_size}")

    @staticmethod
    def get_preset_data_size(dataset_name: str) -> int:
        """
        获取预设数据集的默认大小

        Args:
            dataset_name: 数据集名称（如 'e2e', 'webnlg'）

        Returns:
            预设的数据集大小，如果未知返回0
        """
        # 预设数据集大小（基于标准划分）
        preset_sizes = {
            'e2e': {
                'train': 42061,  # e2e train size
                'valid': 4672,  # e2e valid size
                'test': 4623,   # e2e test size
                'default': 42061
            },
            'webnlg': {
                'train': 18102,  # webnlg train size
                'valid': 2248,   # webnlg valid size
                'test': 2409,   # webnlg test size
                'default': 18102
            }
        }

        # 尝试匹配数据集名称
        dataset_lower = dataset_name.lower()
        for preset_name, sizes in preset_sizes.items():
            if preset_name in dataset_lower:
                return sizes.get('default', 0)

        return 0

    def set_servers(self, central_server=None, aggregator_server=None):
        """
        同时绑定Central Server和Aggregation Server

        Args:
            central_server: CentralServer实例
            aggregator_server: AggregationServer实例
        """
        self.central_server = central_server
        self.aggregator_server = aggregator_server

    def sync_global_lora(self, lora_state_dict: Optional[Dict] = None):
        """
        同步服务器全局LoRA（从Aggregation Server拉取）

        实现流程（参考gpt2_ft_sfl.py:400-430）：
        1. 从Aggregation Server获取全局LoRA状态
        2. 键名适配（处理transformer_Client前缀差异）
        3. 加载到本地模型（仅LoRA参数）
        4. 更新版本号

        支持两种方式:
        - PEFT模型: 使用 model_loader.load_lora_state_dict
        - loralib模型: 手动键名适配

        Args:
            lora_state_dict: 可选的LoRA状态字典，如果为None则从Aggregation Server拉取

        Example:
            >>> client.sync_global_lora()  # 从Aggregation Server拉取最新
        """
        if self.mode != 'ACTIVE':
            return

        # 1. 从Aggregation Server获取全局LoRA状态
        if lora_state_dict is None:
            if self.aggregator_server is not None:
                # 关键：获取属于本客户端的切片（支持异构rank）
                lora_state_dict = self.aggregator_server.get_lora_for_client(self.client_id)
            elif self.central_server is not None:
                # 回退到从Central Server获取
                lora_state_dict = self.central_server.get_lora_state()
            else:
                return

        if not lora_state_dict:
            return

        # 2. 键名匹配（格式无关）
        # 聚合服务器返回格式: layer_{layer_idx}.{module_name}.lora_A
        # 模型实际键名格式取决于模型类型:
        #   - 完整 PEFT: base_model.model.layers.0.self_attn.q_proj.lora_A.weight
        #   - ClientSubModel: layers.0.self_attn.q_proj.lora_A.default.weight
        #   - loralib: transformer.h.0.attn.c_attn.lora_A
        #
        # 策略: 从模型 state_dict 构建 (layer_idx, module, type) -> model_key 的查找表,
        # 然后把聚合服务器的键映射到对应的 model_key
        model_state = self.model.state_dict()

        # 构建查找表: (layer_idx, module_name, lora_type) -> model_key
        model_lora_lookup: Dict[tuple, str] = {}
        for model_key in model_state.keys():
            if 'lora' not in model_key.lower():
                continue
            # 规范化: 去掉 .default. 等 adapter name
            norm_key = self._normalize_lora_key(model_key)
            # 去掉 .weight 后缀
            k = norm_key
            if k.endswith('.weight'):
                k = k[:-len('.weight')]
            # 用 rsplit 找到 lora_A/lora_B
            parts = k.rsplit('.lora_', 1)
            if len(parts) != 2:
                continue
            prefix = parts[0]
            lora_type = 'lora_' + parts[1]  # lora_A 或 lora_B
            # 从 prefix 中提取层号和模块名
            # 匹配 ...N.module_name (找最后一个数字段)
            prefix_parts = prefix.split('.')
            layer_idx = 0
            module_name = ''
            for i, p in enumerate(prefix_parts):
                if p.isdigit():
                    layer_idx = int(p)
                    module_name = '.'.join(prefix_parts[i + 1:])
                    break
            if module_name:
                model_lora_lookup[(layer_idx, module_name, lora_type)] = model_key

        # 匹配聚合服务器的键到模型键
        adapted_state: Dict[str, torch.Tensor] = {}
        unmatched = []

        for agg_key, tensor in lora_state_dict.items():
            if 'lora' not in agg_key.lower():
                continue
            # 解析聚合键: layer_0.self_attn.q_proj.lora_A
            k = agg_key
            if k.endswith('.weight'):
                k = k[:-len('.weight')]
            parts = k.rsplit('.lora_', 1)
            if len(parts) != 2:
                unmatched.append(agg_key)
                continue
            prefix = parts[0]
            lora_type = 'lora_' + parts[1]
            # 提取层号和模块名
            prefix_parts = prefix.split('.')
            layer_idx = 0
            module_name = ''
            for i, p in enumerate(prefix_parts):
                if p.isdigit() or (p.startswith('layer_') and p.replace('layer_', '').isdigit()):
                    layer_idx = int(p.replace('layer_', '')) if p.startswith('layer_') else int(p)
                    module_name = '.'.join(prefix_parts[i + 1:])
                    break

            # 查找匹配的模型键
            lookup_key = (layer_idx, module_name, lora_type)
            if lookup_key in model_lora_lookup:
                model_key = model_lora_lookup[lookup_key]
                # 检查形状兼容
                if model_state[model_key].shape == tensor.shape:
                    adapted_state[model_key] = tensor
                else:
                    self.logger.debug(
                        f"Shape mismatch for {agg_key} -> {model_key}: "
                        f"agg={tensor.shape}, model={model_state[model_key].shape}"
                    )
                    unmatched.append(agg_key)
            else:
                unmatched.append(agg_key)

        if unmatched and len(unmatched) <= 5:
            self.logger.debug(f"Client {self.client_id}: {len(unmatched)} unmatched LoRA keys: {unmatched}")
        elif unmatched:
            self.logger.debug(
                f"Client {self.client_id}: {len(unmatched)} unmatched LoRA keys "
                f"(samples: {unmatched[:3]})"
            )

        # 3. 加载匹配的 LoRA 参数
        if adapted_state:
            try:
                self.model.load_state_dict(adapted_state, strict=False)
                self.logger.info(
                    f"Client {self.client_id}: Synced {len(adapted_state)} LoRA params "
                    f"(unmatched: {len(unmatched)})"
                )
            except Exception as e:
                self.logger.warning(f"Client {self.client_id}: load_state_dict failed: {e}")
        else:
            self.logger.warning(
                f"Client {self.client_id}: No matching LoRA params found. "
                f"Aggregation keys sample: {list(lora_state_dict.keys())[:3]}, "
                f"Model keys sample: {list(model_lora_lookup.keys())[:3]}"
            )

        # 4. 更新版本号
        if self.aggregator_server is not None:
            received_version = self.aggregator_server.current_version
            # 版本一致性检查
            if received_version < self.current_version:
                self.logger.warning(
                    f"Client {self.client_id} version regression: "
                    f"local={self.current_version}, server={received_version}"
                )
            elif received_version > self.current_version + 5:  # 假设max_staleness=5
                self.logger.warning(
                    f"Client {self.client_id} version too far behind: "
                    f"local={self.current_version}, server={received_version}"
                )
            self.current_version = received_version
        elif self.central_server is not None:
            self.current_version = self.central_server.current_version

    def _sync_lora_manual(self, lora_state_dict: Dict):
        """
        手动同步LoRA（loralib路径）

        支持以下输入键格式:
        1. 聚合服务器原始格式: "layer_N.lora_A" / "layer_N.lora_B"
        2. 新格式（2026-03-20）: "layer_N.module_name.lora_A" / "layer_N.module_name.lora_B"
        3. PEFT 格式: "base_model.model.layers.N.module_name.lora_A.weight"

        映射到模型 state_dict 中的实际参数键名。

        Args:
            lora_state_dict: LoRA状态字典
        """
        import re

        if self.model is None:
            return

        current_state = self.model.state_dict()
        adapted_state = {}

        for key, value in lora_state_dict.items():
            if not ('lora_A' in key or 'lora_B' in key):
                continue

            # ---- 情形1: PEFT 格式 "base_model.model.layers.N.module.lora_A.weight" ----
            # 尝试直接匹配
            if key in current_state:
                if current_state[key].shape == value.shape:
                    adapted_state[key] = value
                    continue
                else:
                    self.logger.warning(
                        f"Shape mismatch for PEFT key {key}: "
                        f"expected {current_state[key].shape}, got {value.shape}"
                    )
                    continue

            # ---- 情形2: 聚合服务器新格式 "layer_N.module_name.lora_A" ----
            # 转换: layer_3.self_attn.q_proj.lora_A -> base_model.model.layers.3.self_attn.q_proj.lora_A.weight
            if key.startswith('layer_'):
                last_dot = key.rfind('.')
                if last_dot > 0:
                    prefix = key[:last_dot]  # layer_N.module_name
                    suffix = key[last_dot + 1:]  # lora_A 或 lora_B
                    dot_pos = prefix.index('.')
                    layer_part = prefix[:dot_pos]  # layer_N
                    module_part = prefix[dot_pos + 1:]  # module_name
                    layer_num = layer_part.replace('layer_', '')
                    peft_key = f'base_model.model.layers.{layer_num}.{module_part}.{suffix}.weight'
                    if peft_key in current_state and current_state[peft_key].shape == value.shape:
                        adapted_state[peft_key] = value
                        self.logger.debug(f"Manual sync mapped: {key} -> {peft_key}")
                        continue

            # ---- 情形3: 旧格式 "layer_N.lora_A" ----
            m = re.match(r'^layer_(\d+)\.(lora_[AB])$', key)
            if m:
                layer_num = m.group(1)
                lora_type = m.group(2)
                for model_key, model_param in current_state.items():
                    if lora_type not in model_key:
                        continue
                    layer_in_key = (
                        f'.{layer_num}.' in model_key
                        or model_key.startswith(f'h.{layer_num}.')
                        or model_key.startswith(f'layers.{layer_num}.')
                    )
                    if layer_in_key and model_param.shape == value.shape:
                        adapted_state[model_key] = value
                        break
                continue

            # ---- 情形4: 完整参数名格式（去除可能的 transformer_Client. 前缀）----
            local_key = key
            if key.startswith('transformer_Client.'):
                local_key = key[len('transformer_Client.'):]

            if local_key in current_state and current_state[local_key].shape == value.shape:
                adapted_state[local_key] = value
                continue

            if key in current_state:
                if current_state[key].shape == value.shape:
                    adapted_state[key] = value
                    continue

            # 无法匹配
            self.logger.warning(f"Cannot find matching key for LoRA param: {key}")

            if local_key in current_state:
                if current_state[local_key].shape == value.shape:
                    adapted_state[local_key] = value
                continue

            # 退而求其次：后缀匹配
            for model_key, model_param in current_state.items():
                if model_key.endswith(local_key) and model_param.shape == value.shape:
                    adapted_state[model_key] = value
                    break

        if not adapted_state:
            self.logger.warning(
                f"Client {self.client_id}: _sync_lora_manual found no matching keys. "
                f"Input keys sample: {list(lora_state_dict.keys())[:3]}"
            )
            return

        try:
            self.model.load_state_dict(adapted_state, strict=False)
            self.logger.debug(
                f"Client {self.client_id}: loaded {len(adapted_state)} LoRA params manually"
            )
        except Exception as e:
            self.logger.warning(f"Client {self.client_id}: load_state_dict failed: {e}")

    def local_step(self, batch_data: Dict) -> Dict:
        """
        本地训练步骤

        Args:
            batch_data: 批次数据，包含input_ids, attention_mask, labels等

        Returns:
            更新字典，包含梯度/激活值和元数据

        Example:
            >>> update = client.local_step(batch_data)
            >>> print(update['client_type'])  # 'FROZEN' or 'ACTIVE'
        """
        # Active模式：训练前同步最新LoRA (从Aggregation Server)
        if self.mode == 'ACTIVE' and self.aggregator_server is not None:
            server_version = self.aggregator_server.current_version
            if server_version > self.current_version:
                self.sync_global_lora()

        if self.mode == 'FROZEN':
            return self._frozen_forward(batch_data)
        else:
            return self._active_training(batch_data)

    def _frozen_forward(self, batch_data: Dict) -> Dict:
        """
        Frozen模式：仅前向传播

        关键：FROZEN客户端不进行量化！
        - 原因：量化操作（如 round()、cast to int8）会破坏 autograd 图
        - 反量化后的张量无法与原始计算图连接，导致 hidden_states.grad 永远为 None
        - 解决方案：直接传递 float32 激活值（牺牲带宽，换取梯度链完整）

        注意：FROZEN客户端仅负责前向传播，不训练本地LoRA。
        真正的梯度计算和反向传播由Central Server完成。

        Args:
            batch_data: 批次数据

        Returns:
            更新字典
        """
        start_time = time.time()

        with torch.no_grad():
            input_ids = batch_data.get('input_ids')
            if input_ids is None:
                raise ValueError("batch_data must contain 'input_ids'")

            # 统一设备迁移
            input_ids = input_ids.to(self.device)
            attention_mask = batch_data.get('attention_mask')
            if attention_mask is not None:
                attention_mask = attention_mask.to(self.device)

            # 前向传播到分割点
            if self.client_layers is not None:
                if self._is_splitmodel:
                    frozen_out = self.client_layers(input_ids)
                else:
                    frozen_out = self.client_layers(input_ids, attention_mask=attention_mask)
                # First element is always hidden_states regardless of return count
                activations = frozen_out[0] if isinstance(frozen_out, (tuple, list)) else frozen_out
            else:
                activations = input_ids.float()

            # === 关键修复：FROZEN客户端不量化！ ===
            # 之前的问题：量化(int8) -> 反量化(float32) 破坏了 autograd 图
            # 导致 Central Server 中 hidden_states.grad 永远为 None
            # 解决方案：直接传递 float32 激活值，保持梯度链完整
            # 带宽增加但梯度流正确
            if not isinstance(activations, torch.Tensor):
                activations = torch.tensor(activations, dtype=torch.float32, device=self.device)
            activations = activations.float()

        self.forward_time_ms = (time.time() - start_time) * 1000
        self.local_step_count += 1

        return {
            'client_id': self.client_id,
            'type': 'FROZEN',
            'activations': activations,
            'scale': None,  # 不再使用量化
            'labels': batch_data.get('labels', input_ids),
            'version': self.current_version,
            'staleness': 0,
            'device_capacity': self.device_capacity,
            'layers': self.split_point,
            'forward_time_ms': self.forward_time_ms,
            'timestamp': time.time()
        }

    def _server_additional_forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict:
        """
        请求Server执行Additional Forward + loss + backward

        参考gpt2_ft_sfl.py:470-472的Server前向逻辑

        Args:
            hidden_states: Client传回的hidden states
            labels: 标签
            attention_mask: 注意力掩码

        Returns:
            包含loss和grad_to_client的字典
        """
        if self.central_server is None:
            return {'loss': 0.0, 'grad_to_client': None}

        try:
            # 委托给 CentralServer.process_client_request()
            # 该方法内部持锁、顺序正确（zero_grad → backward → 提取grad → step）
            # 传递 client_type='ACTIVE'
            input_shape = hidden_states.shape[:2]
            result = self.central_server.process_client_request(
                hidden_states=hidden_states,
                presents=[],
                input_shape=input_shape,
                labels=labels,
                attention_mask=attention_mask,
                client_layer_count=self.split_point,
                client_type='ACTIVE'
            )
            return {
                'loss': result.get('loss', 0.0),
                'grad_to_client': result.get('grad_to_client')
            }

        except Exception as e:
            print(f"Warning: Server additional forward failed: {e}")
            return {'loss': 0.0, 'grad_to_client': None}

    @staticmethod
    def _normalize_lora_key(key: str) -> str:
        """
        规范化 LoRA 参数键名，去除 PEFT adapter name（如 .default.）

        PEFT named_parameters() 返回的键包含 adapter name:
          layers.0.self_attn.q_proj.lora_A.default.weight
        需要规范化为:
          layers.0.self_attn.q_proj.lora_A.weight

        这样后续的 _extract_layer_and_module 才能正确解析 module name，
        不会把 lora_A 当成 module 的一部分导致双重嵌套。
        """
        # 处理 .lora_A.default.weight -> .lora_A.weight
        # 处理 .lora_B.default.weight -> .lora_B.weight
        # 也处理其他 adapter names（如 .lora_A.my_adapter.weight）
        import re
        key = re.sub(r'(\.lora_[AB])\.[^.]+\.weight$', r'\1.weight', key)
        return key

    def _extract_lora_state(self) -> Dict[str, torch.Tensor]:
        """
        提取本地LoRA参数状态

        支持两种方式:
        - PEFT模型: 使用 model_loader.get_lora_state_dict
        - 手动提取: 从 named_parameters() 中提取（ClientSubModel / loralib）

        键名规范化：去除 PEFT 的 adapter name（.default.），
        避免 _extract_layer_and_module 把 lora_A/B 当成 module name。

        Returns:
            LoRA状态字典（键名已规范化）
        """
        if self.model is None:
            return {}

        # 检查是否是 PEFT 模型
        if hasattr(self.model, 'peft_config'):
            # 使用 model_loader 提取（get_peft_model_state_dict 返回的键已规范化）
            try:
                from .model_loader import get_lora_state_dict
                return get_lora_state_dict(self.model)
            except Exception as e:
                self.logger.warning(f"Failed to extract via model_loader: {e}")

        # 手动提取 (ClientSubModel / loralib 路径)
        # 关键：规范化键名，去除 PEFT adapter name (.default.)
        lora_state = {}
        for name, param in self.model.named_parameters():
            if 'lora' in name.lower():
                normalized_name = self._normalize_lora_key(name)
                lora_state[normalized_name] = param.detach().clone()

        return lora_state

    def upload_lora_to_aggregator(self):
        """
        上传本地LoRA参数到Aggregation Server

        在 local_step() 之后调用，使用正确的 state_dict 格式（参数值，非梯度 dict）。
        通过 StalenessHandler 将 staleness 衰减因子折算入 data_size，
        使聚合服务器的 data_size / total_data_size 加权自动包含延迟惩罚。
        """
        if self.aggregator_server is None:
            return

        if self.model is None:
            return

        # 提取LoRA状态（state_dict 格式，键为完整参数名，值为 tensor）
        lora_state = self._extract_lora_state()
        if not lora_state:
            return

        # 计算 staleness 并通过 StalenessHandler 获取衰减权重
        # staleness = 当前全局版本 - 本客户端上次同步的版本
        staleness = max(0, self.aggregator_server.current_version - self.current_version)

        staleness_weight = 1.0
        try:
            from .staleness import StalenessHandler
            _handler = StalenessHandler(strategy='fixed', max_staleness=10,
                                        decay_func='exponential')
            staleness_weight = _handler.compute_weight(staleness)
        except Exception:
            staleness_weight = 0.5 ** staleness  # 降级：指数衰减

        # 将 staleness 权重折算入 data_size（避免为 0）
        effective_data_size = max(1, int(self.local_data_size * staleness_weight))

        # 上传到 Aggregation Server
        self.aggregator_server.receive_lora_update(
            client_id=self.client_id,
            lora_state=lora_state,
            data_size=effective_data_size,
            version=self.current_version
        )

    def _active_training(self, batch_data: Dict) -> Dict:
        """
        Active模式：SplitLoRA 协议的 split learning 训练

        遵循 SplitLoRA 论文设计：
        1. Client 前向传播（前 split_point 层 + Client LoRA）→ 产生 hidden_states
        2. hidden_states 发送到 Central Server（单节点模式下保持计算图连接）
        3. Central Server 执行 Additional Forward（剩余层 + LM Head）→ 计算 loss → backward
           → Server backward 产生的梯度会通过计算图回传到 Client LoRA 参数
           → 同时更新 Central Server LoRA
        4. Client 使用回传的梯度更新 Client LoRA

        关键设计：
        - Client LoRA 和 Server LoRA 是两套独立的参数
        - Server 的 loss.backward() 在单节点模式下会同时产生两端的梯度
        - Server optimizer 只更新 Server LoRA
        - Client optimizer 随后用已有的 .grad 更新 Client LoRA

        Args:
            batch_data: 批次数据，包含input_ids, attention_mask, labels等

        Returns:
            更新字典，包含梯度信息和元数据
        """
        start_time = time.time()

        # 检查模型和服务器
        if self.model is None:
            raise RuntimeError("Model not initialized. Call init_model() first.")
        if self.central_server is None:
            raise RuntimeError(
                "ACTIVE client requires a Central Server for split training. "
                "Call set_central_server() first."
            )

        input_ids = batch_data.get('input_ids')
        if input_ids is None:
            raise ValueError("batch_data must contain 'input_ids'")

        # 统一设备迁移
        input_ids = input_ids.to(self.device)
        attention_mask = batch_data.get('attention_mask', torch.ones_like(input_ids))
        attention_mask = attention_mask.to(self.device)
        labels = batch_data.get('labels', None)
        if labels is None:
            labels = input_ids.clone()
        else:
            labels = labels.to(self.device)

        # 确保模型在训练模式
        self.model.train()

        # Client optimizer 清零（为后续 Server backward 产生的梯度做准备）
        if self.optimizer is not None:
            self.optimizer.zero_grad()

        # === Step 1: Client 前向传播（部分层 + LoRA）→ hidden_states ===
        # 关键：hidden_states 必须保留计算图（requires_grad=True，不能 detach）
        # 这样 Server 的 loss.backward() 梯度才能回传到 Client LoRA
        if self._is_splitmodel:
            # GPT-2 splitmodel: 返回 (hidden_states, presents, state_dict)
            model_out = self.model(input_ids)
            hidden_states = model_out[0]
        else:
            # PEFT ClientSubModel: 返回 (hidden_states, past_key_values)
            model_out = self.model(input_ids, attention_mask=attention_mask)
            hidden_states = model_out[0] if isinstance(model_out, (tuple, list)) else model_out

        # 确保 hidden_states 支持梯度反传
        # 单节点模式下，计算图已经连接（Client 和 Server 在同一进程）
        # 如果 hidden_states 是叶子张量（例如第一层没有 LoRA），需要手动启用
        if not hidden_states.requires_grad:
            hidden_states.requires_grad_(True)

        # === Step 2: 发送 hidden_states 到 Central Server ===
        # Central Server 执行: 剩余层 + LM Head → loss → backward → 更新 Server LoRA
        # 单节点模式下，backward 梯度会自动流回 Client LoRA 参数
        server_result = self._server_additional_forward(
            hidden_states=hidden_states,
            labels=labels,
            attention_mask=attention_mask,
        )

        server_loss = server_result.get('loss', 0.0)
        grad_to_client = server_result.get('grad_to_client')

        # === Step 3: 检查梯度是否通过计算图自动回传 ===
        # 在单节点模式下，Server 的 loss.backward() 会通过 hidden_states
        # 将梯度传播到 Client LoRA 参数（因为计算图是连接的）
        #
        # 如果梯度没有自动回传（例如 hidden_states 被 detach 过），
        # 则使用 Server 回传的 grad_to_client 做显式 backward
        client_has_grad = any(
            p.grad is not None
            for p in self.model.parameters()
            if p.requires_grad
        )

        if not client_has_grad and grad_to_client is not None:
            # 显式 backward：用 Server 回传的梯度
            hidden_states.backward(grad_to_client.to(self.device))

        # === Step 4: 提取 Client LoRA 梯度（在 optimizer.step 之前） ===
        lora_grads = {}
        lora_config = {}

        for name, param in self.model.named_parameters():
            if param.grad is not None and 'lora' in name.lower():
                parts = name.split('.')
                layer_idx = '0'
                matrix_type = 'A'

                for part in parts:
                    if part.isdigit():
                        layer_idx = part
                    elif 'lora_a' in part.lower():
                        matrix_type = 'A'
                    elif 'lora_b' in part.lower():
                        matrix_type = 'B'

                key = f"layer_{layer_idx}.lora_{matrix_type}"
                lora_grads[key] = {
                    'tensor': param.grad.clone().detach().cpu(),
                    'shape': list(param.grad.shape),
                    'layer': int(layer_idx) if layer_idx.isdigit() else 0,
                    'type': f'lora_{matrix_type}',
                    'device_rank': self.lora_rank if hasattr(self, 'lora_rank') else 8,
                    'param_name': name
                }

                if layer_idx not in lora_config:
                    lora_config[layer_idx] = {
                        'rank': param.grad.shape[0] if matrix_type == 'A' else param.grad.shape[1]
                    }

        # 计算梯度范数
        total_norm = sum(torch.norm(g['tensor']).item() ** 2 for g in lora_grads.values())
        grad_norm = total_norm ** 0.5

        # === Step 5: 更新 Client LoRA ===
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            max_norm=1.0
        )

        if self.optimizer is not None:
            self.optimizer.step()
            self.optimizer.zero_grad()

        self.forward_time_ms = (time.time() - start_time) * 1000
        self.local_step_count += 1

        return {
            'client_id': self.client_id,
            'type': 'ACTIVE',
            'lora_grads': lora_grads,
            'grad_norm': grad_norm,
            'version': self.current_version,
            'loss': server_loss,
            'server_loss': server_loss,
            'device_capacity': self.device_capacity,
            'layers': self.model.num_layers if hasattr(self.model, 'num_layers') else self.split_point,
            'lora_config': lora_config,
            'forward_time_ms': self.forward_time_ms,
            'timestamp': time.time()
        }

    def create_update_log(self, update: Dict, round_num: int) -> ClientUpdateLog:
        """
        创建客户端更新日志

        Args:
            update: 更新字典
            round_num: 当前轮次

        Returns:
            ClientUpdateLog实例
        """
        # 从update中提取梯度范数
        grad_norm = update.get('grad_norm', 0.0)

        # 如果update中没有grad_norm但有lora_grads，则计算
        if grad_norm == 0.0 and 'lora_grads' in update:
            import torch
            total_norm = 0.0
            for grad_info in update['lora_grads'].values():
                total_norm += torch.norm(grad_info['tensor']).item() ** 2
            grad_norm = total_norm ** 0.5

        return ClientUpdateLog(
            client_id=self.client_id,
            client_type=self.mode,
            round=round_num,
            timestamp=update.get('timestamp', time.time()),
            forward_time_ms=self.forward_time_ms,
            transmission_time_ms=self.transmission_time_ms,
            grad_norm=grad_norm,
            loss=update.get('loss'),
            staleness=update.get('staleness', 0),
            device_capacity=self.device_capacity,
            layers=self.split_point
        )

    def get_device_info(self) -> Dict[str, Any]:
        """
        获取设备信息

        Returns:
            设备信息字典
        """
        return {
            'client_id': self.client_id,
            'mode': self.mode,
            'device': self.device,
            'split_point': self.split_point,
            'device_capacity': self.device_capacity,
            'version': self.current_version,
            'local_step_count': self.local_step_count
        }


def create_client(
    client_id: int,
    model_name: str,
    mode: Optional[str] = None,
    split_point: int = 3
) -> ElasticClient:
    """
    创建ElasticClient实例

    Args:
        client_id: 客户端ID
        model_name: 模型名称
        mode: 设备模式，如果为None则自动检测
        split_point: 分割点

    Returns:
        ElasticClient实例

    Example:
        >>> client = create_client(0, 'gpt2', mode='FROZEN', split_point=3)
    """
    client = ElasticClient(
        client_id=client_id,
        model_name=model_name,
        split_point=split_point,
        auto_classify=(mode is None)
    )

    if mode is not None:
        client.mode = mode

    return client
