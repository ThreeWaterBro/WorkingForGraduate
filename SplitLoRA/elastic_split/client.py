#  ------------------------------------------------------------------------------------------
#  ElasticSplit 双模客户端模块
#  功能: ElasticClient支持FROZEN/ACTIVE模式切换，实现异构设备联邦学习
#  ------------------------------------------------------------------------------------------

"""
双模客户端模块

ElasticClient支持两种模式:
- FROZEN模式: 设备端模型冻结，仅执行前向传播，输出激活值
- ACTIVE模式: 设备端模型参与训练，执行LoRA微调

功能:
- 静态分级：启动时判定FROZEN/ACTIVE模式
- 量化加载：根据模式选择8bit/4bit量化
- LoRA同步：Active模式训练前同步最新版本
- 激活值量化：Frozen模式上传前量化激活值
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
        auto_classify: bool = True
    ):
        """
        初始化ElasticClient

        Args:
            client_id: 客户端唯一标识
            model_name: HuggingFace模型名称
            device: 计算设备，默认为cuda或cpu
            split_point: 模型分割点（Frozen层数）
            auto_classify: 是否自动分级设备

        Example:
            >>> client = ElasticClient(0, 'gpt2', split_point=3)
            >>> print(client.mode)  # 'FROZEN' or 'ACTIVE'
        """
        self.client_id = client_id
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.split_point = split_point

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
        self.server = None
        self.local_step_count = 0

        # 性能统计
        self.forward_time_ms = 0.0
        self.transmission_time_ms = 0.0

        # 模型适配器
        self.adapter = ModelAdapter(model_name)

        # 模型和量化器（延迟初始化）
        self.model = None
        self.client_layers = None
        self.quantizer = None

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
            # Active模式：加载完整模型
            self._init_active_model(base_model)
            # 初始化4bit量化器
            self.quantizer = ActivationQuantizer(bits=4)

    def _init_frozen_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化Frozen模式模型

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
            # TODO: 从model_name加载模型
            raise NotImplementedError(
                "Loading model from HuggingFace not implemented yet. "
                "Please provide base_model."
            )

    def _init_active_model(self, base_model: Optional[nn.Module] = None):
        """
        初始化Active模式模型

        Args:
            base_model: 基础模型
        """
        if base_model is not None:
            self.model = base_model
        else:
            raise NotImplementedError(
                "Loading model from HuggingFace not implemented yet. "
                "Please provide base_model."
            )

    def set_server(self, server):
        """
        绑定服务器

        Args:
            server: 服务器实例
        """
        self.server = server

    def sync_global_lora(self, lora_state_dict: Dict):
        """
        同步服务器全局LoRA

        Args:
            lora_state_dict: 服务器LoRA状态字典

        Example:
            >>> client.sync_global_lora(lora_state_dict)
        """
        if self.mode != 'ACTIVE':
            return

        # TODO: 实现LoRA参数同步
        self.current_version = self.server.get_current_version()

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
        # Active模式：训练前同步最新LoRA
        if self.mode == 'ACTIVE' and self.server is not None:
            server_version = self.server.get_current_version()
            if server_version > self.current_version:
                self.sync_global_lora(self.server.get_lora_state())

        if self.mode == 'FROZEN':
            return self._frozen_forward(batch_data)
        else:
            return self._active_training(batch_data)

    def _frozen_forward(self, batch_data: Dict) -> Dict:
        """
        Frozen模式：仅前向传播

        Args:
            batch_data: 批次数据

        Returns:
            更新字典
        """
        start_time = time.time()

        with torch.no_grad():
            # 简化实现：假设batch_data包含input_ids
            input_ids = batch_data.get('input_ids')
            if input_ids is None:
                raise ValueError("batch_data must contain 'input_ids'")

            # 前向传播到分割点
            activations = input_ids
            if self.client_layers is not None:
                for layer in self.client_layers:
                    activations = layer(activations)[0]

            # 量化激活值
            if self.quantizer is not None:
                activations, scale = self.quantizer.quantize_batch(activations)

        self.forward_time_ms = (time.time() - start_time) * 1000
        self.local_step_count += 1

        return {
            'client_id': self.client_id,
            'type': 'FROZEN',
            'activations': activations,
            'scale': scale if self.quantizer else None,
            'labels': batch_data.get('labels', input_ids),
            'version': self.current_version,
            'staleness': 0,  # 服务器计算
            'device_capacity': self.device_capacity,
            'layers': self.split_point,
            'forward_time_ms': self.forward_time_ms,
            'timestamp': time.time()
        }

    def _active_training(self, batch_data: Dict) -> Dict:
        """
        Active模式：本地LoRA训练

        Args:
            batch_data: 批次数据

        Returns:
            更新字典
        """
        start_time = time.time()

        # 简化实现：返回梯度信息
        # 实际实现需要:
        # 1. 前向传播
        # 2. 计算损失
        # 3. 反向传播
        # 4. 提取LoRA梯度

        input_ids = batch_data.get('input_ids')
        labels = batch_data.get('labels', input_ids)

        self.forward_time_ms = (time.time() - start_time) * 1000
        self.local_step_count += 1

        return {
            'client_id': self.client_id,
            'type': 'ACTIVE',
            'grad_A': None,  # TODO: 实现梯度提取
            'grad_B': None,
            'version': self.current_version,
            'loss': 0.0,  # TODO: 实现损失计算
            'device_capacity': self.device_capacity,
            'layers': self.split_point,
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
        grad_norm = 0.0  # TODO: 计算梯度范数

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
