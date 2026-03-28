# ElasticSplit - 异构设备联邦学习框架
#
# 本模块提供双模客户端(FROZEN/ACTIVE)、异步聚合服务器、
# Staleness处理、量化配置等核心功能

"""
ElasticSplit 三服务器架构使用指南
===================================

1. 初始化阶段：
   - 创建CentralServer（加载基础模型，准备Additional Forward）
   - 创建AggregationServer（准备异构聚合）
   - 创建ElasticSplitServer（封装上述两者）

2. 训练循环：
   - Frozen客户端：调用 elastic_server.receive_update() -> 自动路由到CentralServer
   - Active客户端：调用 elastic_server.receive_update() -> 自动路由到AggregationServer
   - 定期调用 elastic_server.aggregate()：触发Active聚合 + 同步到Central

3. 结束阶段：
   - 必须调用 elastic_server.flush_frozen_buffer()：确保所有Frozen更新处理完毕
   - 保存CentralServer的最终模型（包含聚合后的LoRA）

示例：
    # 初始化
    elastic_server = ElasticSplitServer(
        model_name='gpt2',
        lora_rank=8,
        cut_layer=3,
        enable_heterogeneous=True,
        aggregation_interval=5
    )

    # 训练循环
    for round in range(num_rounds):
        for client in clients:
            update = client.local_step(batch_data)
            elastic_server.receive_update(update)

        # 定期聚合
        if round % aggregation_interval == 0:
            elastic_server.aggregate()
            for client in active_clients:
                client.sync_global_lora()

    # 结束
    elastic_server.flush_frozen_buffer()  # 必须！
    save_model(elastic_server.central_server.model)
"""

import os
import torch
from typing import Union

from .logger import ExperimentLogger, ClientUpdateLog, AggregationLog
from .model_loader import (
    load_client_model,
    load_server_model,
    get_lora_state_dict,
    load_lora_state_dict,
    ClientSubModel,
    ServerSubModel
)
from .client import ElasticClient
from .central_server import CentralServer
from .aggregation_server import AggregationServer
from .ElasticServer import ElasticSplitServer  # 向后兼容
from .staleness import StalenessHandler
from .device_classifier import DeviceClassifier
from .model_adapter import ModelAdapter
from .pipeline import SplitFrozenPipeline
from .communication import Message, MessageType, CommunicationHandler


def save_model(model: torch.nn.Module, path: str) -> None:
    """将模型 state_dict 保存到指定路径。

    与 __init__.py 文档中的用法保持一致，作为 central_server.model 的便捷保存接口。

    Args:
        model: 要保存的模型实例（支持有 state_dict 方法的对象）
        path:  保存路径，如 'checkpoint_final/central_server_model.pt'
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(model: torch.nn.Module, path: str) -> torch.nn.Module:
    """从指定路径加载模型 state_dict。

    Args:
        model: 目标模型实例（会原地加载权重）
        path:   权重文件路径

    Returns:
        加载后的模型（与输入 model 相同引用）
    """
    state = torch.load(path, map_location='cpu')
    model.load_state_dict(state)
    return model

__version__ = "1.0.0"

__all__ = [
    "ElasticClient",
    "CentralServer",
    "AggregationServer",
    "ElasticSplitServer",  # 向后兼容
    "StalenessHandler",
    "DeviceClassifier",
    "ModelAdapter",
    "SplitFrozenPipeline",
    "Message",
    "MessageType",
    "CommunicationHandler",
    "ExperimentLogger",
    "ClientUpdateLog",
    "AggregationLog",
    # model_loader exports
    "load_client_model",
    "load_server_model",
    "get_lora_state_dict",
    "load_lora_state_dict",
    "ClientSubModel",
    "ServerSubModel",
    # model save/load utilities
    "save_model",
    "load_model",
]

# 方便导入main函数
try:
    from .main import main
    __all__.append("main")
except ImportError:
    pass
