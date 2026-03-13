# ElasticSplit - 异构设备联邦学习框架
#
# 本模块提供双模客户端(FROZEN/ACTIVE)、异步聚合服务器、
# Staleness处理、量化配置等核心功能

from .client import ElasticClient
from .server import ElasticSplitServer
from .staleness import StalenessHandler
from .device_classifier import DeviceClassifier
from .model_adapter import ModelAdapter

__version__ = "1.0.0"

__all__ = [
    "ElasticClient",
    "ElasticSplitServer",
    "StalenessHandler",
    "DeviceClassifier",
    "ModelAdapter",
]
