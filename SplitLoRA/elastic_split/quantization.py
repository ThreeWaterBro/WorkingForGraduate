#  ------------------------------------------------------------------------------------------
#  ElasticSplit 量化配置模块
#  功能: 8bit/4bit分层量化配置管理，用于FROZEN/ACTIVE设备的内存优化
#  ------------------------------------------------------------------------------------------

"""
量化配置模块

提供分层量化策略:
- FROZEN设备: 8bit量化，仅需前向传播
- ACTIVE设备: 4bit量化，需要反向传播
- 服务器端: 4bit基础模型 + FP16 LoRA

参考文档:
- BitsAndBytes量化技术
- LLM量化最佳实践
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn


# =============================================================================
# 量化配置字典
# =============================================================================

QUANTIZATION_CONFIG = {
    # Frozen设备：仅需前向传播，使用8bit量化
    "FROZEN": {
        "load_in_8bit": True,
        "bnb_8bit_compute_dtype": "float16",
        "bnb_8bit_use_double_quant": True,  # 嵌套量化进一步节省内存
        "expected_memory_reduction": "50%",
        "precision_impact": "<0.5%",
    },
    # Active设备：需要反向传播，使用4bit量化+LoRA
    "ACTIVE": {
        "load_in_4bit": True,
        "bnb_4bit_compute_dtype": "float16",
        "bnb_4bit_use_double_quant": True,
        "bnb_4bit_quant_type": "nf4",  # Normal Float 4，精度更优
        "expected_memory_reduction": "75%",
        "precision_impact": "<2%",
    },
    # 服务器端：批量处理，使用4bit基础模型+FP16 LoRA
    "SERVER": {
        "base_model": {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": "float16",
        },
        "lora_compute_dtype": "float16",  # LoRA保持FP16确保精度
        "batch_processing": True,
        "max_batch_size": 16,  # 根据GPU内存动态调整
    },
}


def get_quantization_config(mode: str) -> Dict[str, Any]:
    """
    获取指定模式的量化配置

    Args:
        mode: 设备模式，可选值为 "FROZEN", "ACTIVE", "SERVER"

    Returns:
        量化配置字典，包含BitsAndBytes所需参数

    Raises:
        ValueError: 当mode不在支持列表中时

    Example:
        >>> config = get_quantization_config("FROZEN")
        >>> # config = {"load_in_8bit": True, ...}
    """
    if mode not in QUANTIZATION_CONFIG:
        raise ValueError(
            f"Unsupported mode: {mode}. "
            f"Supported modes: {list(QUANTIZATION_CONFIG.keys())}"
        )
    return QUANTIZATION_CONFIG[mode].copy()


def quantize_activations(
    activations: torch.Tensor,
    bits: int = 8,
    method: str = "dynamic"
) -> torch.Tensor:
    """
    量化激活值以减少传输内存和带宽

    Args:
        activations: 输入激活值张量
        bits: 量化位数，支持4或8
        method: 量化方法，"dynamic"或"static"

    Returns:
        量化后的激活值张量

    Note:
        当前实现为简化版本，实际生产环境建议使用BitsAndBytes
    """
    if not torch.cuda.is_available():
        # CPU环境直接返回
        return activations

    if bits == 8:
        # 8bit量化
        scale = activations.abs().max() / 127.0
        quantized = (activations / scale).round().to(torch.int8)
        return quantized, scale
    elif bits == 4:
        # 4bit量化 (简化实现)
        scale = activations.abs().max() / 7.0
        quantized = (activations / scale).round().to(torch.int4)
        return quantized, scale
    else:
        raise ValueError(f"Unsupported bits: {bits}. Supported: 4, 8")


def dequantize_activations(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    bits: int = 8
) -> torch.Tensor:
    """
    反量化激活值

    Args:
        quantized: 量化后的张量
        scale: 量化时的缩放因子
        bits: 量化位数

    Returns:
        反量化后的激活值张量
    """
    if isinstance(quantized, tuple):
        # 处理 (quantized, scale) 元组格式
        quantized, scale = quantized

    return quantized.float() * scale


class ActivationQuantizer:
    """
    激活值量化器

    提供批量量化/反量化功能，支持动态batch处理

    Attributes:
        bits: 量化位数
        method: 量化方法
    """

    def __init__(self, bits: int = 8, method: str = "dynamic"):
        """
        初始化量化器

        Args:
            bits: 量化位数 (4或8)
            method: 量化方法
        """
        self.bits = bits
        self.method = method

    def quantize_batch(
        self,
        activations: torch.Tensor
    ) -> tuple:
        """
        批量量化

        Args:
            activations: 激活值张量，形状为 [batch, seq_len, hidden_dim]

        Returns:
            (量化张量, 缩放因子) 元组
        """
        return quantize_activations(activations, self.bits, self.method)

    def dequantize_batch(
        self,
        quantized: torch.Tensor,
        scale: torch.Tensor
    ) -> torch.Tensor:
        """
        批量反量化

        Args:
            quantized: 量化后的张量
            scale: 缩放因子

        Returns:
            反量化后的张量
        """
        return dequantize_activations(quantized, scale, self.bits)


class DynamicBatchProcessor:
    """
    动态batch处理器

    根据GPU内存动态调整batch size，处理Frozen设备激活值
    """

    def __init__(self, max_gpu_memory_gb: float = 20):
        """
        初始化处理器

        Args:
            max_gpu_memory_gb: 最大GPU内存(GB)
        """
        self.max_gpu_memory = max_gpu_memory_gb * 1024**3
        self.dynamic_batch_size = self._compute_optimal_batch_size()

    def _compute_optimal_batch_size(self) -> int:
        """
        根据可用GPU内存动态计算最优batch size

        Returns:
            最优batch size
        """
        if not torch.cuda.is_available():
            return 1

        try:
            available_mem = torch.cuda.get_device_properties(0).total_memory
            # 预留30%给梯度计算和中间激活值
            safe_mem = available_mem * 0.7
            # 估算单个样本内存占用 (seq_len=512, hidden=1024, layers=12)
            sample_mem = 512 * 1024 * 2 * 12  # ~125MB
            return max(1, int(safe_mem / sample_mem))
        except Exception:
            return 4  # 默认batch size

    def process_frozen_batch(
        self,
        frozen_activations: list,
        process_fn: callable
    ) -> list:
        """
        分批次处理Frozen设备激活值

        Args:
            frozen_activations: Frozen设备激活值列表
            process_fn: 处理函数

        Returns:
            处理结果列表
        """
        results = []

        # 动态分批
        for i in range(0, len(frozen_activations), self.dynamic_batch_size):
            batch = frozen_activations[i:i + self.dynamic_batch_size]

            # 清理缓存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 处理当前批次
            batch_results = process_fn(batch)
            results.extend(batch_results)

        return results


# =============================================================================
# 量化配置验证
# =============================================================================

def validate_quantization_config(config: Dict[str, Any]) -> bool:
    """
    验证量化配置是否有效

    Args:
        config: 量化配置字典

    Returns:
        配置是否有效
    """
    required_keys = ["load_in_8bit", "load_in_4bit"]
    return any(key in config for key in required_keys)


def get_memory_estimate(
    model_size_gb: float,
    mode: str
) -> float:
    """
    估算量化后的内存占用

    Args:
        model_size_gb: 模型大小(GB)
        mode: 设备模式

    Returns:
        估算的内存占用(GB)
    """
    reduction_map = {
        "FROZEN": 0.5,  # 50% 内存
        "ACTIVE": 0.25,  # 25% 内存
        "SERVER": 0.25,  # 25% 内存
    }

    reduction = reduction_map.get(mode, 1.0)
    return model_size_gb * reduction
