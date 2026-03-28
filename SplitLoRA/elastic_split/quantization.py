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
        # 8bit量化 (使用int8存储)
        scale = activations.abs().max() / 127.0
        quantized = (activations / scale).round().to(torch.int8)
        return quantized, scale

    elif bits == 4:
        # 4bit量化 - 使用uint8打包存储两个4bit值
        # PyTorch没有int4类型，需要打包存储
        # 4bit有符号数范围: [-8, 7]，所以除以8.0覆盖完整范围
        scale = activations.abs().max() / 8.0
        quantized_float = (activations / scale).round().clamp(-8, 7)

        # 打包：将两个4bit值压入一个uint8
        # 原始形状: [B, S, H] -> 展平后: [N]
        original_shape = quantized_float.shape
        flat = quantized_float.view(-1).to(torch.int8)

        # 计算需要的大小（N + 1）// 2
        n = flat.numel()
        packed = torch.zeros((n + 1) // 2, dtype=torch.uint8, device=flat.device)

        # 高效打包：使用向量化操作而非Python循环
        # 偶数索引放低4位，奇数放高4位
        if n >= 2:
            even_vals = flat[0::2].to(torch.uint8) & 0x0F
            odd_vals = flat[1::2].to(torch.uint8) & 0x0F
            packed = (odd_vals << 4) | even_vals

        # 恢复原始形状（展平hidden维度）
        new_shape = list(original_shape[:-1]) + [original_shape[-1] // 2]
        packed = packed.view(new_shape)

        return packed, scale
    else:
        raise ValueError(f"Unsupported bits: {bits}. Supported: 4, 8")


def dequantize_activations(
    quantized: torch.Tensor,
    scale: Any,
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

    if bits == 4:
        # 解包4bit量化数据
        # quantized 形状: [B, S, H//2]，dtype: uint8
        original_shape = quantized.shape
        flat = quantized.view(-1)

        # 高效解包：使用向量化操作
        # 低4位是偶数索引，高4位是奇数索引
        unpacked = torch.empty(flat.numel() * 2, dtype=torch.int8, device=flat.device)
        unpacked[0::2] = (flat & 0x0F).to(torch.int8)  # 低4位
        unpacked[1::2] = ((flat >> 4) & 0x0F).to(torch.int8)  # 高4位

        # 恢复原始形状
        unpacked = unpacked.view(list(original_shape[:-1]) + [original_shape[-1] * 2])

        # 反量化
        return unpacked.float() * scale
    else:
        # 8bit直接反量化
        return quantized.float() * scale


class ActivationQuantizer:
    """
    激活值量化器

    提供批量量化/反量化功能，支持动态batch处理和分组量化

    Attributes:
        bits: 量化位数 (4或8)
        group_size: 分组大小，用于分组量化
    """

    def __init__(self, bits: int = 8, group_size: int = 128):
        """
        初始化量化器

        Args:
            bits: 量化位数 (4或8)
            group_size: 分组大小，用于分组量化
        """
        assert bits in [4, 8], "仅支持4bit或8bit量化"
        self.bits = bits
        self.group_size = group_size
        self.qmin = -(2 ** (bits - 1))
        self.qmax = 2 ** (bits - 1) - 1

    def quantize_batch(
        self,
        activations: torch.Tensor
    ) -> tuple:
        """
        批量量化激活值（分组量化实现）

        Args:
            activations: 激活值张量，形状为 [batch, seq_len, hidden_dim]

        Returns:
            (量化张量, 元数据字典) 元组
        """
        original_shape = activations.shape
        device = activations.device

        # 将最后两维展平以便分组量化
        acts_flat = activations.view(-1, original_shape[-1])

        # 按group_size分组
        num_groups = (acts_flat.shape[0] + self.group_size - 1) // self.group_size

        quantized_groups = []
        scales = []

        for g in range(num_groups):
            start = g * self.group_size
            end = min((g + 1) * self.group_size, acts_flat.shape[0])
            group = acts_flat[start:end]

            # 计算scale（对称量化，zero_point=0）
            max_val = group.abs().max()
            scale = max_val / self.qmax if max_val > 0 else 1.0

            # 量化
            quantized_group = torch.clamp(
                torch.round(group / scale),
                self.qmin, self.qmax
            ).to(torch.int8)  # 即使是4bit也用int8存储

            quantized_groups.append(quantized_group)
            scales.append(scale)

        # 拼接所有组
        quantized = torch.cat(quantized_groups, dim=0)

        # 恢复原始形状
        quantized = quantized.view(original_shape)

        meta = {
            'scales': torch.tensor(scales, device=device),
            'group_size': self.group_size,
            'bits': self.bits,
            'shape': original_shape,
            'original_dtype': activations.dtype
        }

        return quantized, meta

    def dequantize_batch(
        self,
        quantized: torch.Tensor,
        meta: dict
    ) -> torch.Tensor:
        """
        批量反量化

        Args:
            quantized: 量化后的张量
            meta: 元数据字典，包含scales、group_size等信息

        Returns:
            反量化后的张量
        """
        shape = meta['shape']
        scales = meta['scales']
        group_size = meta['group_size']

        # 展平
        q_flat = quantized.view(-1, shape[-1])

        # 按组反量化
        dequantized_groups = []
        for g, scale in enumerate(scales):
            start = g * group_size
            end = min((g + 1) * group_size, q_flat.shape[0])
            group = q_flat[start:end].float() * scale
            dequantized_groups.append(group)

        dequantized = torch.cat(dequantized_groups, dim=0)
        return dequantized.view(shape).to(meta['original_dtype'])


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
