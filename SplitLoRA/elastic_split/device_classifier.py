#  ------------------------------------------------------------------------------------------
#  ElasticSplit 设备分级器模块
#  功能: GPU/CPU性能检测与自动分级，判定FROZEN/ACTIVE设备类型
#  ------------------------------------------------------------------------------------------

"""
设备分级器模块

根据GPU内存和计算能力自动判定设备类型:
- FROZEN: GPU内存<6GB 或 计算分<0.4
- ACTIVE: GPU内存>=4GB 且 计算分>=0.3

参考文档:
- NVIDIA GPU计算能力文档
- 设备性能分级算法
"""

from typing import Tuple, Dict, Any, Optional
import torch
import psutil


class DeviceClassifier:
    """
    设备性能分级器

    根据GPU内存和计算能力自动判定设备类型

    Attributes:
        thresholds: 分级阈值配置字典
    """

    # 分级阈值配置
    THRESHOLDS = {
        'frozen_max_memory_gb': 6,       # GPU内存<6GB为Frozen
        'frozen_max_compute_score': 0.4,  # 计算分<0.4为Frozen
        'active_min_memory_gb': 4,        # GPU内存>=4GB可考虑Active
        'active_min_compute_score': 0.3,   # 计算分>=0.3可考虑Active
    }

    # 典型设备档位预设
    # Frozen 档: 移动端/嵌入式设备
    # Active 档: 三档 GPU（低/中/高显存）
    DEVICE_PROFILES: Dict[str, Dict[str, Any]] = {
        # ---------- Frozen 档 ----------
        'mobile_cpu': {
            'gpu_memory_gb': 0.0, 'compute_score': 0.10,
            'is_cuda': False, 'device_name': 'Mobile CPU (ARM/x86 low-end)',
        },
        'small_gpu_4g': {
            'gpu_memory_gb': 4.0, 'compute_score': 0.35,
            'is_cuda': True,  'device_name': 'Small GPU 4 GB (e.g. GTX 1050)',
        },
        # ---------- Active 档 ----------
        'gpu_6g': {
            'gpu_memory_gb': 6.0,  'compute_score': 0.50,
            'is_cuda': True,  'device_name': 'Mid GPU 6 GB (e.g. RTX 3060)',
        },
        'gpu_8g': {
            'gpu_memory_gb': 8.0,  'compute_score': 0.60,
            'is_cuda': True,  'device_name': 'Mid GPU 8 GB (e.g. RTX 3070)',
        },
        'gpu_16g': {
            'gpu_memory_gb': 16.0, 'compute_score': 0.80,
            'is_cuda': True,  'device_name': 'High GPU 16 GB (e.g. RTX 4080)',
        },
        'a100_40g': {
            'gpu_memory_gb': 40.0, 'compute_score': 0.95,
            'is_cuda': True,  'device_name': 'A100 40 GB (Data Center)',
        },
        'a100_80g': {
            'gpu_memory_gb': 80.0, 'compute_score': 1.00,
            'is_cuda': True,  'device_name': 'A100 80 GB (Data Center)',
        },
    }

    def __init__(self, thresholds: Optional[Dict[str, float]] = None):
        """
        初始化设备分级器

        Args:
            thresholds: 自定义阈值配置，如果为None则使用默认配置
        """
        if thresholds is not None:
            self.THRESHOLDS.update(thresholds)

    def _decide_mode(self, capacity: Dict[str, Any]) -> str:
        """根据容量字典应用阈值决策逻辑，返回 'FROZEN' 或 'ACTIVE'"""
        if capacity['gpu_memory_gb'] < self.THRESHOLDS['frozen_max_memory_gb']:
            return 'FROZEN'
        if capacity['compute_score'] < self.THRESHOLDS['frozen_max_compute_score']:
            return 'FROZEN'
        if (capacity['gpu_memory_gb'] >= self.THRESHOLDS['active_min_memory_gb'] and
                capacity['compute_score'] >= self.THRESHOLDS['active_min_compute_score']):
            return 'ACTIVE'
        return 'FROZEN'  # 默认保守选择

    def classify_device(self, device: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
        """
        设备分级主函数（基于真实硬件测量）

        Args:
            device: 设备标识，如"cuda:0"或"cpu"

        Returns:
            Tuple[str, Dict]: (设备类型, 设备容量信息)
            - 设备类型: "FROZEN" 或 "ACTIVE"
            - 设备容量信息: 包含GPU内存、计算分等详细信息

        Example:
            >>> classifier = DeviceClassifier()
            >>> device_type, capacity = classifier.classify_device("cuda:0")
            >>> print(device_type)  # "FROZEN" or "ACTIVE"
        """
        capacity = self._measure_device_capacity(device)
        return self._decide_mode(capacity), capacity

    def classify_from_profile(self, profile_name: str) -> Tuple[str, Dict[str, Any]]:
        """
        基于预设设备档位进行分类（不依赖真实硬件）

        适用于单机模拟异构联邦学习实验：用档位名称代替实际 GPU 测量，
        DeviceClassifier 仍使用相同的阈值决策逻辑。

        Args:
            profile_name: 档位名称，参见 DEVICE_PROFILES。
                可选值: 'mobile_cpu', 'small_gpu_4g',
                        'gpu_6g', 'gpu_8g', 'gpu_16g'

        Returns:
            Tuple[str, Dict]: (设备类型, 模拟设备容量信息)

        Raises:
            ValueError: 如果 profile_name 不存在

        Example:
            >>> classifier = DeviceClassifier()
            >>> mode, cap = classifier.classify_from_profile('mobile_cpu')
            >>> print(mode)   # 'FROZEN'
            >>> mode, cap = classifier.classify_from_profile('gpu_8g')
            >>> print(mode)   # 'ACTIVE'
        """
        if profile_name not in self.DEVICE_PROFILES:
            available = list(self.DEVICE_PROFILES.keys())
            raise ValueError(
                f"Unknown device profile '{profile_name}'. "
                f"Available profiles: {available}"
            )
        capacity = self.DEVICE_PROFILES[profile_name].copy()
        return self._decide_mode(capacity), capacity

    def _measure_device_capacity(self, device: Optional[str] = None) -> Dict[str, Any]:
        """
        测量设备性能

        Args:
            device: 设备标识

        Returns:
            设备容量信息字典
        """
        capacity = {
            'gpu_memory_gb': 0.0,
            'compute_score': 0.0,
            'is_cuda': False,
            'device_name': 'unknown'
        }

        # GPU检测
        if torch.cuda.is_available():
            gpu_idx = 0 if device is None else torch.device(device).index
            if gpu_idx is not None and gpu_idx < torch.cuda.device_count():
                gpu_props = torch.cuda.get_device_properties(gpu_idx)

                capacity['gpu_memory_gb'] = gpu_props.total_memory / (1024**3)
                capacity['is_cuda'] = True
                capacity['device_name'] = gpu_props.name

                # 计算分 = 内存权重(60%) + 核心数权重(40%)
                mem_score = min(1.0, capacity['gpu_memory_gb'] / 16)
                core_score = gpu_props.multi_processor_count / 100
                capacity['compute_score'] = round(0.6 * mem_score + 0.4 * core_score, 2)
            else:
                # 没有指定GPU，使用CPU fallback
                return self._measure_cpu_capacity()
        else:
            # CPU设备检测
            return self._measure_cpu_capacity()

        return capacity

    def _measure_cpu_capacity(self) -> Dict[str, Any]:
        """
        测量CPU设备性能

        Returns:
            CPU设备容量信息
        """
        cpu_cores = psutil.cpu_count(logical=True)
        ram_gb = psutil.virtual_memory().total / (1024**3)

        capacity = {
            'gpu_memory_gb': 0.0,
            'compute_score': 0.0,
            'is_cuda': False,
            'device_name': f"CPU-{cpu_cores}cores",
            'ram_gb': ram_gb
        }

        # CPU计算分 = 内存权重(50%) + 核心数权重(50%)
        mem_score = min(1.0, ram_gb / 8)
        core_score = min(1.0, cpu_cores / 8)
        capacity['compute_score'] = round(0.5 * mem_score + 0.5 * core_score, 2)

        return capacity

    def get_recommended_batch_size(self, device: Optional[str] = None) -> int:
        """
        根据设备容量推荐batch size

        Args:
            device: 设备标识

        Returns:
            推荐的batch size
        """
        _, capacity = self.classify_device(device)

        if capacity['is_cuda']:
            # GPU设备
            memory_gb = capacity['gpu_memory_gb']
            if memory_gb < 4:
                return 1
            elif memory_gb < 8:
                return 2
            elif memory_gb < 16:
                return 4
            else:
                return 8
        else:
            # CPU设备
            compute_score = capacity['compute_score']
            if compute_score < 0.3:
                return 1
            elif compute_score < 0.5:
                return 2
            else:
                return 4


def quick_classify() -> str:
    """
    快速设备分类（使用默认配置）

    Returns:
        设备类型: "FROZEN" 或 "ACTIVE"

    Example:
        >>> device_type = quick_classify()
        >>> print(device_type)  # "FROZEN" or "ACTIVE"
    """
    classifier = DeviceClassifier()
    device_type, _ = classifier.classify_device()
    return device_type


def get_device_info() -> Dict[str, Any]:
    """
    获取当前设备详细信息

    Returns:
        设备信息字典

    Example:
        >>> info = get_device_info()
        >>> print(info)
        # {'device_type': 'ACTIVE', 'capacity': {...}}
    """
    classifier = DeviceClassifier()
    device_type, capacity = classifier.classify_device()
    return {
        'device_type': device_type,
        'capacity': capacity,
        'thresholds': classifier.THRESHOLDS
    }
