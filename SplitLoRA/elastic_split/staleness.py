#  ------------------------------------------------------------------------------------------
#  ElasticSplit Staleness处理器模块
#  功能: 异步聚合中的延迟处理，实现FedAsync/FedBuffer风格的Staleness衰减
#  ------------------------------------------------------------------------------------------

"""
Staleness处理器模块

实现异步联邦学习中的延迟处理机制:
- FedAsync: 指数衰减/多项式衰减
- FedBuffer: 缓冲区聚合
- FedASMU: 自适应权重调整

参考论文:
- FedAsync (Xie et al., 2020)
- FedBuffer (Nguyen et al., 2022)
- FedASMU (2024)
"""

from typing import Dict, Any, List, Optional, Callable
import torch
import torch.nn.functional as F
from dataclasses import dataclass


# =============================================================================
# 数据类定义
# =============================================================================

@dataclass
class ClientUpdate:
    """客户端更新数据类"""
    client_id: int
    client_type: str  # 'FROZEN' or 'ACTIVE'
    version: int
    staleness: int
    grad_A: Optional[torch.Tensor] = None
    grad_B: Optional[torch.Tensor] = None
    loss: Optional[float] = None
    timestamp: float = 0.0


# =============================================================================
# 衰减函数定义
# =============================================================================

class DecayFunctions:
    """衰减函数集合"""

    @staticmethod
    def constant(tau: int) -> float:
        """常数衰减: 始终为1.0"""
        return 1.0

    @staticmethod
    def linear(tau: int, max_staleness: int = 5) -> float:
        """线性衰减"""
        return max(0, 1 - tau / max_staleness)

    @staticmethod
    def exponential(tau: int, base: float = 0.5) -> float:
        """指数衰减: 0.5^tau"""
        return base ** tau

    @staticmethod
    def polynomial(tau: int) -> float:
        """多项式衰减: 1/(1+tau) - FedAsync推荐"""
        return 1 / (1 + tau)

    @staticmethod
    def hinge(tau: int, threshold: int = 2) -> float:
        """门限衰减: tau<=2时为1或0.5，否则为0 - FedAsync变体"""
        if tau == 0:
            return 1.0
        elif tau <= threshold:
            return 0.5
        else:
            return 0.0


# =============================================================================
# Staleness处理器
# =============================================================================

class StalenessHandler:
    """
    Staleness处理器

    结合FedBuffer和FedASMU优点:
    - 多种衰减函数可选
    - 自适应权重调整
    - 过期更新过滤

    Attributes:
        strategy: 处理策略 ('adaptive', 'fedbuffer', 'fixed')
        max_staleness: 最大可容忍延迟
        decay_func: 衰减函数类型
    """

    # 预定义衰减函数
    DECAY_FUNCTIONS = {
        'constant': DecayFunctions.constant,
        'linear': DecayFunctions.linear,
        'exponential': DecayFunctions.exponential,
        'polynomial': DecayFunctions.polynomial,
        'hinge': DecayFunctions.hinge,
    }

    def __init__(
        self,
        strategy: str = 'adaptive',
        max_staleness: int = 5,
        decay_func: str = 'exponential',
        base: float = 0.5
    ):
        """
        初始化Staleness处理器

        Args:
            strategy: 处理策略
                - 'adaptive': 自适应策略，结合staleness + 梯度方向一致性
                - 'fedbuffer': FedBuffer风格缓冲区
                - 'fixed': 固定权重
            max_staleness: 最大可容忍延迟
            decay_func: 衰减函数类型 ('constant', 'linear', 'exponential', 'polynomial', 'hinge')
            base: 指数衰减的底数
        """
        self.strategy = strategy
        self.max_staleness = max_staleness
        self.decay_func_name = decay_func
        self.base = base

        # 获取衰减函数
        if decay_func in self.DECAY_FUNCTIONS:
            self.decay_fn = self.DECAY_FUNCTIONS[decay_func]
        else:
            self.decay_fn = self.DECAY_FUNCTIONS['exponential']

        # 梯度相似度历史（用于自适应策略）
        self.prev_grad_A: Optional[torch.Tensor] = None
        self.prev_grad_B: Optional[torch.Tensor] = None

        # FedBuffer缓冲区
        self.update_buffer: List[ClientUpdate] = []
        self.buffer_size = 10

    def compute_weight(self, update) -> float:
        """
        计算聚合权重

        Args:
            update: ClientUpdate 对象，或直接传入 int/float 类型的 staleness 值

        Returns:
            聚合权重值

        Example:
            >>> handler = StalenessHandler(max_staleness=5)
            >>> weight = handler.compute_weight(update)   # ClientUpdate
            >>> weight = handler.compute_weight(3)        # 直接传 staleness 整数
        """
        # 兼容两种调用方式
        if isinstance(update, (int, float)):
            tau = int(update)
            grad_A = None
        else:
            tau = update.staleness
            grad_A = getattr(update, 'grad_A', None)

        # 超过最大延迟直接丢弃
        if tau > self.max_staleness:
            return 0.0

        if self.strategy == 'adaptive':
            # 自适应策略：结合staleness + 梯度方向一致性
            staleness_weight = self._compute_staleness_weight(tau)

            # 计算梯度方向一致性（类似FedASMU）
            if grad_A is not None:
                grad_similarity = self._compute_gradient_similarity(grad_A)
            else:
                grad_similarity = 1.0

            # 综合权重
            return staleness_weight * grad_similarity

        elif self.strategy == 'fedbuffer':
            # FedBuffer策略：缓冲区满时统一聚合
            return 1.0

        else:
            # 固定策略：仅使用衰减函数
            return self._compute_staleness_weight(tau)

    def _compute_staleness_weight(self, tau: int) -> float:
        """
        计算Staleness衰减权重

        Args:
            tau: 延迟轮数

        Returns:
            衰减权重
        """
        if self.decay_func_name == 'exponential':
            return self.decay_fn(tau, self.base)
        elif self.decay_func_name == 'polynomial':
            return self.decay_fn(tau)
        elif self.decay_func_name == 'linear':
            return self.decay_fn(tau, self.max_staleness)
        elif self.decay_func_name == 'hinge':
            return self.decay_fn(tau)
        else:
            return self.decay_fn(tau)

    def _compute_gradient_similarity(self, grad: torch.Tensor) -> float:
        """
        计算梯度方向相似度

        Args:
            grad: 当前梯度

        Returns:
            相似度分数 [0.5, 1.5]
        """
        if self.prev_grad_A is None or grad is None:
            self.prev_grad_A = grad.clone() if grad is not None else None
            return 1.0

        # 计算余弦相似度
        try:
            cos_sim = F.cosine_similarity(
                grad.flatten(),
                self.prev_grad_A.flatten(),
                dim=0
            )
            # 映射到[0.5, 1.5]范围
            similarity = 0.5 + (cos_sim.item() + 1) / 4
        except Exception:
            similarity = 1.0

        # 更新历史梯度
        self.prev_grad_A = grad.clone()

        return similarity

    def filter_updates(self, updates: List[ClientUpdate]) -> List[ClientUpdate]:
        """
        过滤过期更新

        Args:
            updates: 客户端更新列表

        Returns:
            过滤后的更新列表

        Example:
            >>> handler = StalenessHandler(max_staleness=5)
            >>> filtered = handler.filter_updates(updates)
        """
        filtered = []
        for update in updates:
            if update.staleness <= self.max_staleness:
                filtered.append(update)
        return filtered

    def add_to_buffer(self, update: ClientUpdate) -> bool:
        """
        添加更新到缓冲区

        Args:
            update: 客户端更新

        Returns:
            缓冲区是否已满
        """
        self.update_buffer.append(update)
        return len(self.update_buffer) >= self.buffer_size

    def get_buffer_updates(self) -> List[ClientUpdate]:
        """
        获取缓冲区中的所有更新并清空缓冲区

        Returns:
            缓冲区更新列表
        """
        updates = self.update_buffer.copy()
        self.update_buffer = []
        return updates

    def compute_aggregation_weights(
        self,
        updates: List[ClientUpdate]
    ) -> List[float]:
        """
        批量计算聚合权重

        Args:
            updates: 客户端更新列表

        Returns:
            权重列表

        Example:
            >>> handler = StalenessHandler(max_staleness=5)
            >>> weights = handler.compute_aggregation_weights(updates)
        """
        return [self.compute_weight(update) for update in updates]

    def reset(self):
        """重置处理器状态"""
        self.prev_grad_A = None
        self.prev_grad_B = None
        self.update_buffer = []


# =============================================================================
# 便捷函数
# =============================================================================

def create_staleness_handler(
    strategy: str = 'adaptive',
    max_staleness: int = 5,
    decay_func: str = 'exponential'
) -> StalenessHandler:
    """
    创建Staleness处理器

    Args:
        strategy: 处理策略
        max_staleness: 最大延迟
        decay_func: 衰减函数

    Returns:
        StalenessHandler实例

    Example:
        >>> handler = create_staleness_handler('adaptive', 5, 'exponential')
    """
    return StalenessHandler(
        strategy=strategy,
        max_staleness=max_staleness,
        decay_func=decay_func
    )
