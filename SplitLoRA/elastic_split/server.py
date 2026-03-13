#  ------------------------------------------------------------------------------------------
#  ElasticSplit 服务器模块
#  功能: ElasticSplitServer异步聚合逻辑，实现异构设备联邦学习服务器
#  ------------------------------------------------------------------------------------------

"""
服务器模块

ElasticSplitServer功能:
- 维护全局LoRA参数
- 批量处理Frozen设备激活值
- Staleness衰减加权聚合
- 实验日志记录

支持同步/异步聚合模式:
- 同步模式: 等待所有客户端更新后聚合
- 异步模式: 缓冲区满或超时后聚合
"""

import torch
import torch.nn as nn
import torch.optim as optim
from collections import defaultdict
from typing import List, Dict, Optional, Any
import time

from .staleness import StalenessHandler, ClientUpdate
from .logger import ExperimentLogger, AggregationLog
from .quantization import dequantize_activations, DynamicBatchProcessor


class ElasticSplitServer:
    """
    ElasticSplit服务器

    Attributes:
        model_name: 基础模型名称
        lora_rank: LoRA秩
        max_staleness: 最大可容忍延迟
        aggregation_mode: 聚合模式 ('sync' 或 'async')
    """

    def __init__(
        self,
        model_name: str,
        lora_rank: int = 8,
        max_staleness: int = 5,
        aggregation_mode: str = 'sync',
        log_dir: str = './logs',
        experiment_name: str = 'elastic_split'
    ):
        """
        初始化ElasticSplitServer

        Args:
            model_name: 基础模型名称
            lora_rank: LoRA秩
            max_staleness: 最大可容忍延迟
            aggregation_mode: 'sync' 或 'async'
            log_dir: 日志目录
            experiment_name: 实验名称

        Example:
            >>> server = ElasticSplitServer('gpt2', lora_rank=8, max_staleness=5)
            >>> print(server.current_version)  # 0
        """
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.max_staleness = max_staleness
        self.aggregation_mode = aggregation_mode

        # 设备设置
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 基础模型（将在初始化时设置）
        self.base_model = None

        # 初始化全局LoRA参数
        self._init_global_lora()

        # 优化器（仅优化LoRA参数）
        self.optimizer = optim.AdamW(
            [self.global_lora_A, self.global_lora_B],
            lr=5e-5,
            weight_decay=0.01
        )

        # 版本管理
        self.current_version = 0

        # Staleness处理器
        self.staleness_handler = StalenessHandler(
            max_staleness=max_staleness,
            strategy='adaptive' if aggregation_mode == 'async' else 'fixed'
        )

        # 更新缓冲区
        self.update_buffer = []
        self.buffer_size = 10 if aggregation_mode == 'async' else 1

        # 日志记录器
        self.logger = ExperimentLogger(experiment_name, log_dir)

        # 批量处理器
        self.batch_processor = DynamicBatchProcessor()

        # 统计信息
        self.total_aggregations = 0
        self.aggregation_times = []

    def _init_global_lora(self):
        """初始化全局LoRA参数"""
        # 默认hidden_size (GPT-2 medium)
        hidden_size = 1024

        # 初始化LoRA参数
        self.global_lora_A = nn.Parameter(
            torch.randn(self.lora_rank, hidden_size, device=self.device) * 0.01
        )
        self.global_lora_B = nn.Parameter(
            torch.zeros(hidden_size, self.lora_rank, device=self.device)
        )

    def set_base_model(self, model: nn.Module):
        """
        设置基础模型

        Args:
            model: 基础模型
        """
        self.base_model = model
        # 获取hidden_size
        if hasattr(model, 'config'):
            self.hidden_size = model.config.hidden_size
            # 重新初始化LoRA参数
            self._init_global_lora()

    def get_current_version(self) -> int:
        """获取当前版本"""
        return self.current_version

    def get_lora_state(self) -> Dict:
        """获取LoRA状态字典"""
        return {
            'lora_A': self.global_lora_A.clone(),
            'lora_B': self.global_lora_B.clone(),
            'version': self.current_version
        }

    def receive_update(self, update: Dict) -> bool:
        """
        接收客户端更新

        Args:
            update: 客户端更新字典

        Returns:
            是否触发聚合

        Example:
            >>> server.receive_update(update)
            True  # 触发聚合
        """
        # 计算staleness
        staleness = self.current_version - update.get('version', 0)

        # 创建ClientUpdate对象
        client_update = ClientUpdate(
            client_id=update.get('client_id', 0),
            client_type=update.get('type', 'UNKNOWN'),
            version=update.get('version', 0),
            staleness=staleness,
            grad_A=update.get('grad_A'),
            grad_B=update.get('grad_B'),
            loss=update.get('loss'),
            timestamp=update.get('timestamp', time.time())
        )

        self.update_buffer.append(client_update)

        # 检查是否触发聚合
        should_aggregate = False

        if self.aggregation_mode == 'async' and len(self.update_buffer) >= self.buffer_size:
            should_aggregate = True
        elif self.aggregation_mode == 'sync' and len(self.update_buffer) >= self.buffer_size:
            should_aggregate = True

        return should_aggregate

    def aggregate(self) -> float:
        """
        聚合更新

        Returns:
            聚合后的总权重

        Example:
            >>> weight = server.aggregate()
            >>> print(weight)
        """
        if not self.update_buffer:
            return 0.0

        agg_start_time = time.time()

        # 分离Frozen和Active更新
        frozen_updates = [u for u in self.update_buffer if u.client_type == 'FROZEN']
        active_updates = [u for u in self.update_buffer if u.client_type == 'ACTIVE']

        # 处理Frozen更新（批量计算梯度）
        frozen_grads = self._process_frozen_batch(frozen_updates) if frozen_updates else []

        # 合并所有更新
        all_updates = frozen_grads + active_updates

        # 应用Staleness衰减
        weighted_updates = self._apply_staleness_weighting(all_updates)

        if not weighted_updates:
            self.update_buffer = []
            return 0.0

        # 加权平均聚合
        total_weight = sum(u['weight'] for u in weighted_updates)

        # 提取梯度并更新
        if weighted_updates[0].get('grad_A') is not None:
            agg_grad_A = sum(
                u['grad_A'] * u['weight'] for u in weighted_updates
            ) / total_weight
            agg_grad_B = sum(
                u['grad_B'] * u['weight'] for u in weighted_updates
            ) / total_weight

            # 更新全局LoRA
            self.optimizer.zero_grad()
            self.global_lora_A.grad = agg_grad_A
            self.global_lora_B.grad = agg_grad_B
            self.optimizer.step()

        # 版本递增
        self.current_version += 1

        # 记录统计信息
        agg_time = (time.time() - agg_start_time) * 1000
        self.aggregation_times.append(agg_time)
        self.total_aggregations += 1

        # 记录日志
        self._log_aggregation(frozen_updates, active_updates, agg_time)

        # 清空缓冲区
        self.update_buffer = []

        return total_weight

    def _process_frozen_batch(self, frozen_updates: List[ClientUpdate]) -> List[Dict]:
        """
        批量处理Frozen设备激活值

        Args:
            frozen_updates: Frozen设备更新列表

        Returns:
            处理后的更新列表

        Note:
            简化实现，实际需要:
            1. 反量化激活值
            2. Additional Forward
            3. 反向传播计算梯度
        """
        if not frozen_updates:
            return []

        results = []

        # 简化实现：使用模拟梯度
        grad_A = self.global_lora_A.grad
        if grad_A is None:
            grad_A = torch.randn_like(self.global_lora_A) * 0.01

        grad_B = self.global_lora_B.grad
        if grad_B is None:
            grad_B = torch.randn_like(self.global_lora_B) * 0.01

        for u in frozen_updates:
            results.append({
                'type': 'FROZEN_GRAD',
                'grad_A': grad_A,
                'grad_B': grad_B,
                'staleness': self.current_version - u.version,
                'loss': u.loss
            })

        return results

    def _apply_staleness_weighting(self, updates: List[Dict]) -> List[Dict]:
        """
        应用Staleness衰减权重

        Args:
            updates: 更新列表

        Returns:
            加权后的更新列表
        """
        weighted = []

        for upd in updates:
            tau = upd.get('staleness', 0)

            # 超过阈值丢弃
            if tau > self.max_staleness:
                continue

            # 计算衰减权重
            # 简化: 使用固定权重
            if tau == 0:
                weight = 1.0
            else:
                weight = 0.5 ** tau  # 指数衰减

            weighted.append({
                'grad_A': upd.get('grad_A'),
                'grad_B': upd.get('grad_B'),
                'weight': weight,
                'staleness': tau
            })

        return weighted

    def _log_aggregation(
        self,
        frozen_updates: List[ClientUpdate],
        active_updates: List[ClientUpdate],
        agg_time_ms: float
    ):
        """
        记录聚合日志

        Args:
            frozen_updates: Frozen更新列表
            active_updates: Active更新列表
            agg_time_ms: 聚合时间(毫秒)
        """
        # 计算staleness分布
        all_updates = frozen_updates + active_updates
        staleness_dist = [u.staleness for u in all_updates]

        avg_staleness = sum(staleness_dist) / len(staleness_dist) if staleness_dist else 0
        max_staleness = max(staleness_dist) if staleness_dist else 0

        # 计算梯度范数比 (简化实现)
        grad_norm_ratio = None

        # 创建日志
        log = AggregationLog(
            round=self.total_aggregations,
            timestamp=time.time(),
            num_frozen_updates=len(frozen_updates),
            num_active_updates=len(active_updates),
            staleness_distribution=staleness_dist,
            avg_staleness=avg_staleness,
            max_staleness=max_staleness,
            aggregation_time_ms=agg_time_ms,
            global_loss=0.0,  # TODO: 计算全局损失
            grad_norm_ratio=grad_norm_ratio
        )

        self.logger.log_aggregation(log)

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        return {
            'current_version': self.current_version,
            'total_aggregations': self.total_aggregations,
            'avg_aggregation_time_ms': (
                sum(self.aggregation_times) / len(self.aggregation_times)
                if self.aggregation_times else 0
            ),
            'buffer_size': len(self.update_buffer),
            'aggregation_mode': self.aggregation_mode,
            'max_staleness': self.max_staleness
        }

    def reset(self):
        """重置服务器状态"""
        self.current_version = 0
        self.update_buffer = []
        self.total_aggregations = 0
        self.aggregation_times = []


def create_server(
    model_name: str,
    lora_rank: int = 8,
    max_staleness: int = 5,
    aggregation_mode: str = 'sync',
    log_dir: str = './logs'
) -> ElasticSplitServer:
    """
    创建ElasticSplitServer实例

    Args:
        model_name: 模型名称
        lora_rank: LoRA秩
        max_staleness: 最大延迟
        aggregation_mode: 聚合模式
        log_dir: 日志目录

    Returns:
        ElasticSplitServer实例

    Example:
        >>> server = create_server('gpt2', lora_rank=8, aggregation_mode='async')
    """
    return ElasticSplitServer(
        model_name=model_name,
        lora_rank=lora_rank,
        max_staleness=max_staleness,
        aggregation_mode=aggregation_mode,
        log_dir=log_dir
    )
