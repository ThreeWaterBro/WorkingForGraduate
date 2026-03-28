#  ------------------------------------------------------------------------------------------
#  ElasticSplitServer 兼容封装
#  功能: 提供与旧API兼容的接口，内部使用三服务器架构
#  ------------------------------------------------------------------------------------------

"""
ElasticSplitServer 兼容封装

本模块提供与旧ElasticSplitServer API兼容的接口，
内部使用CentralServer + AggregationServer三服务器架构。

保留此文件用于向后兼容，新代码建议直接使用CentralServer和AggregationServer。
"""

import torch
import time
from typing import Dict, List, Optional, Any
import logging

from .central_server import CentralServer
from .aggregation_server import AggregationServer
from .staleness import StalenessHandler


class ElasticSplitServer:
    """
    ElasticSplitServer 兼容封装

    内部使用CentralServer + AggregationServer三服务器架构，
    提供与旧API兼容的接口。

    Attributes:
        central_server: CentralServer实例
        aggregator: AggregationServer实例
        staleness_handler: StalenessHandler实例
    """

    def __init__(
        self,
        model_name: str = 'gpt2',
        lora_rank: int = 8,
        cut_layer: int = 3,
        max_staleness: int = 5,
        aggregation_mode: str = 'async',
        aggregation_interval: int = 10,
        enable_heterogeneous: bool = True,
        experiment_name: str = 'experiment',
        device: Optional[str] = None,
        central_server: Optional[CentralServer] = None,
        aggregator_server: Optional[AggregationServer] = None,
        frozen_buffer_size: int = 4
    ):
        """
        初始化ElasticSplitServer (兼容封装)

        Args:
            model_name: 模型名称
            lora_rank: LoRA秩
            cut_layer: 切割层索引
            max_staleness: 最大延迟
            aggregation_mode: 聚合模式 ('sync' 或 'async')
            aggregation_interval: 聚合间隔
            enable_heterogeneous: 是否启用异构聚合
            experiment_name: 实验名称
            device: 设备
            central_server: 传入的CentralServer实例（可选）
            aggregator_server: 传入的AggregationServer实例（可选）
            frozen_buffer_size: Frozen客户端缓冲区大小
        """
        self.logger = logging.getLogger(__name__)

        # 内部使用三服务器架构
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # Central Server (负责Additional Forward + loss计算)
        self.central_server = central_server or CentralServer(
            model_name=model_name,
            cut_layer=cut_layer,
            lora_rank=lora_rank,
            device=self.device
        )

        # Aggregation Server (负责LoRA聚合)
        self.aggregator = aggregator_server or AggregationServer(
            lora_rank=lora_rank,
            aggregation_interval=aggregation_interval,
            enable_heterogeneous=enable_heterogeneous
        )

        # Frozen客户端缓冲区 (用于批量处理Frozen客户端的激活值)
        self.frozen_buffer: List[Dict] = []
        self.frozen_buffer_size = frozen_buffer_size

        # Frozen缓冲区超时刷新机制
        self.last_frozen_flush = time.time()
        self.frozen_flush_timeout = 5.0  # 5秒超时

        # Staleness处理器
        self.staleness_handler = StalenessHandler(
            max_staleness=max_staleness,
            decay_func='exponential' if aggregation_mode == 'async' else 'none'
        )

        # 元数据
        self.model_name = model_name
        self.lora_rank = lora_rank
        self.cut_layer = cut_layer
        self.aggregation_mode = aggregation_mode

        # 当前版本
        self.current_version = 0

    def set_base_model(self, model: torch.nn.Module):
        """
        设置基础模型

        Args:
            model: 基础模型
        """
        self.central_server.set_base_model(model)

    def get_transformer_server(self):
        """
        获取transformer_server (兼容旧API)

        Returns:
            transformer_server模块
        """
        return self.central_server.transformer_server

    def get_current_version(self) -> int:
        """
        获取当前版本号

        Returns:
            版本号
        """
        return max(
            self.central_server.current_version if hasattr(self.central_server, 'current_version') else 0,
            self.aggregator.current_version
        )

    def get_lora_state(self) -> Dict:
        """
        获取LoRA状态字典

        Returns:
            LoRA状态字典
        """
        return self.central_server.get_lora_state()

    def receive_update(self, update: Dict) -> bool:
        """
        路由客户端更新到正确的服务器：
        - FROZEN -> Central Server (立即处理或缓冲)
        - ACTIVE -> Aggregation Server (缓冲等待聚合)

        Args:
            update: 更新字典

        Returns:
            是否成功
        """
        try:
            client_type = update.get('type', 'ACTIVE')

            if client_type == 'FROZEN':
                # Frozen客户端：激活值直接送Central Server处理
                return self._process_frozen_update(update)
            else:
                # Active客户端：聚合服务器的上传由 client.upload_lora_to_aggregator() 负责
                # （在 main.py 的训练循环中，local_step() 之后立即调用，使用正确的 state_dict 格式）
                # 此处不再重复上传，避免用梯度 dict 格式覆盖参数 state_dict 格式的数据
                return True

        except Exception as e:
            self.logger.error(f"Failed to receive update: {e}")
            return False

    def _process_frozen_update(self, update: Dict) -> bool:
        """
        处理Frozen客户端更新：立即执行Additional Forward + 反向传播

        设计要求"直接发送，不缓冲"——每个FROZEN激活值到达后立即送给
        Central Server处理，不等待凑批。frozen_buffer仅作为保底的超时刷新
        兜底路径（训练结束时的 flush_frozen_buffer() 调用）。

        关键修复（2026-03-20）：
        - FROZEN客户端现已改为直接传递float32激活值（不再量化）
        - 因此此方法不再需要反量化，直接传递给Central Server即可
        - Central Server会正确处理梯度链

        Args:
            update: Frozen客户端更新字典

        Returns:
            是否成功
        """
        try:
            activations = update.get('activations')
            labels = update.get('labels')

            if activations is None:
                return False

            # === 关键修复：不再需要反量化 ===
            # FROZEN客户端已直接传递float32激活值，保持梯度链完整
            # activations 可能是：
            # 1. 直接的float32 Tensor（当前实现）
            # 2. (quantized, scale) 元组（仅当旧代码遗留时，可能返回tuple但无scale）
            # 对情况1：直接使用
            # 对情况2：不再处理（量化逻辑已在FROZEN端移除）
            if isinstance(activations, tuple):
                # 遗留兼容：如果收到元组，说明是旧代码，尝试取第一个元素
                # 但这种情况不应该再发生
                activations = activations[0]

            # 确保是float32
            if isinstance(activations, torch.Tensor) and activations.dtype != torch.float32:
                activations = activations.float()

            # 立即送 Central Server 处理（不缓冲）
            # 传递 client_type='FROZEN'，使 Central Server 使用 backward_hook 捕获梯度
            result = self.central_server.process_client_request(
                hidden_states=activations,
                labels=labels,
                client_layer_count=update.get('layers', self.cut_layer),
                client_type='FROZEN'
            )
            # Central Server 内部已完成 Additional Forward + backward + server-side LoRA 更新
            # grad_to_client 在 FROZEN 模式下不使用（客户端已冻结，不做 backward）

            return result.get('status') != 'error'

        except Exception as e:
            self.logger.error(f"Error processing frozen update: {e}")
            return False

    def _process_frozen_batch(self):
        """
        批量处理Frozen客户端的激活值
        """
        if not self.frozen_buffer:
            return

        # 批量送Central Server处理
        for item in self.frozen_buffer:
            result = self.central_server.process_client_request(
                hidden_states=item['hidden_states'],
                labels=item['labels'],
                client_layer_count=item['client_layer_count'],
                client_type='FROZEN'
            )
            # Central Server内部已完成反向传播和LoRA更新

        self.frozen_buffer.clear()

        # 更新最后刷新时间
        self.last_frozen_flush = time.time()

    def _dequantize(self, quantized_data: tuple) -> torch.Tensor:
        """
        反量化激活值

        Args:
            quantized_data: (quantized_tensor, scale)

        Returns:
            反量化后的tensor
        """
        from .quantization import ActivationQuantizer
        quantizer = ActivationQuantizer(bits=8)
        return quantizer.dequantize_batch(quantized_data[0], quantized_data[1])

    def aggregate(self) -> float:
        """
        触发聚合（仅针对Active客户端）
        Frozen客户端的梯度已通过Central Server实时更新
        """
        # 关键：强制处理所有残留的Frozen更新，避免数据丢失
        if self.frozen_buffer:
            self._process_frozen_batch()

        # 聚合Active客户端的LoRA
        result = self.aggregator.aggregate_lora()
        if result.get('status') == 'aggregated':
            self.current_version = self.aggregator.current_version

            # 关键：将聚合后的LoRA同步到Central Server
            self._sync_to_central_server()

        return 0.0

    def flush_frozen_buffer(self):
        """
        强制处理剩余Frozen更新（训练epoch结束时调用）

        确保在训练结束前，所有缓冲的Frozen客户端激活值都被处理
        """
        if self.frozen_buffer:
            self.logger.info(f"Flushing {len(self.frozen_buffer)} remaining frozen updates")
            self._process_frozen_batch()

    def _sync_to_central_server(self):
        """
        [已禁用] 聚合结果不需要同步到 CentralServer。

        CentralServer 的 LoRA 由其 optimizer 在 process_client_request() 中独立训练，
        不应从 AggregationServer 加载 Client LoRA。

        正确的 LoRA 同步路径：AggregationServer → ACTIVE 客户端
        （main.py 第 1323 行 client.sync_global_lora() 已实现）
        """
        pass

    def get_lora_for_client(self, client_id: int) -> Dict:
        """
        获取指定客户端的LoRA切片（支持异构rank）

        Args:
            client_id: 客户端ID

        Returns:
            LoRA参数切片
        """
        return self.aggregator.get_lora_for_client(client_id)

    def get_lora_state_dict(self) -> Dict:
        """
        获取全局LoRA状态字典

        Returns:
            LoRA状态字典
        """
        return self.aggregator.get_lora_state_dict()

    def process_frozen_batch(self, frozen_updates: List[Dict]) -> List[Dict]:
        """
        处理Frozen客户端更新

        Args:
            frozen_updates: Frozen客户端更新列表

        Returns:
            处理结果列表
        """
        results = []
        for update in frozen_updates:
            try:
                hidden_states = update.get('activations')
                labels = update.get('labels')

                if hidden_states is not None:
                    result = self.central_server.process_client_request(
                        hidden_states=hidden_states,
                        labels=labels,
                        input_shape=hidden_states.shape[:2],
                        client_type='FROZEN'
                    )
                    results.append({
                        'client_id': update.get('client_id'),
                        'loss': result.get('loss', 0.0),
                        'grad_to_client': result.get('grad_to_client')
                    })
            except Exception as e:
                self.logger.error(f"Error processing frozen batch: {e}")

        return results

    def _heterogeneous_lora_aggregation(self, active_updates: List[Dict]) -> Dict:
        """
        异构LoRA聚合 (兼容旧API)

        Args:
            active_updates: Active客户端更新列表

        Returns:
            聚合结果
        """
        # 收集所有LoRA更新
        for update in active_updates:
            if update.get('type') == 'ACTIVE':
                self.receive_update(update)

        # 执行聚合
        self.aggregate()

        return self.get_lora_state()

    def _apply_staleness_weighting(self, updates: List[Dict]) -> List[Dict]:
        """
        应用延迟加权 (兼容旧API)

        Args:
            updates: 更新列表

        Returns:
            加权后的更新列表
        """
        weighted = []
        for update in updates:
            staleness = update.get('staleness', 0)
            weight = self.staleness_handler.compute_weight(staleness)
            weighted.append({
                **update,
                'weight': weight
            })
        return weighted

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取统计信息

        Returns:
            统计信息字典
        """
        return {
            'central_server': self.central_server.get_statistics(),
            'aggregator': self.aggregator.get_statistics(),
            'current_version': self.current_version,
            'aggregation_mode': self.aggregation_mode,
            'frozen_buffer_size': len(self.frozen_buffer)
        }

    def reset(self):
        """重置服务器状态"""
        self.aggregator.reset()
        self.frozen_buffer.clear()
        self.current_version = 0

    def __repr__(self) -> str:
        return (
            f"ElasticSplitServer("
            f"central={self.central_server}, "
            f"aggregator={self.aggregator})"
        )


# 导出旧API兼容的别名
__all__ = ['ElasticSplitServer']
