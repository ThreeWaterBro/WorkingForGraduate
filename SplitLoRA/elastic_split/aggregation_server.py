#  ------------------------------------------------------------------------------------------
#  ElasticSplit Aggregation Server 模块
#  功能: 负责LoRA适配器的聚合与分发，独立于Central Server
#  ------------------------------------------------------------------------------------------

"""
Aggregation Server 模块

职责:
1. 独立于Central Server，仅负责LoRA适配器的聚合与分发
2. 周期性聚合所有Client Server上传的LoRA适配器
3. 按数据集规模加权平均
4. 将聚合后的LoRA适配器下发给所有Client Server

隐私保护:
- 不访问激活值，仅处理LoRA参数
- 无法通过LoRA参数重构原始数据

Reference:
    SplitLoRA论文第III-E节"Noise-free Adapter Aggregation"
"""

import os
import sys
import time
import threading
import multiprocessing as mp
from collections import defaultdict
from typing import Dict, List, Optional, Any, Tuple
import logging

import torch
import torch.nn as nn


class AggregationServer:
    """
    ElasticSplit Aggregation Server (Fed Server)

    职责:
    1. 独立于Central Server，仅负责LoRA适配器的聚合与分发
    2. 周期性聚合所有Client Server上传的LoRA适配器
    3. 按数据集规模加权平均
    4. 将聚合后的LoRA适配器下发给所有Client Server

    隐私保护:
    - 不访问激活值，仅处理LoRA参数
    - 无法通过LoRA参数重构原始数据

    Attributes:
        lora_rank: LoRA秩
        aggregation_interval: 聚合间隔
        enable_heterogeneous: 是否启用异构聚合
    """

    def __init__(
        self,
        lora_rank: int = 8,
        aggregation_interval: int = 10,
        enable_heterogeneous: bool = True,
        device: Optional[str] = None
    ):
        """
        初始化Aggregation Server

        Args:
            lora_rank: LoRA秩
            aggregation_interval: 聚合间隔 (每I轮聚合一次)
            enable_heterogeneous: 是否启用异构聚合 (HSplitLoRA)
            device: 设备 (默认自动选择)
        """
        self.lora_rank = lora_rank
        self.aggregation_interval = aggregation_interval
        self.enable_heterogeneous = enable_heterogeneous
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')

        # 日志
        self.logger = logging.getLogger(__name__)

        # 全局LoRA参数 (拼接矩阵版本)
        self.global_lora_A: Optional[torch.Tensor] = None
        self.global_lora_B: Optional[torch.Tensor] = None
        self.global_lora_state: Dict[str, torch.Tensor] = {}  # 完整的拼接状态
        self.global_lora_by_layer: Dict[int, Dict[str, torch.Tensor]] = {}  # 按层组织

        # 客户端rank配置和偏移信息 (用于切片提取)
        self.client_rank_config: Dict[int, Dict[str, int]] = {}  # {client_id: {layer_A: rank, ...}}
        self.rank_offsets: Dict[int, Dict[str, Any]] = {}  # {client_id: {layer_A: offset, layer_A_rank: rank, ...}}

        self.current_version = 0

        # 客户端更新缓冲区
        self.client_updates: Dict[int, Dict] = {}  # {client_id: {'lora_state': ..., 'version': ...}}
        self.client_data_sizes: Dict[int, int] = {}  # {client_id: data_size}

        # 聚合统计
        self.total_aggregations = 0
        self.total_clients_served = 0

        # 线程锁 - 使用 RLock（可重入锁）支持嵌套调用
        # 策略：乐观并发控制 - 极短临界区 + 快照隔离
        self._lock = threading.RLock()

    def receive_lora_update(
        self,
        client_id: int,
        lora_state: Dict[str, torch.Tensor],
        data_size: int,
        version: int
    ) -> Dict[str, Any]:
        """
        接收Client Server的LoRA更新

        策略：乐观并发控制
        - 极短临界区（< 1ms）：仅复制字典引用
        - 快照隔离：聚合计算不阻塞新更新
        - 无死锁风险：只有一个锁，顺序固定

        Args:
            client_id: 客户端ID
            lora_state: LoRA状态字典
            data_size: 客户端数据集大小 (用于加权)
            version: 客户端版本号

        Returns:
            状态字典
        """
        # 乐观接收：假设不会冲突，直接放入
        # 临界区极短，仅修改 dict 结构
        with self._lock:
            self.client_updates[client_id] = {
                'lora_state': lora_state,
                'version': version,
                'timestamp': time.time()
            }
            self.client_data_sizes[client_id] = data_size
            self.total_clients_served += 1

            buffer_size = len(self.client_updates)
            should_aggregate = buffer_size >= self.aggregation_interval

        # 立即返回，不在锁内等待聚合
        # 聚合在锁外执行，避免长时间阻塞

        # 检查是否触发聚合（在锁外执行，使用独立方法）
        if should_aggregate:
            self._trigger_aggregation()

        return {
            'status': 'received',
            'buffer_size': buffer_size,
            'version': self.current_version
        }

    def _trigger_aggregation(self):
        """
        触发聚合（独立方法，避免锁内等待）

        使用快照隔离：
        - 复制引用，快速释放锁
        - 在锁外执行耗时计算（拼接、矩阵乘法）
        - 即使新更新到来，也进入下一轮，不影响当前聚合
        """
        # 获取快照（在锁内，但极快）
        with self._lock:
            snapshot = dict(self.client_updates)
            snapshot_data_sizes = dict(self.client_data_sizes)

        # 在锁外执行耗时聚合计算
        if snapshot:
            self._perform_aggregation_snapshot(snapshot, snapshot_data_sizes)

    def _perform_aggregation_snapshot(
        self,
        snapshot: Dict[int, Dict],
        snapshot_data_sizes: Dict[int, int]
    ):
        """
        执行快照聚合（无锁执行）

        Args:
            snapshot: 更新快照
            snapshot_data_sizes: 数据大小快照
        """
        if not snapshot:
            return

        start_time = time.time()

        # 临时替换为快照数据，执行聚合
        original_updates = self.client_updates
        original_data_sizes = self.client_data_sizes

        self.client_updates = {}
        self.client_data_sizes = {}

        try:
            if self.enable_heterogeneous:
                self._heterogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)
            else:
                self._homogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)

            # 版本递增
            self.current_version += 1
            self.total_aggregations += 1

            elapsed_ms = (time.time() - start_time) * 1000
            self.logger.debug(
                f"Aggregation completed in {elapsed_ms:.2f}ms, "
                f"version={self.current_version}, clients={len(snapshot)}"
            )

        except Exception as e:
            self.logger.error(f"Aggregation failed: {e}")
            # 失败时恢复原状态
            self.client_updates = original_updates
            self.client_data_sizes = original_data_sizes

    def _extract_layer_and_module(self, key: str) -> Tuple[int, str]:
        """
        从 LoRA 参数键名中提取层号和模块名。

        支持多种键名格式：

        1. 聚合服务器格式（2026-03-20 新增）：
           layer_{layer_idx}.{module_name}.lora_A
           例: layer_3.self_attn.q_proj.lora_A -> (3, 'self_attn.q_proj')
           例: layer_0.mlp.gate_proj.lora_B -> (0, 'mlp.gate_proj')

        2. PEFT 格式（含 .weight 后缀）：
           base_model.model.layers.{layer_idx}.{module_name}.lora_A.weight
           例: base_model.model.layers.3.mlp.gate_proj.lora_B.weight -> (3, 'mlp.gate_proj')
           例: base_model.model.layers.0.self_attn.q_proj.lora_A.weight -> (0, 'self_attn.q_proj')
           注意：module_name 中可能包含 "q_proj" 这样的组合词，
           必须从字符串末尾（rsplit）找到 lora_A/lora_B 后缀，而不是 split 后取 parts[-1]

        3. 旧格式（loralib）：
           transformer.h.0.attn.c_attn.lora_A -> (0, 'transformer.h.attn.c_attn')
           h.12.mlp.down_proj.lora_B -> (12, 'h.mlp.down_proj')

        Returns:
            (layer_idx, module_name) 元组
        """
        # 统一去掉可能的 .weight 后缀
        key_no_weight = key
        if key.endswith('.weight'):
            key_no_weight = key[:-len('.weight')]

        # 去掉 PEFT adapter name (.default. / .my_adapter. 等)
        # 例: layers.0.self_attn.q_proj.lora_A.default -> layers.0.self_attn.q_proj.lora_A
        import re
        key_no_weight = re.sub(r'(\.lora_[AB])\.[^.]+$', r'\1', key_no_weight)

        # 格式1: layer_{N}.module.lora_A -> 聚合服务器格式
        if key_no_weight.startswith('layer_'):
            # 关键：从右分割（rsplit）找到 lora_A/lora_B 后缀，
            # 而不是 split 后取 parts[-1]（module_name 中可能含 "q_proj"）
            # 使用 rsplit(maxsplit=1)，从右分割最多1次
            parts_lora = key_no_weight.rsplit('.lora_', 1)
            if len(parts_lora) == 2:
                prefix = parts_lora[0]  # layer_3.self_attn.q_proj
                matrix_type = 'lora_' + parts_lora[1]  # lora_A 或 lora_B
                # 提取层号：layer_3.self_attn.q_proj -> layer_idx=3
                layer_str = prefix.replace('layer_', '').split('.')[0]
                if layer_str.isdigit():
                    layer_idx = int(layer_str)
                    # module_name = 去掉 "layer_N." 后的部分
                    module_name = prefix[len(f'layer_{layer_idx}'):].lstrip('.')
                    return layer_idx, module_name
                return 0, prefix
            return 0, key_no_weight

        # 格式2: PEFT / ClientSubModel 格式
        # 匹配: base_model.model.layers.{N}.{module}.lora_X
        # 或:    layers.{N}.{module}.lora_X  (ClientSubModel 的 named_parameters)
        # 关键: 也支持以 'layers.' 开头的键（无 base_model.model. 前缀）
        layers_marker = '.layers.'
        rest = None
        if layers_marker in key_no_weight:
            idx = key_no_weight.index(layers_marker)
            rest = key_no_weight[idx + len(layers_marker):]
        elif key_no_weight.startswith('layers.'):
            rest = key_no_weight[len('layers.'):]

        if rest is not None:
            # rest = "0.self_attn.q_proj.lora_A"
            # 从右分割：rsplit('.lora_', 1) 找到最后一个 lora_A/lora_B
            parts_lora = rest.rsplit('.lora_', 1)
            if len(parts_lora) == 2:
                layer_module = parts_lora[0]  # "0.self_attn.q_proj"
                # 分割层号和模块名
                dot_idx = layer_module.find('.')
                if dot_idx > 0:
                    layer_str = layer_module[:dot_idx]
                    if layer_str.isdigit():
                        layer_idx = int(layer_str)
                        module_name = layer_module[dot_idx + 1:]  # "self_attn.q_proj"
                        return layer_idx, module_name

        # 格式3: 通用格式（loralib 等旧式键名）
        # 从右查找 .lora_ 来定位 lora 后缀，然后在前面找数字层号
        parts_lora = key_no_weight.rsplit('.lora_', 1)
        if len(parts_lora) == 2:
            prefix = parts_lora[0]  # 不含 lora 后缀的部分
            parts = prefix.split('.')
            layer_idx = 0
            module_parts = []
            for i, part in enumerate(parts):
                if part.isdigit():
                    layer_idx = int(part)
                    # module = 层号后面的部分
                    module_parts = parts[i + 1:]
                    break
            module_name = '.'.join(module_parts) if module_parts else 'unknown'
            return layer_idx, module_name

        return 0, 'unknown'

    def _heterogeneous_aggregation_with_data(
        self,
        updates: Dict[int, Dict],
        data_sizes: Dict[int, int]
    ):
        """
        异构聚合（使用传入的快照数据）

        HSplitLoRA 拼接式聚合：
        - 将不同 rank 的 lora_A 沿 dim=0 拼接
        - 将不同 rank 的 lora_B 沿 dim=1 拼接
        - 验证：B_concat @ A_concat == sum_i(B_i @ A_i)

        关键修复（2026-03-20）：按 (layer_idx, module_name) 分组而非仅按 layer_idx。
        PEFT 模型每层有多个模块（q_proj/k_proj/v_proj/o_proj/mlp.*），
        各模块的 d_in/d_out 维度完全不同，混合拼接会导致 B @ A 维度错误。
        例如 Qwen3-0.6B:
          - q_proj/k_proj: d_in=192, d_out=192 (intermediate_size=3576)
          - gate_proj:     d_in=1024, d_out=2048
          - up_proj:       d_in=1024, d_out=2048
          - down_proj:     d_in=2048, d_out=1024

        同层、同模块、同类型的矩阵才能拼接。
        """
        # 检测是否所有 client 实际 rank 一致 → 退化为 homogeneous
        all_ranks = set()
        for client_id, update in updates.items():
            for key, param in update['lora_state'].items():
                if 'lora_A' in key:
                    all_ranks.add(param.shape[0])
        if len(all_ranks) == 1:
            self.logger.info(
                f"All clients have same rank={all_ranks.pop()}, "
                f"using homogeneous aggregation"
            )
            return self._homogeneous_aggregation_with_data(updates, data_sizes)

        # 按 (layer_idx, module_name, matrix_type) 三元组分组
        # 复合键格式: (layer_idx, module_name)
        grads_by_group = defaultdict(lambda: {'A': [], 'B': []})
        client_ranks: Dict[int, Dict[str, int]] = {}

        total_data_size = sum(data_sizes.values())
        if total_data_size == 0:
            return

        for client_id, update in updates.items():
            lora_state = update['lora_state']
            data_size = data_sizes[client_id]

            if client_id not in client_ranks:
                client_ranks[client_id] = {}

            for key, param in lora_state.items():
                layer_idx, module_name = self._extract_layer_and_module(key)
                group_key = f"layer_{layer_idx}.{module_name}"

                if 'lora_A' in key or key.endswith('.lora_A.weight'):
                    rank = param.shape[0]
                    client_ranks[client_id][f'{group_key}_A'] = rank
                    weight = data_size / total_data_size
                    grads_by_group[group_key]['A'].append({
                        'tensor': param * weight,
                        'client_id': client_id,
                        'rank': rank,
                        'weight': weight,
                        'd_in': param.shape[1],
                        'layer_idx': layer_idx,
                        'module_name': module_name,
                    })
                elif 'lora_B' in key or key.endswith('.lora_B.weight'):
                    rank = param.shape[1]
                    client_ranks[client_id][f'{group_key}_B'] = rank
                    weight = data_size / total_data_size
                    grads_by_group[group_key]['B'].append({
                        'tensor': param * weight,
                        'client_id': client_id,
                        'rank': rank,
                        'weight': weight,
                        'd_out': param.shape[0],
                        'layer_idx': layer_idx,
                        'module_name': module_name,
                    })

        # 执行拼接式聚合（按正确的分组）
        aggregated = {}
        rank_offsets: Dict[int, Dict[str, Any]] = {}

        for group_key, matrices in grads_by_group.items():
            if matrices['A']:
                sorted_a = sorted(matrices['A'], key=lambda x: x['client_id'])
                a_d_in_ref = sorted_a[0]['tensor'].shape[1]
                valid_a = [m for m in sorted_a if m['tensor'].shape[1] == a_d_in_ref]

                if len(valid_a) < len(sorted_a):
                    invalid = [m['client_id'] for m in sorted_a if m['tensor'].shape[1] != a_d_in_ref]
                    self.logger.warning(
                        f"[{group_key}] A matrix: filtering {len(invalid)} clients with mismatched d_in "
                        f"(expected {a_d_in_ref}): {invalid}"
                    )

                if not valid_a:
                    self.logger.error(f"[{group_key}]: no valid A matrices after dimension check")
                    continue

                # 检测是否所有客户端有相同秩：若相同则用加权平均（避免拼接导致 A/B 秩不兼容）
                ranks_a = [m['rank'] for m in valid_a]
                all_same_rank_a = len(set(ranks_a)) == 1

                if all_same_rank_a:
                    # 同质：加权平均
                    avg_tensor = sum(m['tensor'] for m in valid_a)
                    aggregated[f'{group_key}.lora_A'] = avg_tensor
                else:
                    # 异质：拼接
                    a_tensors = [m['tensor'] for m in valid_a]
                    a_concat = torch.cat(a_tensors, dim=0)

                    offset = 0
                    for m in valid_a:
                        cid = m['client_id']
                        if cid not in rank_offsets:
                            rank_offsets[cid] = {}
                        rank_offsets[cid][f'{group_key}_A'] = offset
                        rank_offsets[cid][f'{group_key}_A_rank'] = m['rank']
                        offset += m['rank']

                    aggregated[f'{group_key}.lora_A'] = a_concat

            if matrices['B']:
                sorted_b = sorted(matrices['B'], key=lambda x: x['client_id'])
                b_d_out_ref = sorted_b[0]['tensor'].shape[0]
                valid_b = [m for m in sorted_b if m['tensor'].shape[0] == b_d_out_ref]

                if len(valid_b) < len(sorted_b):
                    invalid = [m['client_id'] for m in sorted_b if m['tensor'].shape[0] != b_d_out_ref]
                    self.logger.warning(
                        f"[{group_key}] B matrix: filtering {len(invalid)} clients with mismatched d_out "
                        f"(expected {b_d_out_ref}): {invalid}"
                    )

                if not valid_b:
                    self.logger.error(f"[{group_key}]: no valid B matrices after dimension check")
                    continue

                # 检测是否所有客户端有相同秩：若相同则用加权平均（避免拼接导致 A/B 秩不兼容）
                ranks_b = [m['rank'] for m in valid_b]
                all_same_rank_b = len(set(ranks_b)) == 1

                if all_same_rank_b:
                    # 同质：加权平均
                    avg_tensor = sum(m['tensor'] for m in valid_b)
                    aggregated[f'{group_key}.lora_B'] = avg_tensor
                else:
                    # 异质：拼接
                    b_tensors = [m['tensor'] for m in valid_b]
                    b_concat = torch.cat(b_tensors, dim=1)

                    offset = 0
                    for m in valid_b:
                        cid = m['client_id']
                        if cid not in rank_offsets:
                            rank_offsets[cid] = {}
                        rank_offsets[cid][f'{group_key}_B'] = offset
                        rank_offsets[cid][f'{group_key}_B_rank'] = m['rank']
                        offset += m['rank']

                    aggregated[f'{group_key}.lora_B'] = b_concat

        self.client_rank_config = client_ranks
        self.rank_offsets = rank_offsets
        self._update_global_lora_concat(aggregated)

    def _homogeneous_aggregation_with_data(
        self,
        updates: Dict[int, Dict],
        data_sizes: Dict[int, int]
    ):
        """同质聚合（使用传入的快照数据）"""
        total_data_size = sum(data_sizes.values())
        if total_data_size == 0:
            return

        aggregated_state = {}
        for client_id, update in updates.items():
            weight = data_sizes[client_id] / total_data_size
            lora_state = update['lora_state']

            for key, param in lora_state.items():
                if key not in aggregated_state:
                    aggregated_state[key] = param.clone() * weight
                else:
                    aggregated_state[key] += param.clone() * weight

        self._update_global_lora_homogeneous(aggregated_state)

    def aggregate_lora(self) -> Dict[str, Any]:
        """
        聚合LoRA适配器

        策略：快照隔离
        - 在锁内获取快照（极快）
        - 在锁外执行耗时聚合计算
        - 新更新可并行接收，不阻塞

        支持两种模式:
        1. 同质聚合: 所有客户端使用相同rank
        2. 异构聚合 (HSplitLoRA): 不同客户端使用不同rank

        Returns:
            聚合结果
        """
        # 使用快照隔离：获取快照后立即释放锁
        with self._lock:
            if not self.client_updates:
                return {'status': 'no_updates'}
            snapshot = dict(self.client_updates)
            snapshot_data_sizes = dict(self.client_data_sizes)

        # 在锁外执行聚合（耗时操作）
        start_time = time.time()

        # 临时清空缓冲区（允许新更新进入下一轮）
        with self._lock:
            self.client_updates = {}
            self.client_data_sizes = {}

        # 执行聚合
        try:
            if self.enable_heterogeneous:
                self._heterogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)
            else:
                self._homogeneous_aggregation_with_data(snapshot, snapshot_data_sizes)

            # 版本递增
            self.current_version += 1
            self.total_aggregations += 1

            elapsed_ms = (time.time() - start_time) * 1000

            return {
                'status': 'aggregated',
                'version': self.current_version,
                'aggregation_time_ms': elapsed_ms
            }

        except Exception as e:
            self.logger.error(f"Aggregation failed: {e}")
            # 失败时恢复缓冲区（虽然可能导致本轮更新丢失，但避免死锁）
            with self._lock:
                for cid, update in snapshot.items():
                    if cid not in self.client_updates:
                        self.client_updates[cid] = update
                        self.client_data_sizes[cid] = snapshot_data_sizes.get(cid, 1)

            return {
                'status': 'error',
                'error': str(e)
            }

    def _homogeneous_aggregation(self):
        """同质聚合 - 所有客户端相同rank，使用标准FedAvg"""
        total_data_size = sum(self.client_data_sizes.values())
        if total_data_size == 0:
            return

        # 加权平均（非拼接）
        aggregated_state = {}
        for client_id, update in self.client_updates.items():
            weight = self.client_data_sizes[client_id] / total_data_size
            lora_state = update['lora_state']

            for key, param in lora_state.items():
                if key not in aggregated_state:
                    aggregated_state[key] = param.clone() * weight
                else:
                    aggregated_state[key] += param.clone() * weight

        # 同质场景：直接保存，不按层组织为拼接格式
        self._update_global_lora_homogeneous(aggregated_state)

    def _heterogeneous_aggregation(self):
        """
        异构聚合 (HSplitLoRA Noise-free Adapter Aggregation)

        实现真正的拼接式聚合:
        - A矩阵: 沿dim=0 (rank维度/行) 拼接 [r, d_in] -> [sum_r, d_in]
        - B矩阵: 沿dim=1 (rank维度/列) 拼接 [d_out, r] -> [d_out, sum_r]

        关键: 保持 ΔW = B·A 的矩阵乘法兼容性

        修复（2026-03-20）：委托给 _heterogeneous_aggregation_with_data，
        后者已正确按 (layer_idx, module_name) 分组。
        """
        self._heterogeneous_aggregation_with_data(
            updates=self.client_updates,
            data_sizes=self.client_data_sizes
        )

        # ==================== HSplitLoRA数学正确性验证 ====================
        # 验证拼接后的 B @ A 应等于各客户端 (B_i @ A_i) 加权之和
        # 这是HSplitLoRA Noise-free Aggregation的核心性质
        if __debug__ and self.logger.isEnabledFor(logging.DEBUG):
            self._verify_hsplitlora_math(grads_by_layer, total_data_size)
        # =================================================================

        # 更新全局LoRA（拼接矩阵）
        self._update_global_lora_concat(aggregated)

    def _update_global_lora_homogeneous(self, aggregated_state: Dict[str, torch.Tensor]):
        """
        更新全局LoRA参数（标准FedAvg版本 - 同质场景）

        Args:
            aggregated_state: 加权平均后的LoRA状态字典
        """
        self.global_lora_state = aggregated_state

        # 重置异构相关属性，避免切片错误
        self.client_rank_config = {}
        self.rank_offsets = {}
        self.global_lora_by_layer = {}

        # 保留兼容属性（取第一个可用的A/B矩阵）
        for key, tensor in aggregated_state.items():
            if 'lora_A' in key and self.global_lora_A is None:
                self.global_lora_A = tensor
            elif 'lora_B' in key and self.global_lora_B is None:
                self.global_lora_B = tensor

    def _update_global_lora_concat(self, aggregated_state: Dict[str, torch.Tensor]):
        """
        更新全局LoRA参数（拼接矩阵版本）

        保存完整的拼接矩阵，不再取第一个

        修复（2026-03-20）：
        - 全局状态键名格式：`layer_{layer_idx}.{module_name}.lora_A` / `layer_{layer_idx}.{module_name}.lora_B`
        - 按 (layer_idx, module_name) 二级索引组织 global_lora_by_layer
        - 兼容字段 global_lora_A/B 取第一个有效 LoRA 矩阵
        """
        self.global_lora_state = aggregated_state

        # 按 (layer_idx, module_name) 二级索引组织
        self.global_lora_by_layer = {}
        for key, tensor in aggregated_state.items():
            if 'lora_A' not in key and 'lora_B' not in key:
                continue
            # 从 "layer_{layer_idx}.{module_name}.lora_A" 中提取
            # 注意：layer_idx 本身是数字，但可能出现在模块名中（如 mlp.gate_proj）
            # 正确做法是找到 "layer_" 前缀后的第一个数字段
            layer_idx = self._extract_layer_idx(key)
            # module_name = key中layer_XXX.之后、.lora_A/B之前的部分
            module_part = key.replace(f'layer_{layer_idx}.', '')
            if module_part.endswith('.lora_A'):
                module_name = module_part[:-len('.lora_A')]
            elif module_part.endswith('.lora_B'):
                module_name = module_part[:-len('.lora_B')]
            else:
                module_name = module_part

            group_key = (layer_idx, module_name)
            if group_key not in self.global_lora_by_layer:
                self.global_lora_by_layer[group_key] = {}
            self.global_lora_by_layer[group_key][key] = tensor

        # 更新兼容字段：取第一个有效的 LoRA 矩阵
        self.global_lora_A = None
        self.global_lora_B = None
        for group_key, layer_state in self.global_lora_by_layer.items():
            for key, tensor in layer_state.items():
                if ('lora_A' in key or key.endswith('.lora_A.weight')) and self.global_lora_A is None:
                    self.global_lora_A = tensor
                elif ('lora_B' in key or key.endswith('.lora_B.weight')) and self.global_lora_B is None:
                    self.global_lora_B = tensor
                if self.global_lora_A is not None and self.global_lora_B is not None:
                    break
            if self.global_lora_A is not None and self.global_lora_B is not None:
                break

    def _update_global_lora(self, aggregated_state: Dict[str, torch.Tensor]):
        """更新全局LoRA参数（支持异构rank）- 兼容接口"""
        self._update_global_lora_concat(aggregated_state)

    def get_lora_for_client(self, client_id: int) -> Dict[str, torch.Tensor]:
        """
        获取指定客户端的LoRA参数切片（从拼接矩阵中提取）

        实现（修复版 2026-03-20）：
        - 全局状态键名格式：`layer_{layer_idx}.{module_name}.lora_A` / `layer_{layer_idx}.{module_name}.lora_B`
        - client_rank_config 键名格式：`layer_{layer_idx}.{module_name}_A` / `layer_{layer_idx}.{module_name}_B`
        - A矩阵：沿 dim=0 切片 [offset:offset+rank, :]
        - B矩阵：沿 dim=1 切片 [:, offset:offset+rank]

        客户端需要自行转换键名以匹配其模型参数格式。

        Returns:
            该客户端对应的LoRA参数切片（内部聚合格式）
        """
        with self._lock:
            if not self.global_lora_state:
                self.logger.warning(f"No global LoRA state available for client {client_id}")
                return {}

            if not self.client_rank_config or client_id not in self.client_rank_config:
                self.logger.debug(f"Client {client_id} not in heterogeneous config, returning global state")
                return self.global_lora_state.copy()

            if not self.client_rank_config.get(client_id):
                self.logger.warning(f"Client {client_id} has empty rank config, returning global state")
                return self.global_lora_state.copy()

            client_state = {}
            offsets = self.rank_offsets.get(client_id, {})

            # 遍历全局状态中的所有 LoRA 参数
            for full_key, full_tensor in self.global_lora_state.items():
                if 'lora_A' not in full_key and 'lora_B' not in full_key:
                    continue

                matrix_type = 'A' if 'lora_A' in full_key else 'B'

                # 从键名中提取 group_key = layer_{layer_idx}.{module_name}
                # 全局键名格式: layer_{layer_idx}.{module_name}.lora_A
                # rank_config 键名格式: layer_{layer_idx}.{module_name}_A
                if full_key.endswith('.lora_A'):
                    group_key = full_key[:-len('.lora_A')]
                    config_key = f'{group_key}_A'
                elif full_key.endswith('.lora_B'):
                    group_key = full_key[:-len('.lora_B')]
                    config_key = f'{group_key}_B'
                else:
                    continue

                # 从 rank_config 中查找该客户端在此分组中的配置
                if config_key not in offsets:
                    self.logger.warning(
                        f"Client {client_id} missing offset config for {config_key}, skipping"
                    )
                    continue

                offset = offsets[config_key]
                rank = offsets.get(f'{config_key}_rank')

                if rank is None:
                    self.logger.warning(f"Client {client_id} missing rank for {config_key}, skipping")
                    continue

                if matrix_type == 'A':
                    if offset + rank > full_tensor.shape[0]:
                        self.logger.error(
                            f"Client {client_id} A matrix slice out of bounds for {full_key}: "
                            f"offset={offset}, rank={rank}, shape={full_tensor.shape}"
                        )
                        continue
                    client_state[full_key] = full_tensor[offset:offset + rank, :].clone()
                else:  # B matrix
                    if offset + rank > full_tensor.shape[1]:
                        self.logger.error(
                            f"Client {client_id} B matrix slice out of bounds for {full_key}: "
                            f"offset={offset}, rank={rank}, shape={full_tensor.shape}"
                        )
                        continue
                    client_state[full_key] = full_tensor[:, offset:offset + rank].clone()

            if not client_state:
                self.logger.warning(
                    f"Client {client_id} got empty LoRA slice, returning global state"
                )
                return self.global_lora_state.copy()

            return client_state

    def get_global_lora(self) -> Dict[str, Any]:
        """获取全局LoRA参数"""
        return {
            'lora_A': self.global_lora_A,
            'lora_B': self.global_lora_B,
            'version': self.current_version
        }

    def get_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        """获取全局LoRA状态字典 (完整拼接版本)"""
        return self.global_lora_state

    def get_lora_state_dict_for_client(self, client_id: int) -> Dict[str, torch.Tensor]:
        """获取指定客户端的LoRA状态字典（切片版本）"""
        return self.get_lora_for_client(client_id)

    def _extract_layer_idx(self, key: str) -> int:
        """从键名提取层号"""
        parts = key.split('.')
        for i, part in enumerate(parts):
            if part.isdigit():
                return int(part)
        return 0

    def _verify_hsplitlora_math(
        self,
        grads_by_group: Dict,
        total_data_size: int
    ):
        """
        HSplitLoRA数学正确性验证

        验证：拼接后的 B @ A 应等于各客户端 (B_i @ A_i) 加权之和
        这是HSplitLoRA Noise-free Aggregation的核心性质

        Args:
            grads_by_group: 按 (layer_idx, module_name) 分组的梯度，键格式为 "layer_{idx}.{module_name}"
            total_data_size: 总数据大小
        """
        for group_key, matrices in grads_by_group.items():
            if not matrices.get('A') or not matrices.get('B'):
                continue

            try:
                # 计算拼接矩阵的乘积 B_concat @ A_concat
                sorted_a = sorted(matrices['A'], key=lambda x: x['client_id'])
                sorted_b = sorted(matrices['B'], key=lambda x: x['client_id'])

                a_concat = torch.cat([m['tensor'] for m in sorted_a], dim=0)
                b_concat = torch.cat([m['tensor'] for m in sorted_b], dim=1)

                # 拼接矩阵的乘积
                product_concat = torch.mm(b_concat, a_concat)  # [d_in, d_out]

                # 计算各客户端乘积的加权和
                # 注意：tensor已经预加权，需要除以weight恢复原始值后再计算
                weighted_sum = torch.zeros_like(product_concat)
                for m_a, m_b in zip(sorted_a, sorted_b):
                    # 从预加权tensor恢复原始梯度（除以之前乘的weight）
                    original_a = m_a['tensor'] / m_a['weight']
                    original_b = m_b['tensor'] / m_b['weight']
                    weight = m_a['weight']  # 预存储的权重

                    product = torch.mm(original_b, original_a)  # [d_in, d_out]
                    weighted_sum += product * weight

                # 验证误差
                diff = (product_concat - weighted_sum).abs().max().item()
                self.logger.debug(
                    f"HSplitLoRA math verify layer {layer_idx}: "
                    f"max_diff={diff:.2e} (should be < 1e-5)"
                )

                if diff > 1e-5:
                    self.logger.warning(
                        f"HSplitLoRA math verification failed for layer {layer_idx}: "
                        f"max_diff={diff:.2e}"
                    )

            except RuntimeError as e:
                self.logger.error(f"HSplitLoRA拼接矩阵乘法验证失败: {e}")

    def get_statistics(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            'current_version': self.current_version,
            'total_aggregations': self.total_aggregations,
            'total_clients_served': self.total_clients_served,
            'buffer_size': len(self.client_updates),
            'enable_heterogeneous': self.enable_heterogeneous,
            'lora_rank': self.lora_rank,
            'aggregation_interval': self.aggregation_interval,
            'client_rank_config': self.client_rank_config,
            'rank_offsets': {cid: {k: v for k, v in offs.items() if not k.endswith('_rank')}
                           for cid, offs in self.rank_offsets.items()},
            'global_lora_keys': list(self.global_lora_state.keys()) if self.global_lora_state else [],
        }

    def reset(self):
        """重置服务器状态"""
        self.client_updates = {}
        self.client_data_sizes = {}
        self.client_rank_config = {}
        self.rank_offsets = {}
        self.global_lora_state = {}
        self.global_lora_by_layer = {}
        self.current_version = 0

    def __repr__(self) -> str:
        return (
            f"AggregationServer("
            f"version={self.current_version}, "
            f"total_aggregations={self.total_aggregations}, "
            f"heterogeneous={self.enable_heterogeneous})"
        )
