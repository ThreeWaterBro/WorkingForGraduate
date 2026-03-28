#  ------------------------------------------------------------------------------------------
#  ElasticSplit 实验日志模块
#  功能: 结构化JSONL日志记录与指标分析
#  ------------------------------------------------------------------------------------------

"""
实验日志模块

提供结构化日志记录功能:
- ClientUpdateLog: 单个客户端更新日志
- AggregationLog: 聚合轮次日志
- ExperimentLogger: 实验日志记录器

支持:
- JSONL格式持久化
- 收敛指标分析
- 公正性指标分析
"""

import json
import time
import os
from dataclasses import dataclass, asdict, field
from typing import List, Dict, Optional, Any
from datetime import datetime


# =============================================================================
# 数据类定义
# =============================================================================

@dataclass
class ClientUpdateLog:
    """单个客户端更新日志"""
    client_id: int
    client_type: str  # 'FROZEN' or 'ACTIVE'
    round: int
    timestamp: float
    forward_time_ms: float
    transmission_time_ms: float
    grad_norm: float
    loss: Optional[float] = None
    staleness: int = 0
    device_capacity: Dict = field(default_factory=dict)
    layers: int = 0  # 客户端层数


@dataclass
class AggregationLog:
    """聚合轮次日志"""
    round: int
    timestamp: float
    num_frozen_updates: int
    num_active_updates: int
    staleness_distribution: List[int] = field(default_factory=list)
    avg_staleness: float = 0.0
    max_staleness: int = 0
    aggregation_time_ms: float = 0.0
    global_loss: float = 0.0
    grad_norm_ratio: Optional[float] = None  # Frozen/Active梯度范数比


# =============================================================================
# 实验日志记录器
# =============================================================================

class ExperimentLogger:
    """
    实验日志记录器

    Attributes:
        experiment_name: 实验名称
        log_dir: 日志目录
        client_logs: 客户端更新日志列表
        aggregation_logs: 聚合轮次日志列表
    """

    def __init__(self, experiment_name: str, log_dir: str = "./logs"):
        """
        初始化实验日志记录器

        Args:
            experiment_name: 实验名称
            log_dir: 日志目录路径

        Example:
            >>> logger = ExperimentLogger('elastic_split', './logs')
            >>> logger.log_client_update(update_log)
        """
        self.experiment_name = experiment_name
        self.log_dir = log_dir
        self.client_logs: List[ClientUpdateLog] = []
        self.aggregation_logs: List[AggregationLog] = []

        # 创建日志目录
        os.makedirs(log_dir, exist_ok=True)

        # 创建日志文件
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        self.log_file = os.path.join(
            log_dir,
            f"{experiment_name}_{timestamp}.jsonl"
        )
        self.timestamp = timestamp

    def log_client_update(self, log: ClientUpdateLog):
        """
        记录客户端更新

        Args:
            log: 客户端更新日志

        Example:
            >>> update_log = ClientUpdateLog(
            ...     client_id=0, client_type='FROZEN', round=1,
            ...     timestamp=time.time(), forward_time_ms=100.0,
            ...     transmission_time_ms=50.0, grad_norm=0.5
            ... )
            >>> logger.log_client_update(update_log)
        """
        self.client_logs.append(log)
        self._append_to_file(asdict(log))

    def log_aggregation(self, log: AggregationLog):
        """
        记录聚合事件

        Args:
            log: 聚合轮次日志

        Example:
            >>> agg_log = AggregationLog(
            ...     round=1, timestamp=time.time(),
            ...     num_frozen_updates=3, num_active_updates=2,
            ...     global_loss=0.5
            ... )
            >>> logger.log_aggregation(agg_log)
        """
        self.aggregation_logs.append(log)
        self._append_to_file(asdict(log))

    def _append_to_file(self, data: Dict):
        """
        追加数据到日志文件

        Args:
            data: 要写入的数据字典
        """
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(data, ensure_ascii=False) + '\n')
        except Exception as e:
            print(f"Warning: Failed to write log: {e}")

    def get_convergence_metrics(self) -> Dict[str, Any]:
        """
        获取收敛指标

        Returns:
            收敛指标字典

        Example:
            >>> metrics = logger.get_convergence_metrics()
            >>> print(metrics['convergence_round'])
        """
        losses = [l.global_loss for l in self.aggregation_logs
                  if l.global_loss is not None]

        if not losses:
            return {'final_loss': None, 'convergence_round': None}

        # 查找首次收敛的轮次 (loss < 0.5)
        convergence_round = None
        for i, loss in enumerate(losses):
            if loss < 0.5:
                convergence_round = i + 1
                break

        return {
            'final_loss': losses[-1] if losses else None,
            'convergence_round': convergence_round,
            'total_rounds': len(self.aggregation_logs),
            'loss_curve': losses,
            'avg_loss': sum(losses) / len(losses) if losses else None,
            'min_loss': min(losses) if losses else None,
            'max_loss': max(losses) if losses else None,
        }

    def get_fairness_metrics(self) -> Dict[str, Any]:
        """
        获取公正性指标

        Returns:
            公正性指标字典

        Example:
            >>> metrics = logger.get_fairness_metrics()
            >>> print(metrics['fairness_satisfied'])
        """
        grad_ratios = [l.grad_norm_ratio for l in self.aggregation_logs
                       if l.grad_norm_ratio is not None]

        if not grad_ratios:
            return {
                'avg_grad_norm_ratio': None,
                'fairness_satisfied': None,
                'reason': 'No grad_norm_ratio data'
            }

        avg_ratio = sum(grad_ratios) / len(grad_ratios)

        # 公正性判定: 梯度范数比在[0.8, 1.2]区间
        fairness_satisfied = 0.8 <= avg_ratio <= 1.2

        return {
            'avg_grad_norm_ratio': avg_ratio,
            'min_grad_norm_ratio': min(grad_ratios) if grad_ratios else None,
            'max_grad_norm_ratio': max(grad_ratios) if grad_ratios else None,
            'fairness_satisfied': fairness_satisfied,
            'num_samples': len(grad_ratios)
        }

    def get_staleness_metrics(self) -> Dict[str, Any]:
        """
        获取Staleness指标

        Returns:
            Staleness指标字典

        Example:
            >>> metrics = logger.get_staleness_metrics()
            >>> print(metrics['avg_staleness'])
        """
        if not self.aggregation_logs:
            return {'avg_staleness': None, 'max_staleness': None}

        avg_staleness = sum(l.avg_staleness for l in self.aggregation_logs) / len(self.aggregation_logs)
        max_staleness = max(l.max_staleness for l in self.aggregation_logs)

        return {
            'avg_staleness': avg_staleness,
            'max_staleness': max_staleness,
            'total_rounds': len(self.aggregation_logs)
        }

    def get_latency_metrics(self) -> Dict[str, Any]:
        """
        获取延迟指标

        Returns:
            延迟指标字典
        """
        if not self.client_logs:
            return {
                'avg_forward_time_ms': None,
                'avg_transmission_time_ms': None
            }

        forward_times = [l.forward_time_ms for l in self.client_logs]
        transmission_times = [l.transmission_time_ms for l in self.client_logs]

        return {
            'avg_forward_time_ms': sum(forward_times) / len(forward_times),
            'avg_transmission_time_ms': sum(transmission_times) / len(transmission_times),
            'total_updates': len(self.client_logs)
        }

    def export_report(self) -> Dict[str, Any]:
        """
        导出完整实验报告

        Returns:
            完整实验报告字典

        Example:
            >>> report = logger.export_report()
            >>> print(report['convergence']['final_loss'])
        """
        return {
            'experiment_name': self.experiment_name,
            'timestamp': self.timestamp,
            'convergence': self.get_convergence_metrics(),
            'fairness': self.get_fairness_metrics(),
            'staleness': self.get_staleness_metrics(),
            'latency': self.get_latency_metrics()
        }

    def save_report(self, output_path: Optional[str] = None):
        """
        保存实验报告到文件

        Args:
            output_path: 输出文件路径，如果为None则自动生成
        """
        if output_path is None:
            output_path = os.path.join(
                self.log_dir,
                f"{self.experiment_name}_report_{self.timestamp}.json"
            )

        report = self.export_report()

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"Report saved to: {output_path}")

    def print_summary(self):
        """打印实验摘要"""
        print("=" * 60)
        print(f"Experiment: {self.experiment_name}")
        print(f"Timestamp: {self.timestamp}")
        print("=" * 60)

        # 收敛指标
        conv = self.get_convergence_metrics()
        print("\n[Convergence]")
        print(f"  Final Loss: {conv.get('final_loss', 'N/A')}")
        print(f"  Convergence Round: {conv.get('convergence_round', 'N/A')}")
        print(f"  Total Rounds: {conv.get('total_rounds', 'N/A')}")

        # 公正性指标
        fair = self.get_fairness_metrics()
        print("\n[Fairness]")
        print(f"  Avg Grad Norm Ratio: {fair.get('avg_grad_norm_ratio', 'N/A')}")
        print(f"  Fairness Satisfied: {fair.get('fairness_satisfied', 'N/A')}")

        # Staleness指标
        stale = self.get_staleness_metrics()
        print("\n[Staleness]")
        print(f"  Avg Staleness: {stale.get('avg_staleness', 'N/A')}")
        print(f"  Max Staleness: {stale.get('max_staleness', 'N/A')}")

        # 延迟指标
        lat = self.get_latency_metrics()
        print("\n[Latency]")
        print(f"  Avg Forward Time (ms): {lat.get('avg_forward_time_ms', 'N/A')}")
        print(f"  Avg Transmission Time (ms): {lat.get('avg_transmission_time_ms', 'N/A')}")

        print("=" * 60)


# =============================================================================
# 便捷函数
# =============================================================================

def create_logger(
    experiment_name: str,
    log_dir: str = "./logs"
) -> ExperimentLogger:
    """
    创建实验日志记录器

    Args:
        experiment_name: 实验名称
        log_dir: 日志目录

    Returns:
        ExperimentLogger实例

    Example:
        >>> logger = create_logger('elastic_split_frozen')
    """
    return ExperimentLogger(experiment_name, log_dir)


def load_logs(log_file: str) -> List[Dict]:
    """
    加载日志文件

    Args:
        log_file: 日志文件路径

    Returns:
        日志条目列表

    Example:
        >>> logs = load_logs('./logs/experiment_20260313.jsonl')
    """
    logs = []
    with open(log_file, 'r', encoding='utf-8') as f:
        for line in f:
            logs.append(json.loads(line))
    return logs
